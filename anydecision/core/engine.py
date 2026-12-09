"""The core DecisionEngine runtime for direct probability-based typed decisions."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from anydecision.adaptation.online import OnlineAdapter
from anydecision.artifacts.saver import (
    load_calibration_artifact,
    save_calibration_artifact,
)
from anydecision.backends.base import BaseBackend, ModelMetadata
from anydecision.backends.registry import get_backend
from anydecision.bias.aggregation import aggregate_distributions
from anydecision.bias.permutation import (
    compute_permutation_invariance_metrics,
    generate_permutations,
)
from anydecision.bias.templates import DEFAULT_TEMPLATES, PromptTemplate
from anydecision.calibration.base import BaseCalibrator
from anydecision.calibration.conformal import ConformalPredictor
from anydecision.calibration.isotonic import IsotonicCalibration
from anydecision.calibration.platt import PlattScaling
from anydecision.calibration.temperature import TemperatureScaling
from anydecision.calibration.vector import VectorScaling
from anydecision.core.decision import Decision
from anydecision.core.policies import DecisionPolicy
from anydecision.core.question import Question
from anydecision.core.types import (
    AnswerType,
    DecisionLevel,
    DecisionTrace,
    Diagnostics,
    ReadoutStrategy,
)
from anydecision.scoring.normalization import compute_entropy, normalize_log_probabilities
from anydecision.theory.compiler import CompiledExecutionPlan, DecisionCompiler
from anydecision.theory.utility import UtilityMatrix
from anydecision.uncertainty.abstention import AbstentionController
from anydecision.uncertainty.ood import OODDetector


class DecisionEngine:
    """The central decision engine for extracting typed, uncertainty-aware decisions from LLMs.

    Never generates free-form text. Directly evaluates candidate probability distributions,
    measures prompt and order bias, performs statistical calibration, and supports
    rigorous selective prediction and abstention.
    """

    def __init__(
        self,
        model: str | BaseBackend = "mock",
        default_level: str | DecisionLevel = DecisionLevel.L0,
        calibrator: BaseCalibrator | None = None,
        conformal_predictor: ConformalPredictor | None = None,
        default_policy: DecisionPolicy | None = None,
        **backend_kwargs: Any,
    ) -> None:
        self.backend: BaseBackend = get_backend(model, **backend_kwargs)
        self.metadata: ModelMetadata = self.backend.get_metadata()
        self.default_level: DecisionLevel = (
            DecisionLevel(default_level) if isinstance(default_level, str) else default_level
        )
        self.calibrator: BaseCalibrator | None = calibrator
        self.conformal_predictor: ConformalPredictor | None = conformal_predictor
        self.policy: DecisionPolicy = default_policy or DecisionPolicy(level=self.default_level)
        self.abstention_controller = AbstentionController(self.policy.abstention)
        self.ood_detector = OODDetector()
        self.adapter = OnlineAdapter()
        from anydecision.calibration.drift import CalibrationDriftMonitor

        self.drift_monitor = CalibrationDriftMonitor()

    def decide(
        self,
        question: Question | str,
        choices: Sequence[str] | None = None,
        level: str | DecisionLevel | None = None,
        min_confidence: float | None = None,
        target_error: float | None = None,
        allow_abstain: bool | None = None,
        templates: Sequence[str | PromptTemplate] | None = None,
        num_permutations: int | None = None,
        trace: bool | None = None,
        scoring_method: str = "sum",
        actions: dict[str, float] | None = None,
        utility_matrix: UtilityMatrix | None = None,
        policy: DecisionPolicy | None = None,
        adaptive: bool = False,
        adaptive_config: Any | None = None,
        track_layer_trajectory: bool = False,
        risk_limit: float | None = None,
        coverage_target: float | None = None,
        group_id: str | None = None,
        context: Any | None = None,
        selective_conformal: Any | None = None,
    ) -> Decision:
        """Execute a typed decision for a given question.

        Args:
            question: Typed Question definition or prompt string.
            choices: Optional sequence of candidate choices if question is a string.
            level: 'L0' (raw), 'L1' (zero-label debiasing), 'L2' (calibrated).
            min_confidence: Threshold on top confidence below which engine abstains.
            target_error: Maximum acceptable risk / error rate before abstaining.
            allow_abstain: Flag allowing or forbidding selective abstention.
            templates: List of prompt templates for L1 ensemble.
            num_permutations: Number of option permutations for L1 debiasing.
            trace: If True, attach step-by-step DecisionTrace to output.
            scoring_method: Multi-token sequence scoring algorithm.
            actions: Dict of action -> intrinsic cost (e.g. {'approve': 0, 'reject': -10, 'human_review': -2}).
                Uses exact action==state equality for the match bonus; for semantic
                mappings (e.g. fraud -> fraud_block) pass an explicit utility_matrix
                built with UtilityMatrix.from_action_costs(..., correct_action_for_state={...}).
            utility_matrix: Explicit UtilityMatrix defining rewards/penalties U(a, y).
            policy: Optional DecisionPolicy overriding engine defaults.
            adaptive: If True, dynamically routes through L0 -> L1 -> L2 with early exit.
            adaptive_config: Optional AdaptiveComputeConfig instance.

        Returns:
            Strongly typed Decision object with optimal action and expected utilities.
        """
        if isinstance(question, str):
            if choices is None:
                raise ValueError(
                    "When providing a string prompt to decide(), candidate 'choices' must be provided."
                )
            question = Question.choice(text=question, choices=list(choices))

        if adaptive:
            return self.decide_adaptive(
                question=question,
                policy=policy,
                adaptive_config=adaptive_config,
                actions=actions,
                utility_matrix=utility_matrix,
                min_confidence=min_confidence,
                target_error=target_error,
                allow_abstain=allow_abstain,
                templates=templates,
                num_permutations=num_permutations,
                trace=trace,
                scoring_method=scoring_method,
            )

        start_time = time.perf_counter()
        active_policy = policy or self.policy
        target_level = (
            DecisionLevel(level) if isinstance(level, str) else (level or active_policy.level)
        )

        enable_trace = trace if trace is not None else self.policy.enable_trace
        decision_trace = DecisionTrace(question_id=question.id) if enable_trace else None

        if decision_trace:
            decision_trace.add_step(
                "question_received",
                "Received typed question for probability evaluation",
                question_text=question.text,
                options=question.option_keys(),
                readout_strategy=question.readout_strategy.value,
            )

        if question.answer_type == AnswerType.MULTI_CHOICE:
            # Independent multi-label Bernoulli evaluation per candidate tag
            independent_probs: dict[str, float] = {}
            threshold = float(question.metadata.get("threshold", 0.5) if question.metadata else 0.5)
            if min_confidence is not None:
                threshold = min_confidence
            backend_calls = 0

            for opt in question.options:
                sub_prompt = f"{question.text.strip()}\nDoes the attribute or tag '{opt.label}' apply? Answer (yes/no):"
                backend_calls += 1
                lp = self.backend.next_token_logprobs(sub_prompt, {"yes": "yes", "no": "no"})
                binary_probs = normalize_log_probabilities(lp)
                p_yes = binary_probs.get("yes", 0.5)
                independent_probs[opt.key] = float(p_yes)

            selected_labels = [
                opt.key
                for opt in question.options
                if independent_probs.get(opt.key, 0.0) >= threshold
            ]
            selected_labels.sort(key=lambda k: independent_probs[k], reverse=True)

            top_prob = max(independent_probs.values()) if independent_probs else 0.0
            latency_ms = (time.perf_counter() - start_time) * 1000.0

            # Epistemic/aleatoric uncertainty across multi-label decisions: mean boundary distance
            boundary_uncertainty = (
                float(np.mean([1.0 - 2.0 * abs(p - 0.5) for p in independent_probs.values()]))
                if independent_probs
                else 0.0
            )

            diagnostics = Diagnostics(
                backend=self.metadata.backend_name,
                latency_ms=latency_ms,
                model=self.metadata.model_name,
                level=target_level.value,
                raw_probabilities=independent_probs,
                entropy=boundary_uncertainty,
                risk=float(1.0 - top_prob),
                number_of_backend_calls=backend_calls,
            )

            if decision_trace:
                decision_trace.add_step(
                    "multilabel_evaluation",
                    f"Evaluated {len(question.options)} independent tag likelihoods",
                    independent_probs=independent_probs,
                    selected_labels=selected_labels,
                )

            return Decision(
                answer=", ".join(selected_labels) if selected_labels else "none",
                labels=selected_labels,
                probabilities=independent_probs,
                confidence=top_prob,
                uncertainty=boundary_uncertainty,
                level=target_level.value,
                method="independent_multilabel",
                diagnostics=diagnostics,
                backend_calls=backend_calls,
                latency_ms=latency_ms,
                trace=decision_trace,
            )

        candidate_strings = {opt.key: opt.label for opt in question.options}
        is_multi_token = (
            question.readout_strategy == ReadoutStrategy.MULTI_TOKEN_SEQUENCE
            or self.backend.requires_sequence_scoring(question.text, candidate_strings)
        )

        # Check for semantic aliases
        semantic_registry = None
        has_aliases = any(
            bool(opt.metadata and opt.metadata.get("aliases")) for opt in question.options
        )
        if has_aliases:
            from anydecision.core.semantic_option import SemanticOption, SemanticOptionRegistry

            s_opts = [
                SemanticOption(
                    id=opt.key,
                    label=opt.label,
                    aliases=opt.metadata.get("aliases", []),
                    prior_probability=opt.metadata.get("prior_probability"),
                )
                for opt in question.options
            ]
            semantic_registry = SemanticOptionRegistry(s_opts)
            candidate_strings = semantic_registry.expand_candidate_strings()

        # Build prompt templates
        template_objs: list[PromptTemplate] = []
        if templates:
            for t in templates:
                if isinstance(t, PromptTemplate):
                    template_objs.append(t)
                else:
                    template_objs.append(DEFAULT_TEMPLATES.get(str(t)))
        else:
            # Default templates based on level
            if target_level == DecisionLevel.L0:
                template_objs = [DEFAULT_TEMPLATES.get("minimal")]
            else:
                template_objs = [DEFAULT_TEMPLATES.get(t_name) for t_name in self.policy.templates]

        # Determine permutations
        if target_level == DecisionLevel.L0:
            orderings = [question.option_keys()]
        else:
            n_perms = num_permutations or self.policy.num_permutations
            orderings = generate_permutations(question.option_keys(), max_permutations=n_perms)

        # Execute evaluation runs across templates and permutations
        run_distributions: list[dict[str, float]] = []
        run_raw_vocab_lps: list[dict[str, float]] = []
        approximated_candidates: set[str] = set()
        backend_calls = 0

        for _t_idx, tmpl in enumerate(template_objs):
            for p_idx, order in enumerate(orderings):
                if context is not None and hasattr(context, "render_isolated_prompt"):
                    opts_formatted = "\n".join(f"- {opt.label}" for opt in question.options)
                    prompt = context.render_isolated_prompt(question.text, opts_formatted)
                else:
                    prompt = tmpl.render(question, option_order=order)
                backend_calls += 1

                if is_multi_token or has_aliases:
                    if hasattr(self.backend, "sequence_logprobs_detailed"):
                        detailed = self.backend.sequence_logprobs_detailed(
                            prompt, candidate_strings, scoring_method=scoring_method
                        )
                        logprobs = detailed["conditional_logprobs"]
                        for k in detailed.get("approximated", []):
                            approximated_candidates.add(k)
                        if detailed.get("raw_vocab_logprobs"):
                            run_raw_vocab_lps.append(detailed["raw_vocab_logprobs"])
                    else:
                        logprobs = self.backend.sequence_logprobs(
                            prompt, candidate_strings, scoring_method=scoring_method
                        )
                else:
                    if hasattr(self.backend, "next_token_logprobs_detailed"):
                        detailed = self.backend.next_token_logprobs_detailed(
                            prompt, candidate_strings
                        )
                        logprobs = detailed["conditional_logprobs"]
                        if detailed.get("raw_vocab_logprobs"):
                            run_raw_vocab_lps.append(detailed["raw_vocab_logprobs"])
                    else:
                        logprobs = self.backend.next_token_logprobs(prompt, candidate_strings)

                probs = normalize_log_probabilities(logprobs)
                if semantic_registry is not None:
                    probs = semantic_registry.aggregate_alias_probabilities(probs, method="sum")
                    probs = semantic_registry.apply_prior_correction(probs)

                run_distributions.append(probs)

                if decision_trace:
                    decision_trace.add_step(
                        "readout_forward_pass",
                        f"Evaluated template '{tmpl.name}' on permutation {p_idx + 1}",
                        prompt_preview=prompt[:120] + "...",
                        normalized_probs=probs,
                    )

        # Aggregate distributions across runs
        agg_method = self.policy.aggregation_method
        raw_probs = aggregate_distributions(run_distributions, method=agg_method)

        if decision_trace:
            decision_trace.add_step(
                "aggregation",
                f"Aggregated {len(run_distributions)} forward evaluations using '{agg_method}'",
                aggregated_probs=raw_probs,
            )

        # Invariance and bias metrics
        invariance_metrics = compute_permutation_invariance_metrics(
            run_distributions, question.option_keys()
        )

        # Calibrated probabilities (L2)
        calibrated_probs: dict[str, float] | None = None
        is_calibrated = False
        calibration_status = "not_requested"
        method_str = "raw" if target_level == DecisionLevel.L0 else "zero_label"
        if is_multi_token and scoring_method in ("length_normalized", "mean"):
            method_str = f"{method_str}:heuristic_{scoring_method}"

        if target_level == DecisionLevel.L2:
            if self.calibrator is not None:
                if getattr(self.calibrator, "type", "") == "hierarchical":
                    calibrated_probs = self.calibrator.calibrate_dict(
                        raw_probs, group_id=group_id, question_id=question.id
                    )
                else:
                    calibrated_probs = self.calibrator.calibrate_dict(raw_probs)
                is_calibrated = True
                calibration_status = "applied"
                method_str = getattr(self.calibrator, "type", "calibrated")
            elif self.adapter.calibrator.fitted:
                calibrated_probs = self.adapter.calibrate(raw_probs)
                is_calibrated = True
                calibration_status = "applied"
                method_str = "online_calibrated"
            else:
                calibrated_probs = dict(raw_probs)
                is_calibrated = False
                calibration_status = "not_fitted"
                method_str = "raw_uncalibrated"

        effective_probs = calibrated_probs if (is_calibrated and calibrated_probs) else raw_probs

        # Winning answer and confidence
        sorted_candidates = sorted(effective_probs.items(), key=lambda kv: kv[1], reverse=True)
        top_answer, top_confidence = sorted_candidates[0] if sorted_candidates else (None, 0.0)

        # Risk calculation (expected posterior error = 1.0 - confidence)
        posterior_risk = float(1.0 - top_confidence)
        uncertainty = float(1.0 - top_confidence)
        entropy_nats = compute_entropy(list(effective_probs.values()))

        # Evaluate Selective Prediction / Abstention
        active_abstention_policy = self.policy.abstention.model_copy()
        if min_confidence is not None:
            active_abstention_policy.min_confidence = min_confidence
        if target_error is not None:
            active_abstention_policy.target_error = target_error
        if allow_abstain is not None:
            active_abstention_policy.allow_abstain = allow_abstain

        should_abstain, abstain_reason = self.abstention_controller.evaluate(
            confidence=top_confidence,
            probabilities=effective_probs,
            calibrated_risk=posterior_risk,
            policy_override=active_abstention_policy,
        )

        final_answer = None if should_abstain else top_answer

        # Prediction set & Conformal Risk Control
        prediction_set: list[str] | None = None
        risk_guarantee_val: float | None = None
        guarantee_type_val: str | None = None
        is_selected_val: bool | None = None

        if risk_limit is not None or coverage_target is not None:
            crc = selective_conformal or getattr(self, "selective_conformal", None)
            if crc is not None and getattr(crc, "fitted", False):
                crc_res = crc.predict(effective_probs, risk_limit=risk_limit)
                prediction_set = crc_res.prediction_set
                risk_guarantee_val = crc_res.risk_guarantee
                guarantee_type_val = crc_res.guarantee_type
                is_selected_val = crc_res.selected

                if crc_res.selected is False and active_abstention_policy.allow_abstain:
                    should_abstain = True
                    abstain_reason = "conformal_risk_limit_exceeded"
                    final_answer = None
            else:
                guarantee_type_val = "unavailable"
                risk_guarantee_val = None
                is_selected_val = None
                prediction_set = None

        elif self.conformal_predictor is not None and self.conformal_predictor.fitted:
            k_list = question.option_keys()
            prob_arr = np.array([effective_probs[k] for k in k_list])
            prediction_set = self.conformal_predictor.predict_set(prob_arr, k_list)

        # Expected value for numeric score or ordinal questions
        expected_val: float | None = None
        if question.answer_type in (AnswerType.NUMERIC_SCORE, AnswerType.ORDINAL):
            val_sum = 0.0
            has_val = False
            for opt in question.options:
                prob = effective_probs.get(opt.key, 0.0)
                if opt.numeric_value is not None:
                    val_sum += prob * opt.numeric_value
                    has_val = True
                elif opt.ordinal_rank is not None:
                    val_sum += prob * float(opt.ordinal_rank)
                    has_val = True
            if has_val:
                expected_val = float(val_sum)

        # OOD Diagnostics
        ood_result = self.ood_detector.diagnose(
            probabilities=effective_probs,
            permutation_distributions=run_distributions,
        )

        latency_ms = (time.perf_counter() - start_time) * 1000.0

        diagnostics = Diagnostics(
            backend=self.metadata.backend_name,
            latency_ms=latency_ms,
            model=self.metadata.model_name,
            level=target_level.value,
            raw_probabilities=raw_probs,
            calibrated_probabilities=calibrated_probs,
            entropy=entropy_nats,
            risk=posterior_risk,
            abstention_threshold=active_abstention_policy.min_confidence,
            number_of_permutations=len(orderings),
            template_agreement=invariance_metrics.get("permutation_agreement", 1.0),
            option_order_sensitivity=invariance_metrics.get("position_bias_score", 0.0),
            cache_usage={
                "cache_hits": self.backend.cache_stats.cache_hits,
                "cache_misses": self.backend.cache_stats.cache_misses,
                "hit_rate": self.backend.cache_stats.hit_rate,
                "tokens_reused": self.backend.cache_stats.tokens_reused,
            },
            number_of_backend_calls=backend_calls,
            scoring_method=scoring_method if is_multi_token else "next_token",
            approximated_candidates=sorted(approximated_candidates),
            ood_score=ood_result.ood_score,
            ood_warning=ood_result.warning,
        )

        # Decision-Theoretic Expected Utility Optimization
        effective_utility_matrix = utility_matrix or (
            UtilityMatrix.from_action_costs(actions, question.option_keys())
            if actions is not None
            else getattr(active_policy, "utility_matrix", None)
        )

        selected_act: str | None = None
        expected_utilities: dict[str, float] = {}
        optimal_eu: float | None = None
        action_regret: float | None = None
        is_escalated: bool = False
        escalation_reason_str: str | None = None

        if effective_utility_matrix is not None:
            best_act, best_eu, act_regret, eus = effective_utility_matrix.select_optimal_action(
                effective_probs
            )
            selected_act = best_act
            expected_utilities = eus
            optimal_eu = best_eu
            action_regret = act_regret

            # Check if escalation / human review was triggered
            if best_act in ("human_review", "escalate", "manual_review"):
                is_escalated = True
                escalation_reason_str = f"Decision-Theoretic: Action '{best_act}' maximizes expected utility ({best_eu:.2f})"

        if decision_trace:
            decision_trace.add_step(
                "decision_finalized",
                "Constructed final typed decision and action selection",
                answer=final_answer,
                confidence=top_confidence,
                abstained=should_abstain,
                selected_action=selected_act,
                optimal_utility=optimal_eu,
            )

        traj_res = None
        if track_layer_trajectory:
            traj_res = self.analyze_layer_trajectory(question)
            if diagnostics:
                diagnostics.decision_emergence_layer = traj_res.decision_emergence_layer
                diagnostics.layer_trajectory = traj_res.model_dump()

        # Choice margin and predictive entropy
        sorted_probs = [v for k, v in sorted_candidates]
        margin = (
            float(sorted_probs[0] - sorted_probs[1])
            if len(sorted_probs) > 1
            else float(sorted_probs[0])
        )
        pred_entropy = float(entropy_nats)

        # Raw vocabulary logprob and model token probability from per-call result (concurrency-safe)
        raw_vocab_lp: float | None = None
        if top_answer is not None and run_raw_vocab_lps:
            vals = [r[top_answer] for r in run_raw_vocab_lps if top_answer in r]
            if vals:
                raw_vocab_lp = float(np.mean(vals))
        raw_token_prob = float(np.exp(raw_vocab_lp)) if raw_vocab_lp is not None else None

        exec_kind = (
            "mock"
            if str(getattr(self.backend.get_metadata(), "backend_name", "")) == "mock"
            else "live"
        )

        return Decision(
            answer=final_answer,
            probabilities=effective_probs,
            confidence=top_confidence,
            choice_probability=top_confidence,
            raw_vocab_logprob=raw_vocab_lp,
            model_token_probability=raw_token_prob,
            choice_margin=margin,
            predictive_entropy=pred_entropy,
            calibrated_error_estimate=posterior_risk,
            uncertainty=uncertainty,
            level=target_level.value,
            method=method_str,
            calibrated=is_calibrated,
            calibration_status=calibration_status,
            execution_kind=exec_kind,
            abstained=should_abstain,
            reason=abstain_reason,
            risk=posterior_risk,
            prediction_set=prediction_set,
            risk_guarantee=risk_guarantee_val,
            guarantee_type=guarantee_type_val,
            selected=is_selected_val,
            expected_value=expected_val,
            selected_action=selected_act,
            expected_utilities=expected_utilities,
            optimal_action_utility=optimal_eu,
            action_regret=action_regret,
            escalated=is_escalated,
            escalation_reason=escalation_reason_str,
            decision_emergence_layer=traj_res.decision_emergence_layer if traj_res else None,
            layer_trajectory=traj_res.model_dump() if traj_res else None,
            diagnostics=diagnostics,
            trace=decision_trace,
        )

    def choose(
        self,
        prompt: str,
        choices: Sequence[str],
        level: str | DecisionLevel | None = None,
        **kwargs: Any,
    ) -> Decision:
        """Universal non-autoregressive decision interface (analogous to von.choose).

        Evaluates any typed question or natural language prompt across any arbitrary list
        of candidate choices, directly extracting normalized probabilities from model representations.

        Args:
            prompt: Question, context, or classification prompt string.
            choices: Arbitrary list of candidate string options (any length or count).
            level: 'L0' (raw single forward pass), 'L1' (zero-label debiased), 'L2' (calibrated).
            **kwargs: Extra parameters passed to decide() (e.g. actions, utility_matrix, adaptive).

        Returns:
            Structured Decision object with top answer, probabilities, confidence, and uncertainty.
        """
        q = Question.choice(text=prompt, choices=list(choices))
        return self.decide(q, level=level, **kwargs)

    def analyze_layer_trajectory(
        self,
        question: Question,
        layers: Sequence[int] | None = None,
        emergence_confidence_threshold: float = 0.65,
    ) -> Any:
        """Analyze model internal decision trajectory across transformer layer depth."""
        from anydecision.representations.trajectory import LayerTrajectoryAnalyzer

        analyzer = LayerTrajectoryAnalyzer(
            emergence_confidence_threshold=emergence_confidence_threshold
        )
        template = DEFAULT_TEMPLATES.get("structured")
        prompt = template.render(question)
        candidate_strings = {opt.key: opt.label for opt in question.options}
        return analyzer.analyze(
            backend=self.backend,
            prompt=prompt,
            candidate_strings=candidate_strings,
            question_id=question.id,
            layers=layers,
        )

    def suggest_calibration_examples(
        self,
        pool: Sequence[Question],
        budget: int = 25,
        criterion: str = "hybrid",
    ) -> list[Question]:
        """Identify and rank the most informative calibration examples from an unlabeled pool.

        Uses active learning information metrics (entropy, margin proximity, template disagreement,
        and OOD scores) to minimize annotation cost.
        """
        from anydecision.calibration.active import ActiveCalibrator, ActiveSelectionCriterion

        crit = ActiveSelectionCriterion(criterion) if isinstance(criterion, str) else criterion
        selector = ActiveCalibrator(criterion=crit)
        return selector.suggest_calibration_examples(pool=pool, engine=self, budget=budget)

    def decide_adaptive(
        self,
        question: Question,
        policy: DecisionPolicy | None = None,
        adaptive_config: Any | None = None,
        actions: dict[str, float] | None = None,
        utility_matrix: UtilityMatrix | None = None,
        **kwargs: Any,
    ) -> Decision:
        """Execute decision adaptively using confidence-triggered early exit (L0 -> L1 -> L2 -> Abstain).

        Dynamically evaluates minimal compute required to achieve target confidence,
        respecting latency SLAs and compute budgets.
        """
        from anydecision.adaptive.router import AdaptiveComputeConfig, AdaptiveComputeRouter

        if isinstance(adaptive_config, AdaptiveComputeConfig):
            cfg = adaptive_config
        elif isinstance(adaptive_config, dict):
            cfg = AdaptiveComputeConfig(**adaptive_config)
        else:
            cfg = AdaptiveComputeConfig()

        router = AdaptiveComputeRouter(config=cfg)
        return router.decide_adaptive(
            engine=self,
            question=question,
            policy=policy,
            actions=actions,
            utility_matrix=utility_matrix,
            **kwargs,
        )

    def compile(
        self,
        question: Question,
        policy: DecisionPolicy | None = None,
    ) -> CompiledExecutionPlan:
        """Compile a Question and DecisionPolicy into an inspectable, optimized execution plan."""
        active_policy = policy or self.policy
        calib_name = getattr(self.calibrator, "type", None) if self.calibrator else None
        return DecisionCompiler.compile_plan(
            question=question,
            policy=active_policy,
            backend_name=self.metadata.backend_name,
            calibration_name=calib_name,
            has_utility_matrix=active_policy.utility_matrix is not None,
        )

    def batch_decide(
        self,
        questions: Sequence[Question],
        level: str | DecisionLevel | None = None,
        **kwargs: Any,
    ) -> list[Decision]:
        """Perform batched decisions across multiple questions using vectorized model forward passes."""
        if not questions:
            return []

        target_level = (
            DecisionLevel(level) if isinstance(level, str) else (level or self.default_level)
        )

        has_multi_token = any(
            q.readout_strategy == ReadoutStrategy.MULTI_TOKEN_SEQUENCE
            or self.backend.requires_sequence_scoring(
                q.text, {opt.key: opt.label for opt in q.options}
            )
            for q in questions
        )

        can_batch_vectorized = (
            target_level == DecisionLevel.L0
            and all(q.answer_type != AnswerType.MULTI_CHOICE for q in questions)
            and not has_multi_token
            and not kwargs.get("adaptive", False)
            and not kwargs.get("track_layer_trajectory", False)
        )

        if not can_batch_vectorized:
            # Sequential fallback for multi-label, multi-token, or multi-level calibration pipelines
            return [self.decide(q, level=level, **kwargs) for q in questions]

        tmpl = DEFAULT_TEMPLATES.get("minimal")
        prompts = [tmpl.render(q) for q in questions]
        candidate_strings_list = [{opt.key: opt.label for opt in q.options} for q in questions]

        start_time = time.perf_counter()
        batch_logprobs = self.backend.batch_next_token_logprobs(prompts, candidate_strings_list)
        total_latency_ms = (time.perf_counter() - start_time) * 1000.0
        per_item_latency = total_latency_ms / max(1, len(questions))

        effective_utility_matrix = kwargs.get("utility_matrix") or getattr(
            self.policy, "utility_matrix", None
        )

        decisions = []
        for _q, lps in zip(questions, batch_logprobs, strict=False):
            probs = normalize_log_probabilities(lps)
            sorted_candidates = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            top_answer, top_confidence = sorted_candidates[0] if sorted_candidates else (None, 0.0)
            margin = (
                float(sorted_candidates[0][1] - sorted_candidates[1][1])
                if len(sorted_candidates) > 1
                else float(top_confidence)
            )
            entropy_nats = compute_entropy(list(probs.values()))
            posterior_risk = float(1.0 - top_confidence)

            should_abstain, abstain_reason = self.abstention_controller.evaluate(
                confidence=top_confidence,
                probabilities=probs,
                calibrated_risk=posterior_risk,
            )

            # Decision Theory & Action Economics in batch
            selected_act: str | None = None
            expected_utilities: dict[str, float] = {}
            optimal_eu: float | None = None
            action_regret: float | None = None
            is_escalated: bool = False
            escalation_reason_str: str | None = None

            if effective_utility_matrix is not None:
                best_act, best_eu, act_regret, eus = effective_utility_matrix.select_optimal_action(
                    probs
                )
                selected_act = best_act
                expected_utilities = eus
                optimal_eu = best_eu
                action_regret = act_regret
                if best_act in ("human_review", "escalate", "manual_review"):
                    is_escalated = True
                    escalation_reason_str = f"Decision-Theoretic: Action '{best_act}' maximizes expected utility ({best_eu:.2f})"

            diag = Diagnostics(
                backend=self.metadata.backend_name,
                latency_ms=per_item_latency,
                model=self.metadata.model_name,
                level=target_level.value,
                raw_probabilities=probs,
                entropy=entropy_nats,
                risk=posterior_risk,
                number_of_backend_calls=1,
            )

            last_raw = getattr(self.backend, "_last_raw_vocab_lps", {})
            raw_vocab_lp = last_raw.get(top_answer) if top_answer is not None else None
            raw_token_prob = float(np.exp(raw_vocab_lp)) if raw_vocab_lp is not None else None

            decisions.append(
                Decision(
                    answer=None if should_abstain else top_answer,
                    probabilities=probs,
                    confidence=top_confidence,
                    choice_probability=top_confidence,
                    raw_vocab_logprob=raw_vocab_lp,
                    model_token_probability=raw_token_prob,
                    choice_margin=margin,
                    predictive_entropy=entropy_nats,
                    calibrated_error_estimate=posterior_risk,
                    uncertainty=float(1.0 - top_confidence),
                    level=target_level.value,
                    method="batched_vectorized",
                    abstained=should_abstain,
                    reason=abstain_reason,
                    risk=posterior_risk,
                    selected_action=selected_act,
                    expected_utilities=expected_utilities,
                    optimal_action_utility=optimal_eu,
                    action_regret=action_regret,
                    escalated=is_escalated,
                    escalation_reason=escalation_reason_str,
                    diagnostics=diag,
                    latency_ms=per_item_latency,
                    backend_calls=1,
                )
            )

        return decisions

    async def async_decide(
        self,
        question: Question,
        level: str | DecisionLevel | None = None,
        **kwargs: Any,
    ) -> Decision:
        """Asynchronous decision execution."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.decide(question, level=level, **kwargs)
        )

    async def async_batch_decide(
        self,
        questions: Sequence[Question],
        level: str | DecisionLevel | None = None,
        **kwargs: Any,
    ) -> list[Decision]:
        """Asynchronous batched decisions."""
        tasks = [self.async_decide(q, level=level, **kwargs) for q in questions]
        return await asyncio.gather(*tasks)

    def calibrate(
        self,
        calibration_dataset: list[dict[str, Any]],
        method: str = "temperature",
        option_keys: list[str] | None = None,
    ) -> BaseCalibrator:
        """Fit a post-hoc calibration head on labeled validation data.

        Args:
            calibration_dataset: List of dicts, each with {'question': Question, 'label': str}
                or {'probabilities': Dict[str, float], 'label': str}.
            method: 'temperature', 'vector', 'isotonic', 'platt', 'conformal'.
            option_keys: Optional canonical class order.

        Returns:
            Fitted BaseCalibrator instance.
        """
        # Collect probability matrix and integer labels
        raw_probs_list = []
        labels_list = []
        canonical_keys = option_keys

        for item in calibration_dataset:
            if "probabilities" in item:
                probs_dict = item["probabilities"]
            else:
                q = item["question"]
                dec = self.decide(q, level=DecisionLevel.L1)
                probs_dict = dec.probabilities

            if canonical_keys is None:
                canonical_keys = sorted(list(probs_dict.keys()))

            if set(probs_dict.keys()) != set(canonical_keys):
                raise ValueError(
                    f"Inconsistent candidate options in calibration example: {sorted(list(probs_dict.keys()))} "
                    f"does not match expected canonical schema {canonical_keys}"
                )

            raw_probs_list.append([probs_dict.get(k, 0.0) for k in canonical_keys])
            lbl_str = str(item["label"])
            if lbl_str not in canonical_keys:
                raise ValueError(
                    f"Calibration label {lbl_str!r} is not part of canonical schema {canonical_keys!r}. "
                    f"Calibration requires all labels to match defined candidate options."
                )
            labels_list.append(canonical_keys.index(lbl_str))

        prob_arr = np.array(raw_probs_list, dtype=np.float64)
        lbl_arr = np.array(labels_list, dtype=np.int64)

        if method == "temperature":
            calibrator: BaseCalibrator = TemperatureScaling()
            calibrator.fit(prob_arr, lbl_arr, option_keys=canonical_keys)
            self.calibrator = calibrator
        elif method == "vector":
            calibrator = VectorScaling()
            calibrator.fit(prob_arr, lbl_arr, option_keys=canonical_keys)
            self.calibrator = calibrator
        elif method == "isotonic":
            calibrator = IsotonicCalibration()
            calibrator.fit(prob_arr, lbl_arr, option_keys=canonical_keys)
            self.calibrator = calibrator
        elif method == "platt":
            calibrator = PlattScaling()
            calibrator.fit(prob_arr, lbl_arr, option_keys=canonical_keys)
            self.calibrator = calibrator
        elif method == "conformal":
            cp = ConformalPredictor(alpha=self.policy.conformal_alpha)
            cp.fit(prob_arr, lbl_arr)
            self.conformal_predictor = cp
            calibrator = TemperatureScaling()  # Keep default temperature for point probs
        else:
            raise ValueError(f"Unknown calibration method: {method}")

        return calibrator

    def observe(
        self,
        question: Question,
        prediction: str,
        label: str,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        """Online adaptation hook for streaming labeled feedback."""
        # Execute fast L0 or L1 to obtain probability distribution
        dec = self.decide(question, level=DecisionLevel.L0)
        return self.adapter.observe(
            question_id=question.id,
            probabilities=dec.probabilities,
            prediction=prediction,
            label=label,
            metadata=metadata,
        )

    def save_calibration(
        self,
        filepath: str,
        question_schema: str = "generic",
    ) -> None:
        """Save active calibration head to a versioned, tamper-evident artifact (SHA-256; authenticity only with Ed25519 signature)."""
        if self.calibrator is None:
            raise ValueError("Cannot save: No calibration head has been fitted.")
        save_calibration_artifact(
            calibrator=self.calibrator,
            filepath=filepath,
            model=self.metadata.model_name,
            model_revision=self.metadata.model_revision,
            tokenizer_revision=self.metadata.tokenizer_revision,
            backend=self.metadata.backend_name,
            question_schema=question_schema,
        )

    def load_calibration(
        self,
        filepath: str,
        verify_model: bool = True,
    ) -> None:
        """Load and validate a saved calibration artifact."""
        calibrator, _ = load_calibration_artifact(
            filepath=filepath,
            expected_model=self.metadata.model_name if verify_model else None,
            expected_revision=self.metadata.model_revision if verify_model else None,
        )
        self.calibrator = calibrator
