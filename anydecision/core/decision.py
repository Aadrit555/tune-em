"""Strongly typed Decision output object."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from anydecision.core.types import DecisionTrace, Diagnostics


class Decision(BaseModel):
    """A strongly typed decision produced directly from LLM probability distributions.

    Unlike free-form generated text, this contains the mathematically normalized
    probabilities, calibration state, uncertainty quantification, and selective
    prediction / abstention flags.
    """

    answer: str | None = Field(
        default=None, description="The winning option key, or None if the engine abstained."
    )
    labels: list[str] | None = Field(
        default=None,
        description="Selected active labels for multi-label decisions where P(label_i = true | x) meets threshold.",
    )
    probabilities: dict[str, float] = Field(
        default_factory=dict,
        description="Normalized probability distribution over all valid candidate keys.",
    )
    confidence: float = Field(
        default=0.0,
        description="Probability or calibrated score assigned to the top choice [0.0, 1.0].",
    )
    choice_probability: float | None = Field(
        default=None,
        description="Probability conditional on candidate set P(candidate | prompt, candidate set).",
    )
    raw_vocab_logprob: float | None = Field(
        default=None,
        description="Raw model log-probability in unconstrained vocabulary log P(token | prompt).",
    )
    model_token_probability: float | None = Field(
        default=None,
        description="Raw model probability in unconstrained vocabulary exp(raw_vocab_logprob).",
    )
    choice_margin: float | None = Field(
        default=None,
        description="Probability difference between top-1 and top-2 candidate choices P(top_1) - P(top_2).",
    )
    predictive_entropy: float | None = Field(
        default=None, description="Shannon entropy of the candidate distribution in nats."
    )
    calibrated_error_estimate: float | None = Field(
        default=None,
        description="Calibrated expected posterior error rate or empirical risk estimate.",
    )
    uncertainty: float = Field(
        default=0.0,
        description="Epistemic or aleatoric uncertainty measure (e.g. 1.0 - confidence or normalized entropy).",
    )
    level: str = Field(
        default="L0",
        description="Decision pipeline level: L0 (raw), L1 (zero-label debiased), L2 (calibrated).",
    )
    method: str = Field(
        default="raw",
        description="Readout / aggregation method used (e.g. 'zero_label', 'temperature_scaling', 'conformal').",
    )
    calibrated: bool = Field(
        default=False, description="Whether a statistical calibration transform was applied."
    )
    calibration_status: str = Field(
        default="not_requested",
        description="Explicit calibration status: 'applied', 'not_fitted', or 'not_requested'.",
    )
    execution_kind: str = Field(
        default="live",
        description="Execution kind: 'live' for real model inference or 'mock' for deterministic test backend.",
    )
    abstained: bool = Field(
        default=False,
        description="True if the engine decided NOT to force a single prediction due to insufficient confidence or excessive risk.",
    )
    reason: str | None = Field(
        default=None,
        description="Reason code if abstained (e.g. 'insufficient_confidence', 'target_error_exceeded', 'entropy_too_high').",
    )
    risk: float = Field(
        default=0.0,
        description="Estimated risk or posterior error probability for taking this decision.",
    )
    prediction_set: list[str] | None = Field(
        default=None,
        description="Calibrated candidate prediction set with coverage guarantees (e.g. from conformal prediction).",
    )
    risk_guarantee: float | None = Field(
        default=None,
        description="Formal certified finite-sample upper bound on expected risk under selective prediction.",
    )
    guarantee_type: str | None = Field(
        default=None,
        description="Guarantee tier: 'formal_conformal', 'high_confidence_empirical', 'heuristic', or 'unavailable'.",
    )
    selected: bool | None = Field(
        default=None,
        description="Conformal risk control selection flag: True if passed certified risk threshold.",
    )
    expected_value: float | None = Field(
        default=None,
        description="Probability-weighted expected value for numeric score or ordinal questions.",
    )
    # Decision Theory & Action Economics
    selected_action: str | None = Field(
        default=None,
        description="Optimal operational action maximizing Expected Utility EU(a) = sum_y P(y|x) U(a, y).",
    )
    expected_utilities: dict[str, float] = Field(
        default_factory=dict, description="Mapping of action -> Expected Utility EU(a)."
    )
    optimal_action_utility: float | None = Field(
        default=None, description="Maximum expected utility achieved by the selected action."
    )
    action_regret: float | None = Field(
        default=None, description="Regret or utility gap between top-1 and second-best action."
    )
    escalated: bool = Field(
        default=False, description="Whether decision policy triggered escalation to human review."
    )
    escalation_reason: str | None = Field(
        default=None, description="Diagnostic explanation if escalated to human review."
    )
    diagnostics: Diagnostics | None = Field(
        default=None, description="In-depth observable decision diagnostics and system metrics."
    )
    # Adaptive Compute Accounting
    compute_path: list[str] = Field(
        default_factory=lambda: ["L0"],
        description="Sequence of levels/readouts traversed during inference (e.g. ['L0'], ['L0', 'L1', 'L2']).",
    )
    backend_calls: int = Field(
        default=1,
        description="Total number of backend model forward passes required for this decision.",
    )
    layers_executed: int | None = Field(
        default=None, description="Total or maximum layer depth executed."
    )
    tokens_processed: int = Field(
        default=0, description="Total number of input/candidate tokens processed."
    )
    tokens_estimated: bool = Field(
        default=True,
        description="True when tokens_processed is estimated rather than measured with the model tokenizer.",
    )
    exit_reason: str | None = Field(
        default=None,
        description="Adaptive exit reason (e.g. l0_confident, l1_confident, budget_exhausted, latency_sla, l2_complete).",
    )
    latency_ms: float = Field(default=0.0, description="Total execution latency in milliseconds.")
    decision_emergence_layer: int | None = Field(
        default=None,
        description="Earliest transformer layer where decision emerged with confidence.",
    )
    layer_trajectory: dict[str, Any] | None = Field(
        default=None, description="Layer-by-layer trajectory dynamics across transformer depth."
    )
    trace: DecisionTrace | None = Field(
        default=None, description="Step-by-step execution trace when requested."
    )

    def to_dict(self) -> dict[str, Any]:
        """Convert decision to a dictionary representation."""
        return self.model_dump()

    def to_json(self, indent: int = 2) -> str:
        """Serialize decision to JSON string."""
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def summary(self) -> str:
        """Return a human-readable one-line summary."""
        if self.abstained:
            return f"Decision: ABSTAINED (reason: {self.reason}, risk: {self.risk:.3f}, level: {self.level})"
        if self.labels is not None:
            return (
                f"Decision (multi-label): {self.labels} (confidence: {self.confidence:.2%}, "
                f"uncertainty: {self.uncertainty:.3f}, level: {self.level}, method: {self.method})"
            )
        return (
            f"Decision: '{self.answer}' (confidence: {self.confidence:.2%}, "
            f"uncertainty: {self.uncertainty:.3f}, level: {self.level}, method: {self.method})"
        )
