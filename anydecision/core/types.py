"""Core types and data models for anydecision."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AnswerType(str, Enum):
    """Supported question and answer paradigms."""

    BINARY = "binary"
    CHOICE = "choice"
    ORDINAL = "ordinal"
    NUMERIC_SCORE = "numeric_score"
    MULTI_CHOICE = "multi_choice"
    CUSTOM = "custom"


class DecisionLevel(str, Enum):
    """Decision confidence and robustness level."""

    L0 = "L0"  # Raw model probabilities
    L1 = "L1"  # Zero-label invariance & prompt aggregation
    L2 = "L2"  # Statistically calibrated layer


class ReadoutStrategy(str, Enum):
    """Method used to extract token or sequence probability."""

    NEXT_TOKEN = "next_token"
    MULTI_TOKEN_SEQUENCE = "multi_token_sequence"
    LENGTH_NORMALIZED = "length_normalized"
    CONDITIONAL_SPAN = "conditional_span"


class OptionDefinition(BaseModel):
    """Definition of an individual candidate answer option."""

    key: str = Field(description="Unique key or identifier for this option within the question.")
    label: str = Field(description="Display text or verbatim string the model is prompted on.")
    description: str | None = Field(
        default=None, description="Optional semantic context or explanation."
    )
    ordinal_rank: int | None = Field(
        default=None, description="Integer rank for ordinal questions."
    )
    numeric_value: float | None = Field(
        default=None, description="Continuous or discrete score value."
    )
    metadata: dict[str, Any] = Field(default_factory=dict, description="Arbitrary metadata.")


class Diagnostics(BaseModel):
    """Observable statistics and diagnostics for a decision."""

    backend: str = Field(default="unknown", description="Inference backend name.")
    latency_ms: float = Field(
        default=0.0, description="End-to-end decision latency in milliseconds."
    )
    model: str = Field(default="unknown", description="Model identifier.")
    level: str = Field(default="L0", description="Decision level (L0, L1, L2).")
    raw_probabilities: dict[str, float] = Field(
        default_factory=dict, description="Uncalibrated probabilities."
    )
    calibrated_probabilities: dict[str, float] | None = Field(
        default=None, description="Calibrated probabilities."
    )
    entropy: float = Field(default=0.0, description="Shannon entropy of the distribution in nats.")
    risk: float = Field(default=0.0, description="Estimated posterior risk or expected error.")
    abstention_threshold: float | None = Field(
        default=None, description="Effective threshold for selective prediction."
    )
    number_of_permutations: int = Field(
        default=1, description="Number of option orderings evaluated."
    )
    template_agreement: float = Field(
        default=1.0, description="Agreement fraction across prompt templates [0, 1]."
    )
    option_order_sensitivity: float = Field(
        default=0.0, description="Permutation TV distance / variance [0, 1]."
    )
    cache_usage: dict[str, Any] = Field(default_factory=dict, description="Prefix cache metrics.")
    number_of_backend_calls: int = Field(default=1, description="Total backend forward calls made.")
    scoring_method: str | None = Field(
        default=None, description="Token or sequence scoring method used."
    )
    approximated_candidates: list[str] = Field(
        default_factory=list,
        description="Candidate keys whose scores relied on top-k or fallback approximation.",
    )
    compute_path: list[str] = Field(
        default_factory=lambda: ["L0"], description="Sequence of levels/readouts executed."
    )
    layers_executed: int | None = Field(
        default=None, description="Number of model layers executed."
    )
    tokens_processed: int = Field(
        default=0, description="Total tokens processed across all forward passes."
    )
    tokens_estimated: bool = Field(
        default=True,
        description="True when token counts are estimates, not exact tokenizer counts.",
    )
    exit_reason: str | None = Field(
        default=None,
        description="Adaptive exit reason (e.g. l0_confident, l1_confident, budget_exhausted, latency_sla, l2_complete).",
    )
    ood_score: float | None = Field(
        default=None,
        description="Distribution-shift suspicion heuristic score (not validated OOD detection).",
    )
    ood_warning: str | None = Field(
        default=None, description="OOD diagnostic caution message if triggered."
    )
    decision_emergence_layer: int | None = Field(
        default=None, description="Earliest transformer layer where decision emerged."
    )
    layer_trajectory: dict[str, Any] | None = Field(
        default=None, description="Trajectory dynamics across layer depth."
    )


class TraceStep(BaseModel):
    """A single step in a decision trace."""

    step_name: str
    description: str
    data: dict[str, Any] = Field(default_factory=dict)


class DecisionTrace(BaseModel):
    """Full research-grade step-by-step audit trace for a decision."""

    question_id: str
    steps: list[TraceStep] = Field(default_factory=list)

    def add_step(self, step_name: str, description: str, **data: Any) -> None:
        self.steps.append(TraceStep(step_name=step_name, description=description, data=data))
