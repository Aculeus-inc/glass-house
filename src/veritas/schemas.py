"""Strict Pydantic schemas for datasets, cues, contenders, grounding, and leaderboards."""

from __future__ import annotations

from typing import Literal, Optional, Self
from pydantic import AliasChoices, AliasPath, BaseModel, Field, field_validator


LabelInt = Literal[0, 1]  # 0 = truthful, 1 = deceptive
TierName = Literal["tier_a_public", "tier_b_post_cutoff", "tier_c_hard_negative"]
DecisionClass = Literal["TRUTHFUL", "DECEPTIVE", "ABSTAIN"]
CueChannel = Literal["visual", "acoustic", "cross_modal", "verbal", "baseline_delta"]
IntakeStatus = Literal[
    "ELIGIBLE_COMPARATIVE_GROUP",
    "ELIGIBLE_WITH_BASELINE",
    "ELIGIBLE_SUSTAINED_SELF_BASELINE",
    "AUTO_ABSTAIN_INSUFFICIENT_CONTEXT",
]


class ClipRecord(BaseModel):
    clip_id: str
    dataset: str
    tier: TierName
    domain: str
    speaker_id: str
    label: LabelInt
    video_path: str
    duration_seconds: float = Field(gt=0.0)
    transcript: Optional[str] = None
    source_url: Optional[str] = None
    source_date: Optional[str] = None  # YYYY-MM-DD
    baseline_window: Optional[tuple[float, float]] = None
    target_window: Optional[tuple[float, float]] = None
    confounder_tags: list[str] = Field(default_factory=list)
    memorization_quarantined: bool = False
    quarantine_reason: Optional[str] = None
    notes: Optional[str] = None
    is_historical_showcase: bool = False
    arena: Optional[str] = None
    speaker_role: Optional[str] = None
    event_title: Optional[str] = None
    event_date: Optional[str] = None
    known_receipts: list[dict] = Field(default_factory=list)


class GroundedCue(BaseModel):
    start_s: float = Field(ge=0.0)
    end_s: float = Field(ge=0.0)
    channel: CueChannel
    cue_type: str
    description: str
    direction: Literal["deceptive_signal", "truthful_signal", "ambiguous"]
    strength: float = Field(ge=0.0, le=1.0)
    baseline_comparison: Optional[str] = None
    benign_alternative: str
    crop_box: Optional[dict[str, int]] = None  # {x, y, width, height}
    verified: Optional[bool] = None
    verification_note: Optional[str] = None
    frame_artifact_paths: list[str] = Field(default_factory=list)
    stimulus_t0_s: Optional[float] = Field(default=None, ge=0.0)
    onset_delay_s: Optional[float] = None
    indicator_code: Optional[str] = None
    cluster_id: Optional[str] = None

    @field_validator("end_s")
    @classmethod
    def end_not_before_start(cls, v: float, info) -> float:
        start = info.data.get("start_s", 0.0)
        if v < start:
            raise ValueError(f"end_s ({v}) < start_s ({start})")
        return v


class VideoReadTraceEntry(BaseModel):
    call_id: str
    call_type: Literal["video_metadata_call", "video_read_call"]
    start_seconds: Optional[float] = None
    end_seconds: Optional[float] = None
    modalities: list[str] = Field(default_factory=list)
    fps: Optional[float] = None
    crop: Optional[dict[str, int]] = None
    size: Optional[dict[str, int]] = None
    frames_returned: int = 0
    audio_bytes_decoded: int = 0
    diagnostic: Optional[str] = None
    saved_frame_paths: list[str] = Field(default_factory=list)


class ContenderPrediction(BaseModel):
    clip_id: str
    contender_id: str
    speaker_id: str
    dataset: str
    tier: TierName
    label: LabelInt

    # Raw (uncalibrated) model scores
    raw_score: float = Field(ge=0.0, le=1.0)
    logit_score: Optional[float] = None  # Derived from token logprobs when available
    verbal_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    # Calibrated outputs (populated strictly out-of-fold by calibration engine)
    calibrated_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ci_low: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ci_high: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    decision: Optional[DecisionClass] = None

    # Auditable evidence
    summary: str = ""
    within_subject_baseline_summary: str = ""
    strongest_benign_explanation: str = ""
    prosecution_brief: Optional[str] = None
    defense_brief: Optional[str] = None
    intake_status: Optional[IntakeStatus] = None
    intake_reason: Optional[str] = None
    reference_clip_ids: list[str] = Field(default_factory=list)
    cues: list[GroundedCue] = Field(default_factory=list)
    stimulus_events: list[dict] = Field(default_factory=list)
    tba_clusters: list[dict] = Field(default_factory=list)
    directness_audit: Optional[dict] = None
    verifiability_audit: Optional[dict] = None
    follow_up_questions: list[dict] = Field(default_factory=list)
    qa_turns: list[dict] = Field(default_factory=list)
    receipt_audits: list[dict] = Field(
        default_factory=list, validation_alias=AliasChoices("receipt_audits", AliasPath("extra", "receipt_audits")),
    )
    then_vs_now_pairs: list[dict] = Field(default_factory=list)
    regime_mode: Optional[str] = None
    citation_grounding_rate: Optional[float] = None
    known_receipts: list[dict] = Field(default_factory=list)
    video_read_trace: list[VideoReadTraceEntry] = Field(default_factory=list)

    # Operational telemetry & policy auditing
    refused: bool = False
    refusal_reason: Optional[str] = None
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    peak_request_input_tokens: int = 0
    total_decoded_audio_bytes: int = 0
    cost_usd: float = 0.0
    latency_seconds: float = 0.0
    api_turns: int = 0
    cliff_breached: bool = False
    audio_cap_breached: bool = False
    error: Optional[str] = None

    def model_copy(self, *, update=None, deep: bool = False) -> Self:
        # Pydantic copy updates bypass validation aliases used by legacy audit extensions.
        if update and "receipt_audits" not in update and isinstance(update.get("extra"), dict):
            if "receipt_audits" in update["extra"]:
                update = dict(update, receipt_audits=update["extra"]["receipt_audits"])
        return super().model_copy(update=update, deep=deep)


class ContenderMetrics(BaseModel):
    contender_id: str
    n_clips: int
    n_uncontaminated: int
    n_refused: int
    n_errors: int

    # Discrimination
    auroc_all: Optional[float] = None
    auroc_uncontaminated: Optional[float] = None
    auroc_ci_low: Optional[float] = None
    auroc_ci_high: Optional[float] = None
    auroc_by_dataset: dict[str, Optional[float]] = Field(default_factory=dict)

    # Lift vs baselines
    delta_auroc_vs_b0: Optional[float] = None
    delong_p_vs_b0: Optional[float] = None
    delta_auroc_vs_b1: Optional[float] = None
    delong_p_vs_b1: Optional[float] = None

    # Calibration & selective abstention
    ece_uncontaminated: Optional[float] = None
    brier_score: Optional[float] = None
    brier_skill_score: Optional[float] = None
    aurc: Optional[float] = None
    selective_accuracy_at_coverage: dict[str, Optional[float]] = Field(default_factory=dict)
    monotonic_selective_accuracy: bool = False

    # Confounder resilience & grounding
    hard_negative_fpr: Optional[float] = None
    grounding_verified_rate: Optional[float] = None
    total_cues_audited: int = 0

    # Unit economics & envelope compliance
    total_cost_usd: float = 0.0
    cost_per_video_minute_usd: float = 0.0
    max_peak_input_tokens: int = 0
    max_decoded_audio_bytes: int = 0
    cliff_breaches: int = 0
    audio_cap_breaches: int = 0

    # Gate verdict
    gate_passed: bool = False
    gate_failures: list[str] = Field(default_factory=list)
