"""Typed evidence, comparisons and reproducible public cards."""

from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

ReceiptSourceType = Literal[
    "user_text", "prior_video", "sec_edgar", "usaspending",
    "treasury_fiscal", "bls_economy", "fda_enforcement",
    "congress_gov", "fec", "court_record", "public_record",
]
ReceiptVerdict = Literal["matches", "contradicts", "qualified_or_omitted", "dodged", "unverifiable"]
Seconds = Annotated[float, Field(ge=0)]


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class ReceiptItem(_Record):
    receipt_id: str = Field(pattern=r"\S")
    source_type: ReceiptSourceType
    title: str
    citation: str = Field(pattern=r"\S")
    url: str | None = None
    excerpt: str
    period_or_date: str | None = None
    timestamp_s: Seconds | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ClaimReceiptAudit(_Record):
    claim_text: str
    video_start_s: Seconds
    video_end_s: Seconds
    receipt_id: str | None = None
    receipt_source_type: ReceiptSourceType | None = None
    receipt_citation: str | None = None
    receipt_url: str | None = None
    verdict: ReceiptVerdict
    explanation: str
    benign_reading: str = ""
    citation_verified: bool = False

    @model_validator(mode="after")
    def ordered_interval(self) -> Self:
        if self.video_end_s < self.video_start_s:
            raise ValueError("video_end_s precedes video_start_s")
        return self


class ThenVsNowPair(_Record):
    topic: str
    prior_timestamp_s: Seconds
    prior_quote: str
    current_timestamp_s: Seconds
    current_quote: str
    shift_type: Literal["direct_reversal", "quiet_walkback", "shifting_definition", "consistent"]
    explanation: str
    benign_reading: str


class QaTurn(_Record):
    turn_index: int = Field(ge=0)
    start_s: Seconds
    end_s: Seconds
    speaker_role: Literal["questioner", "respondent", "other"]
    turn_type: Literal["control", "probe", "opening", "other"]
    text_summary: str
    stimulus_t0_s: Seconds | None = None

    @model_validator(mode="after")
    def ordered_interval(self) -> Self:
        if self.end_s < self.start_s:
            raise ValueError("end_s precedes start_s")
        return self


class ReceiptCard(_Record):
    card_version: str = "1.0"
    brand_name: str = "GLASS HOUSE"
    clip_id: str
    speaker: str
    event_title: str
    event_date: str | None = None
    verdict_stamp: Literal[
        "CONFLICTS WITH RECORD", "MATCHES RECORD", "DODGED QUESTION", "NEEDS RECEIPT",
    ]
    quote_on_tape: str
    quote_timestamp_label: str
    primary_citation: str
    primary_url: str | None = None
    cluster_summary: str
    benign_counter_read: str
    sharpest_follow_up: str
    # Cards saved before the score was introduced still render without a badge.
    deception_confidence: dict[str, Any] | None = None
    is_historical_showcase: bool = False
    repro_hash: str
