"""Configuration, hard API limits, pricing constants, and lawful-use guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MANIFESTS_DIR = DATA_DIR / "manifests"
VIDEOS_DIR = DATA_DIR / "videos"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Official GPT-6.3 Astra model constants (verified from OpenAI Developer Docs)
ASTRA_MODEL_ID = "gpt-6.3-astra"
ASTRA_KNOWLEDGE_CUTOFF = "2026-05-18"
ASTRA_CONTEXT_WINDOW = 1_050_000
ASTRA_MAX_INPUT_TOKENS = 922_000
ASTRA_LONG_CONTEXT_CLIFF_TOKENS = 272_000
SAFE_INPUT_TOKEN_CEILING = 250_000  # Hard safety guard below 272K 2x pricing cliff

# Decoded audio hard cap per request (64 MiB official OpenAI limit)
OPENAI_MAX_DECODED_AUDIO_BYTES = 64 * 1024 * 1024
SAFE_DECODED_AUDIO_BYTES = 58 * 1024 * 1024  # 58 MiB safety ceiling
MIN_AUDIO_SLICE_SECONDS = 0.015  # >= 12.5 ms official minimum (15 ms safe margin)

# Inline total payload ceiling (512 MiB official OpenAI limit)
SAFE_INLINE_PAYLOAD_BYTES = 400 * 1024 * 1024

# Official USD pricing per 1M tokens (Standard tier, short vs long context)
@dataclass(frozen=True)
class PricingTier:
    input_per_m: float
    cached_input_per_m: float
    cache_write_30m_per_m: float
    output_per_m: float


SHORT_CONTEXT_PRICING = PricingTier(
    input_per_m=8.00,
    cached_input_per_m=0.40,
    cache_write_30m_per_m=10.00,
    output_per_m=40.00,
)
LONG_CONTEXT_PRICING = PricingTier(
    input_per_m=16.00,
    cached_input_per_m=0.80,
    cache_write_30m_per_m=20.00,
    output_per_m=60.00,
)

# Official audio billing rate: 20 billable input tokens per second (1,200/min)
AUDIO_BILLABLE_TOKENS_PER_SEC = 20.0

LAWFUL_USE_NOTICE = (
    "VERITAS is strictly for research benchmarking, forensic behavioral-signal auditing, "
    "consented training/entertainment analysis, and calibration evaluation. Outputs represent "
    "calibrated statistical deception-signal estimates with explicit uncertainty/abstention, "
    "NOT proof of lying. Prohibited for autonomous legal, hiring, workplace, education, or "
    "unconsented biometric surveillance decisions."
)


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_tokens: int = 0,
    batch_discount: bool = False,
) -> float:
    """Compute exact GPT-6.3 Astra USD cost, including the 272K long-context cliff."""
    tier = (
        LONG_CONTEXT_PRICING
        if input_tokens > ASTRA_LONG_CONTEXT_CLIFF_TOKENS
        else SHORT_CONTEXT_PRICING
    )
    uncached_input = max(0, input_tokens - cached_input_tokens - cache_write_tokens)
    cost = (
        (uncached_input / 1_000_000.0) * tier.input_per_m
        + (cached_input_tokens / 1_000_000.0) * tier.cached_input_per_m
        + (cache_write_tokens / 1_000_000.0) * tier.cache_write_30m_per_m
        + (output_tokens / 1_000_000.0) * tier.output_per_m
    )
    return cost * 0.5 if batch_discount else cost
