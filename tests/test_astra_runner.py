"""Tests for GPT-6.3 Astra pricing cliff math, BudgetLedger hard caps, and logprobs softmax extraction."""

from __future__ import annotations

import math
import pytest

from veritas.astra.responses_runner import (
    BudgetLedger,
    extract_binary_verdict_prob_from_logprobs,
)
from veritas.config import ASTRA_LONG_CONTEXT_CLIFF_TOKENS, estimate_cost_usd


def test_pricing_short_vs_long_context_cliff() -> None:
    # Short context: <= 272,000 input tokens ($8/1M input, $0.40/1M cached, $40/1M output)
    c_short = estimate_cost_usd(input_tokens=200_000, output_tokens=1_000, cached_input_tokens=100_000)
    expected_short = (100_000 / 1e6) * 8.0 + (100_000 / 1e6) * 0.4 + (1_000 / 1e6) * 40.0
    assert abs(c_short - expected_short) < 1e-9

    # Crossing 272K cliff doubles input/cached rates and raises output to $60/1M on ENTIRE request
    c_long = estimate_cost_usd(
        input_tokens=ASTRA_LONG_CONTEXT_CLIFF_TOKENS + 1,
        output_tokens=1_000,
        cached_input_tokens=0,
    )
    assert c_long > (272_001 / 1e6) * 16.0


def test_budget_ledger_enforces_hard_cap() -> None:
    ledger = BudgetLedger(max_budget_usd=0.05)
    ledger.record(input_tokens=10_000, output_tokens=2_000)  # $0.08 + $0.08 = $0.16
    with pytest.raises(RuntimeError, match="BudgetLedger hard cap reached"):
        ledger.check_budget()


def test_logprobs_extracts_binary_verdict_probability() -> None:
    token_logprobs = [
        {"token": '{"', "logprob": -0.01, "top_logprobs": []},
        {"token": "binary_leaning", "logprob": -0.01, "top_logprobs": []},
        {"token": '":"', "logprob": -0.01, "top_logprobs": []},
        {
            "token": "DE",
            "logprob": math.log(0.75),
            "top_logprobs": [
                {"token": "DE", "logprob": math.log(0.75)},
                {"token": "TR", "logprob": math.log(0.25)},
            ],
        },
        {"token": "CEPTIVE", "logprob": -0.001, "top_logprobs": []},
    ]
    p = extract_binary_verdict_prob_from_logprobs(token_logprobs)
    assert p is not None
    assert abs(p - 0.75) < 1e-5
