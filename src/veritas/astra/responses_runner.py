"""Stateless Zero-Data-Retention Responses API runner for GPT-6.3 Astra.

Handles client-side `video_read` tool loops, native `input_audio`, structured outputs,
`logprobs` extraction, exact USD cost accounting, hard dollar budget caps, and the
272K input-token pricing cliff guard.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from openai import OpenAI

from veritas.astra.client_video import ClientVideoSession
from veritas.config import (
    ASTRA_LONG_CONTEXT_CLIFF_TOKENS,
    ASTRA_MODEL_ID,
    SAFE_INPUT_TOKEN_CEILING,
    estimate_cost_usd,
)
from veritas.schemas import VideoReadTraceEntry


@dataclass
class BudgetLedger:
    max_budget_usd: float = 15.0
    spent_usd: float = 0.0
    total_input_tokens: int = 0
    total_cached_tokens: int = 0
    total_output_tokens: int = 0
    total_requests: int = 0

    def record(
        self,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        cost = estimate_cost_usd(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_input_tokens=cached_tokens,
            cache_write_tokens=cache_write_tokens,
        )
        self.spent_usd += cost
        self.total_input_tokens += input_tokens
        self.total_cached_tokens += cached_tokens
        self.total_output_tokens += output_tokens
        self.total_requests += 1
        return cost

    def check_budget(self) -> None:
        if self.spent_usd >= self.max_budget_usd:
            raise RuntimeError(
                f"BudgetLedger hard cap reached: ${self.spent_usd:.4f} >= ${self.max_budget_usd:.4f}"
            )


@dataclass
class AstraRunResult:
    output_text: str
    parsed_json: Optional[dict[str, Any]] = None
    refused: bool = False
    refusal_reason: Optional[str] = None
    token_logprobs: list[dict[str, Any]] = field(default_factory=list)
    logit_deceptive_prob: Optional[float] = None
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
    video_read_trace: list[VideoReadTraceEntry] = field(default_factory=list)
    raw_status: str = "completed"


def extract_output_logprobs(response: Any) -> list[dict[str, Any]]:
    """Extract per-token logprobs from a Responses API output message if present."""
    out: list[dict[str, Any]] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for part in getattr(item, "content", []) or []:
            lps = getattr(part, "logprobs", None)
            if not lps:
                continue
            for lp in lps:
                top = []
                for t in getattr(lp, "top_logprobs", []) or []:
                    top.append({"token": getattr(t, "token", ""), "logprob": float(getattr(t, "logprob", -99.0))})
                out.append(
                    {
                        "token": getattr(lp, "token", ""),
                        "logprob": float(getattr(lp, "logprob", -99.0)),
                        "top_logprobs": top,
                    }
                )
    return out


def extract_binary_verdict_prob_from_logprobs(
    token_logprobs: list[dict[str, Any]],
    positive_tokens: tuple[str, ...] = ("DECEPTIVE", "deceptive", "LIE", "lie", "1"),
    negative_tokens: tuple[str, ...] = ("TRUTHFUL", "truthful", "TRUTH", "truth", "0"),
) -> Optional[float]:
    """Compute softmax probability of positive vs negative verdict token from top_logprobs.

    Looks for the token position right after `"verdict"` or `"binary_leaning"` in JSON output
    where top_logprobs contain opposing class prefixes (e.g. `DE` vs `TR`).
    """
    if not token_logprobs:
        return None

    pos_prefixes = tuple(p.lower() for p in positive_tokens)
    neg_prefixes = tuple(n.lower() for n in negative_tokens)

    # Find the exact token index where `"binary_leaning"` or `"verdict"` first completes
    joined_so_far = ""
    key_positions: list[int] = []
    prev_has_key = False
    for i, entry in enumerate(token_logprobs):
        joined_so_far += entry["token"]
        tail = joined_so_far[-36:]
        cur_has_key = '"binary_leaning"' in tail or '"verdict"' in tail
        if cur_has_key and not prev_has_key:
            key_positions.append(i)
        prev_has_key = cur_has_key

    search_indices = (
        list(range(key_positions[-1], min(len(token_logprobs), key_positions[-1] + 10)))
        if key_positions
        else list(range(len(token_logprobs)))
    )

    for idx in search_indices:
        entry = token_logprobs[idx]
        tops = entry.get("top_logprobs") or []
        if not tops:
            continue
        pos_mass = 0.0
        neg_mass = 0.0
        for cand in tops:
            tok = cand["token"].strip().strip('"').strip("'").lower()
            if not tok:
                continue
            prob = math.exp(cand["logprob"])
            if any(p.startswith(tok) for p in pos_prefixes) and not any(n.startswith(tok) for n in neg_prefixes):
                pos_mass += prob
            elif any(n.startswith(tok) for n in neg_prefixes) and not any(p.startswith(tok) for p in pos_prefixes):
                neg_mass += prob
        if pos_mass > 0.0 and neg_mass > 0.0:
            return round(pos_mass / (pos_mass + neg_mass), 6)
        if pos_mass > 0.5 and neg_mass == 0.0:
            return round(min(0.999, pos_mass), 6)
        if neg_mass > 0.5 and pos_mass == 0.0:
            return round(max(0.001, 1.0 - neg_mass), 6)
    return None


def _response_output_to_replay_items(response: Any) -> list[dict[str, Any]]:
    """Serialize response.output items for stateless HTTP replay (store=False)."""
    items: list[dict[str, Any]] = []
    for item in getattr(response, "output", []) or []:
        if hasattr(item, "model_dump"):
            dumped = item.model_dump(exclude_none=True)
        elif isinstance(item, dict):
            dumped = dict(item)
        else:
            continue
        items.append(dumped)
    return items


def _detect_refusal(response: Any) -> tuple[bool, Optional[str]]:
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for part in getattr(item, "content", []) or []:
            if getattr(part, "type", None) == "refusal":
                return True, str(getattr(part, "refusal", "Refused by model policy"))
    return False, None


class AstraResponsesRunner:
    """Runs GPT-6.3 Astra text, native audio, or client-side video_read analyses."""

    def __init__(
        self,
        model: str = ASTRA_MODEL_ID,
        ledger: Optional[BudgetLedger] = None,
        client: Optional[OpenAI] = None,
    ) -> None:
        self.model = model
        self.ledger = ledger or BudgetLedger()
        self.client = client or OpenAI()

    def run_text_or_audio(
        self,
        instructions: str,
        user_content: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
        schema_name: str = "veritas_output",
        reasoning_effort: str = "medium",
        include_logprobs: bool = True,
        max_output_tokens: int = 4096,
    ) -> AstraRunResult:
        return self._run_loop(
            instructions=instructions,
            initial_user_content=user_content,
            video_session=None,
            json_schema=json_schema,
            schema_name=schema_name,
            reasoning_effort=reasoning_effort,
            include_logprobs=include_logprobs,
            max_output_tokens=max_output_tokens,
            max_turns=1,
        )

    def run_client_video(
        self,
        video_path: str | Path,
        video_id: str,
        instructions: str,
        prompt_text: str,
        json_schema: Optional[dict[str, Any]] = None,
        schema_name: str = "veritas_video_output",
        reasoning_effort: str = "medium",
        include_logprobs: bool = True,
        max_output_tokens: int = 6000,
        max_turns: int = 8,
        trace_artifact_dir: Optional[Path] = None,
        extra_text_context: Optional[str] = None,
    ) -> AstraRunResult:
        session = ClientVideoSession(
            video_id=video_id,
            video_path=Path(video_path),
            trace_artifact_dir=trace_artifact_dir,
        )
        content: list[dict[str, Any]] = [
            {
                "type": "input_video_reference",
                "execution": "client",
                "video_id": video_id,
            },
            {"type": "input_text", "text": prompt_text},
        ]
        if extra_text_context:
            content.append({"type": "input_text", "text": extra_text_context})
        return self._run_loop(
            instructions=instructions,
            initial_user_content=content,
            video_session=session,
            json_schema=json_schema,
            schema_name=schema_name,
            reasoning_effort=reasoning_effort,
            include_logprobs=include_logprobs,
            max_output_tokens=max_output_tokens,
            max_turns=max_turns,
        )

    def _run_loop(
        self,
        instructions: str,
        initial_user_content: list[dict[str, Any]],
        video_session: Optional[ClientVideoSession],
        json_schema: Optional[dict[str, Any]],
        schema_name: str,
        reasoning_effort: str,
        include_logprobs: bool,
        max_output_tokens: int,
        max_turns: int,
    ) -> AstraRunResult:
        t0 = time.perf_counter()
        input_items: list[dict[str, Any]] = [{"role": "user", "content": initial_user_content}]
        tools: list[dict[str, Any]] = (
            [{"type": "video_read", "execution": "client"}] if video_session is not None else []
        )

        include_fields = ["reasoning.encrypted_content"]
        if include_logprobs:
            include_fields.append("message.output_text.logprobs")

        text_cfg: Optional[dict[str, Any]] = None
        if json_schema is not None:
            text_cfg = {
                "format": {
                    "type": "json_schema",
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                }
            }

        total_in = 0
        total_cached = 0
        total_out = 0
        peak_in = 0
        total_cost = 0.0
        cliff_breached = False
        turns = 0
        last_response: Any = None

        for turn in range(1, max_turns + 1):
            self.ledger.check_budget()
            turns = turn

            kwargs: dict[str, Any] = {
                "model": self.model,
                "instructions": instructions,
                "input": input_items,
                "store": False,
                "include": include_fields,
                "reasoning": {"effort": reasoning_effort},
                "max_output_tokens": max_output_tokens,
            }
            if tools:
                kwargs["tools"] = tools
            if text_cfg is not None:
                kwargs["text"] = text_cfg
            if include_logprobs:
                kwargs["top_logprobs"] = 10

            # Retry once without logprobs if API rejects logprobs on a specific config
            try:
                response = self.client.responses.create(**kwargs)
            except Exception as exc:
                if include_logprobs and "logprob" in str(exc).lower():
                    kwargs.pop("top_logprobs", None)
                    kwargs["include"] = ["reasoning.encrypted_content"]
                    include_logprobs = False
                    response = self.client.responses.create(**kwargs)
                else:
                    raise

            last_response = response
            usage = getattr(response, "usage", None)
            if usage is not None:
                in_tok = int(getattr(usage, "input_tokens", 0) or 0)
                out_tok = int(getattr(usage, "output_tokens", 0) or 0)
                in_details = getattr(usage, "input_tokens_details", None)
                cached_tok = int(getattr(in_details, "cached_tokens", 0) or 0) if in_details else 0
                cache_write_tok = int(getattr(in_details, "cache_write_tokens", 0) or 0) if in_details else 0
                total_in += in_tok
                total_cached += cached_tok
                total_out += out_tok
                peak_in = max(peak_in, in_tok)
                if in_tok > ASTRA_LONG_CONTEXT_CLIFF_TOKENS:
                    cliff_breached = True
                total_cost += self.ledger.record(
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cached_tok,
                    cache_write_tokens=cache_write_tok,
                )

            # Check for pending client video tool calls
            pending_outputs: list[dict[str, Any]] = []
            if video_session is not None:
                for item in getattr(response, "output", []) or []:
                    itype = getattr(item, "type", None)
                    if itype == "video_metadata_call":
                        pending_outputs.append(video_session.handle_metadata_call(item.call_id))
                    elif itype == "video_read_call":
                        # Hard guard before feeding more media if already approaching 272K token cliff
                        if peak_in >= SAFE_INPUT_TOKEN_CEILING:
                            pending_outputs.append(
                                {
                                    "type": "video_read_call_output",
                                    "execution": "client",
                                    "call_id": item.call_id,
                                    "status": "completed",
                                    "output": (
                                        "Token budget guard reached (<272K short-context cliff). "
                                        "Synthesize your final structured analysis now from evidence already gathered."
                                    ),
                                }
                            )
                        else:
                            frames_opts: Optional[dict[str, Any]] = None
                            if getattr(item, "frames", None) is not None:
                                f = item.frames
                                frames_opts = {"fps": f.fps}
                                if getattr(f, "crop", None) is not None:
                                    frames_opts["crop"] = {
                                        "x": f.crop.x,
                                        "y": f.crop.y,
                                        "width": f.crop.width,
                                        "height": f.crop.height,
                                    }
                                if getattr(f, "size", None) is not None:
                                    frames_opts["size"] = {
                                        "width": f.size.width,
                                        "height": f.size.height,
                                    }
                            pending_outputs.append(
                                video_session.handle_read_call(
                                    call_id=item.call_id,
                                    start_seconds=getattr(item, "start_seconds", None),
                                    end_seconds=getattr(item, "end_seconds", None),
                                    modalities=getattr(item, "modalities", None),
                                    frames_opts=frames_opts,
                                )
                            )

            if not pending_outputs:
                break

            # Stateless replay: append response.output + our client tool outputs
            input_items.extend(_response_output_to_replay_items(response))
            input_items.extend(pending_outputs)

            # On final allowed turn, nudge to conclude without more video reads
            if turn == max_turns - 1:
                input_items.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": "Final turn: stop issuing video_read calls and output your final structured JSON analysis now.",
                            }
                        ],
                    }
                )

        latency = time.perf_counter() - t0
        refused, refusal_reason = _detect_refusal(last_response)
        output_text = getattr(last_response, "output_text", "") or ""
        parsed_json: Optional[dict[str, Any]] = None
        if output_text.strip():
            try:
                parsed_json = json.loads(output_text)
            except Exception:
                parsed_json = None

        token_logprobs = extract_output_logprobs(last_response)
        logit_prob = extract_binary_verdict_prob_from_logprobs(token_logprobs)

        return AstraRunResult(
            output_text=output_text,
            parsed_json=parsed_json,
            refused=refused,
            refusal_reason=refusal_reason,
            token_logprobs=token_logprobs,
            logit_deceptive_prob=logit_prob,
            input_tokens=total_in,
            cached_input_tokens=total_cached,
            output_tokens=total_out,
            peak_request_input_tokens=peak_in,
            total_decoded_audio_bytes=(
                video_session.cumulative_decoded_audio_bytes if video_session is not None else 0
            ),
            cost_usd=round(total_cost, 6),
            latency_seconds=round(latency, 3),
            api_turns=turns,
            cliff_breached=cliff_breached,
            audio_cap_breached=(video_session.audio_cap_hit if video_session is not None else False),
            video_read_trace=video_session.traces if video_session is not None else [],
            raw_status=str(getattr(last_response, "status", "unknown")),
        )
