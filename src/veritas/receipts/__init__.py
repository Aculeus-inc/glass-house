"""Evidence intake and verification. Connectors use a shared, key-safe HTTP boundary."""

import json
from decimal import Decimal
from typing import Any

import httpx

from .models import (
    ClaimReceiptAudit, QaTurn, ReceiptCard, ReceiptItem, ReceiptSourceType,
    ReceiptVerdict, ThenVsNowPair,
)
from .parser import parse_user_receipts
from .sue_engine import (
    build_receipt_card, compute_deception_confidence, enforce_steel_man_invariant, render_receipt_card_png,
    verify_receipt_citations,
)

__all__ = [
    "ClaimReceiptAudit", "QaTurn", "ReceiptCard", "ReceiptItem", "ReceiptSourceType",
    "ReceiptVerdict", "ThenVsNowPair", "parse_user_receipts", "build_receipt_card",
    "compute_deception_confidence", "enforce_steel_man_invariant", "render_receipt_card_png", "verify_receipt_citations",
]

_DEFAULT_MAX_JSON_BYTES = 48 * 1024 * 1024


def _request_json(
    source: str, url: str, *, transport: httpx.BaseTransport | None,
    timeout: float = 15.0, method: str = "GET", max_bytes: int = _DEFAULT_MAX_JSON_BYTES, **kwargs: Any,
) -> dict:
    """Fail closed on transport or payload errors. Never include query keys or bodies."""
    try:
        with httpx.Client(transport=transport, timeout=timeout) as client:
            with client.stream(method, url, **kwargs) as response:
                response.raise_for_status()
                buf = bytearray()
                for chunk in response.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise RuntimeError(f"{source} response exceeded size limit")
                data = json.loads(buf.decode(response.encoding or "utf-8", errors="strict"), parse_float=Decimal)
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"{source} returned HTTP {exc.response.status_code}") from None
    except httpx.HTTPError:
        raise RuntimeError(f"{source} network request failed") from None
    except (ValueError, UnicodeDecodeError):
        raise RuntimeError(f"{source} returned invalid JSON") from None
    if not isinstance(data, dict):
        raise RuntimeError(f"{source} returned an unexpected response")
    return data
