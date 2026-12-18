"""Parse pasted records as inert text. Links are never fetched or executed."""

import re
from unicodedata import category
from urllib.parse import urlsplit

from .models import ReceiptItem

_MARKER = re.compile(r"^(?:[-*+•‣–—]|\(\d+\)|\d+[.)])(?:\s+|$)")
_LINK = re.compile(r"""(?<![\w:/])https://[^\s<>"'\\]+""", re.IGNORECASE)


def _link(text: str) -> str | None:
    for match in _LINK.finditer(text):
        url = match.group().rstrip(".,;:!?")
        for left, right in (("(", ")"), ("[", "]"), ("{", "}")):
            excess = min(url.count(right) - url.count(left), len(url) - len(url.rstrip(right)))
            if excess > 0:
                url = url[:-excess]
        try:
            parsed = urlsplit(url)
            if parsed.hostname and parsed.username is None and parsed.port != 0:
                return url
        except ValueError:
            continue
    return None


def parse_user_receipts(
    receipts_text: str, max_items: int = 25, max_chars_per_item: int = 1200,
) -> list[ReceiptItem]:
    """Each plain line starts a record. Indent continuations or use list markers."""
    if max_items <= 0 or max_chars_per_item <= 0:
        return []
    items = []
    pending: list[str] = []
    listed = False

    def emit() -> None:
        index = len(items) + 1
        text = " ".join(pending)
        excerpt = text[:max_chars_per_item].rstrip()
        items.append(ReceiptItem(
            receipt_id=f"user_r{index:02d}", source_type="user_text",
            title=excerpt[:96], citation=f"User-provided receipt {index}",
            url=_link(text), excerpt=excerpt,
        ))

    for raw in receipts_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = "".join(c for c in raw.replace("\t", " ") if category(c) not in {"Cc", "Cf", "Cs"})
        clean = line.strip()
        marker = _MARKER.match(clean)
        if pending and (not clean or marker or (not listed and not line[0].isspace())):
            emit()
            if len(items) == max_items:
                return items
            pending.clear()
        if not clean or marker:
            listed = bool(marker)
        if marker:
            clean = clean[marker.end():]
        if clean:
            pending.append(clean)
    if pending:
        emit()
    return items
