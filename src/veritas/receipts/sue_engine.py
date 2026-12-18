"""Strategic Use of Evidence checks and shareable record comparisons."""

import hashlib
import json
import re
from io import BytesIO
from unicodedata import category

from PIL import Image, ImageDraw, ImageFont

from .models import ClaimReceiptAudit, ReceiptCard, ReceiptItem

_RECORD_VERDICTS = {"matches", "contradicts", "qualified_or_omitted"}
_ALTERNATIVES = {
    "contradicts": "The speaker may be referring to a different period or using a narrower definition.",
    "qualified_or_omitted": "The speaker may have assumed the audience already knew the qualification.",
    "dodged": "The speaker may have understood the question differently or needed more time to check.",
}
_ACCUSATION = re.compile(r"\b(?:liars?|lying|lies?|lied|dishonest(?:y)?|deceitful|fraudster)\b", re.I)


def verify_receipt_citations(
    audits: list[ClaimReceiptAudit], known_receipts: list[ReceiptItem],
) -> tuple[list[ClaimReceiptAudit], float]:
    """Measure verified references among claims requiring a record, or zero if none.

    Verification binds an ID to supplied evidence. It does not authenticate the
    contents of a source or independently establish the truth of a claim.
    """
    sources: dict[str, ReceiptItem | None] = {}
    for receipt in known_receipts:
        key = receipt.receipt_id
        if key in sources and sources[key] != receipt:
            sources[key] = None
        else:
            sources[key] = receipt

    result = []
    required = verified = 0
    for audit in audits:
        receipt = sources.get(audit.receipt_id or "")
        changes = {
            "receipt_id": receipt.receipt_id if receipt else None,
            "receipt_citation": receipt.citation if receipt else None,
            "receipt_url": receipt.url if receipt else None,
            "citation_verified": receipt is not None,
        }
        if audit.verdict in _RECORD_VERDICTS:
            required += 1
            if receipt:
                verified += 1
            else:
                if not audit.receipt_id:
                    reason = "Missing receipt ID."
                elif audit.receipt_id in sources:
                    reason = "Ambiguous receipt ID refers to different records."
                else:
                    reason = "Unknown receipt ID in the supplied records."
                changes.update(verdict="unverifiable", explanation=f"Citation unverified. {reason}")
        result.append(audit.model_copy(update=changes))
    return result, verified / required if required else 0.0


def _neutral(text: str, fallback: str) -> str:
    clean = "".join(c for c in " ".join(text.split()) if category(c) not in {"Cc", "Cf", "Cs"}).strip()
    return fallback if not clean or _ACCUSATION.search(clean) else clean


def enforce_steel_man_invariant(audits: list[ClaimReceiptAudit]) -> list[ClaimReceiptAudit]:
    """Remove accusations from generated analysis while preserving the speaker's words."""
    result = []
    for audit in audits:
        benign = _neutral(audit.benign_reading, "")
        if audit.verdict in _ALTERNATIVES and len(benign) < 12:
            benign = _ALTERNATIVES[audit.verdict]
        explanation = _neutral(audit.explanation, "The available evidence cannot establish intent.")
        result.append(audit.model_copy(update={"explanation": explanation, "benign_reading": benign}))
    return result


def _first_text(*values) -> str:
    return next((v.strip() for v in values if isinstance(v, str) and v.strip()), "")


def _first(items):
    return items[0] if isinstance(items, list) and items else None


def build_receipt_card(
    clip_dict: dict, prediction_dict: dict, consumer_read: dict, *,
    brand_name: str = "GLASS HOUSE", is_historical_showcase: bool = False,
    timestamps_available: bool = True,
) -> ReceiptCard:
    """Feature the first claim in editorial order. Supply verified claim_receipt_audits
    or include known_receipts for a fresh check. Never infer a conflict from behavior.
    """
    clip, pred, read = clip_dict, prediction_dict, consumer_read
    raw = _first(pred.get("claim_receipt_audits") or pred.get("receipt_audits")
                 or read.get("claim_receipt_audits") or read.get("receipt_audits"))
    audit = ClaimReceiptAudit.model_validate(raw) if raw is not None else None
    if audit:
        for source in (pred, read, clip):
            if "known_receipts" in source or "receipts" in source:
                records = source.get("known_receipts", source.get("receipts")) or []
                known = [ReceiptItem.model_validate(item) for item in records]
                audit = verify_receipt_citations([audit], known)[0][0]
                break
        audit = enforce_steel_man_invariant([audit])[0]

    cited = bool(audit and audit.citation_verified and audit.receipt_id and audit.receipt_id.strip()
                 and audit.receipt_citation and audit.receipt_citation.strip())
    stamp = "NEEDS RECEIPT"
    if audit and audit.verdict == "dodged":
        stamp = "DODGED QUESTION"
    elif cited and audit.verdict == "matches":
        stamp = "MATCHES RECORD"
    elif cited and audit.verdict == "contradicts":
        stamp = "CONFLICTS WITH RECORD"

    clusters = read.get("five_second_clusters") or pred.get("tba_clusters") or []
    cluster = _first(clusters) or {}
    if audit:
        # A replay elsewhere in the interview cannot supply context for this quote.
        cluster = {}
        for candidate in clusters:
            start = candidate.get("stimulus_t0", candidate.get("stimulus_t0_s"))
            if start is None:
                if len(clusters) == 1:
                    cluster = candidate
                continue
            if isinstance(start, (int, float)) and 0 <= start <= audit.video_end_s:
                end = candidate.get("window_end", start + 5)
                if isinstance(end, (int, float)) and end >= max(start, audit.video_start_s):
                    cluster = candidate
                    break
    question = _first(read.get("follow_up_questions") or pred.get("follow_up_questions"))
    if isinstance(question, dict):
        question = question.get("question")
    if not timestamps_available:
        label = "Time unavailable"
    elif audit:
        seconds = int(audit.video_start_s)
        label = f"{seconds // 60}:{seconds % 60:02}"
    else:
        label = _first_text(read.get("quote_timestamp_label"), cluster.get("timestamp_label"), "Time unavailable")
    fields = dict(
        clip_id=_first_text(clip.get("clip_id"), pred.get("clip_id"), "unknown"),
        speaker=_first_text(clip.get("speaker"), clip.get("speaker_name"), clip.get("speaker_id"),
                            pred.get("speaker_id"), "Unidentified speaker"),
        event_title=_first_text(clip.get("event_title"), clip.get("title"), "Recorded statement"),
        event_date=_first_text(clip.get("event_date"), clip.get("source_date")) or None,
        verdict_stamp=stamp,
        quote_on_tape=_first_text(audit and audit.claim_text, read.get("quote_on_tape"),
                                  clip.get("transcript"), "No quotation available."),
        quote_timestamp_label=label,
        primary_citation=audit.receipt_citation if cited else "No verified citation available.",
        primary_url=audit.receipt_url if cited else None,
        cluster_summary=_neutral(_first_text(
            read.get("cluster_summary"), cluster.get("summary"), audit and audit.explanation,
            _first(read.get("what_stood_out")) if not audit else None,
        ), "No additional context was recorded."),
        benign_counter_read=_neutral(_first_text(
            audit and audit.benign_reading, read.get("benign_counter_read"), cluster.get("benign_alternative"),
            _first(read.get("could_be_nerves")), pred.get("strongest_benign_explanation"),
        ), "The surrounding conversation may clarify what the speaker meant."),
        sharpest_follow_up=_neutral(_first_text(read.get("sharpest_follow_up"), question),
                                    "Which dated record can we check against this statement?"),
    )
    evidence = {**fields, "audit": audit.model_dump() if audit else None}
    canonical = json.dumps(evidence, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ReceiptCard(**fields, brand_name=brand_name, is_historical_showcase=is_historical_showcase,
                       repro_hash=digest)


_COLORS = {
    "CONFLICTS WITH RECORD": "#DC2626", "DODGED QUESTION": "#D97706",
    "MATCHES RECORD": "#10B981", "NEEDS RECEIPT": "#64748B",
}
_IVORY, _SILVER = "#F6F3EB", "#B6C3D1"


def _font(size: int, bold: bool):
    for face in (("segoeuib.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf") if bold
                 else ("segoeui.ttf", "DejaVuSans.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except (OSError, ImportError):
        return ImageFont.load_default_imagefont()


def render_receipt_card_png(card: ReceiptCard) -> bytes:
    """Render a fixed-size card with measured line breaks and bounded text regions."""
    image = Image.new("RGB", (1200, 675), "#0B0E13")
    draw = ImageDraw.Draw(image)
    for x in range(24, 1200, 48):
        draw.line((x, 0, x, 675), fill="#151B23")
    for y in range(24, 675, 48):
        draw.line((0, y, 1200, y), fill="#151B23")
    fonts = {}

    def write(x, y, value, width, size, lines=1, *, bold=False, color=_IVORY):
        if (size, bold) not in fonts:
            fonts[size, bold] = _font(size, bold)
        face = fonts[size, bold]
        text = " ".join(value.split())
        if not isinstance(face, ImageFont.FreeTypeFont):
            text = text.encode("latin-1", "replace").decode("latin-1")
        for row in range(lines):
            if not text:
                break
            # Bound work even when the first token is an unbroken URL.
            low, high = 0, min(len(text), width)
            while low < high:
                mid = (low + high + 1) // 2
                if draw.textlength(text[:mid], font=face) <= width:
                    low = mid
                else:
                    high = mid - 1
            take = low
            if take < len(text) and not text[take].isspace():
                boundary = text.rfind(" ", 0, take)
                if boundary > 0:
                    take = boundary
            line, text = text[:take].rstrip(), text[take:].lstrip()
            if row == lines - 1 and text:
                while line and draw.textlength(line + "...", font=face) > width:
                    line = line[:-1]
                line += "..."
            draw.text((x, y + row * (size + 8)), line, font=face, fill=color)

    def panel(left, top, right, bottom):
        draw.rounded_rectangle((left, top, right, bottom), radius=16, fill="#161E29", outline="#354150")
        draw.line((left + 16, top, right - 16, top), fill="#536171")

    accent = _COLORS[card.verdict_stamp]
    write(48, 29, card.brand_name, 450, 24, bold=True)
    if card.is_historical_showcase:
        draw.rounded_rectangle((510, 30, 761, 63), radius=16, outline="#758398", fill="#202B39")
        write(527, 36, "HISTORICAL PUBLIC RECORD", 225, 13, bold=True, color=_SILVER)
    draw.rounded_rectangle((787, 21, 1152, 74), radius=8, fill=accent)
    write(809, 32, card.verdict_stamp, 323, 21, bold=True)
    write(48, 89, card.speaker, 1100, 34, bold=True)
    event = "   /   ".join(filter(None, [card.event_title, card.event_date]))
    write(49, 138, event, 1100, 19, color=_SILVER)

    panel(48, 186, 704, 424)
    panel(724, 186, 1152, 424)
    draw.line((49, 211, 49, 399), fill=accent, width=4)
    write(74, 206, f"ON TAPE    /    {card.quote_timestamp_label}", 604, 15, bold=True, color=_SILVER)
    write(74, 242, card.quote_on_tape, 604, 29, 4, bold=True)
    write(748, 206, "PRIMARY RECORD", 380, 15, bold=True, color=_SILVER)
    write(748, 240, card.primary_citation, 380, 20, 3, bold=True)
    write(748, 331, card.cluster_summary, 380, 16, 3, color=_SILVER)

    panel(48, 445, 1152, 603)
    draw.line((598, 466, 598, 582), fill="#394859")
    write(74, 464, "ANOTHER READING", 494, 15, bold=True, color=_SILVER)
    write(74, 496, card.benign_counter_read, 494, 19, 3)
    write(622, 464, "FOLLOW-UP QUESTION", 502, 15, bold=True, color=_SILVER)
    write(622, 496, card.sharpest_follow_up, 502, 20, 3, bold=True)
    write(48, 629, f"SHA-256    /    {card.repro_hash}", 966, 15, color=_SILVER)
    write(1030, 629, f"CARD   {card.card_version}", 122, 15, bold=True, color=_SILVER)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
