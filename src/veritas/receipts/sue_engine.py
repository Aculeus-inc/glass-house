"""Strategic Use of Evidence checks and shareable record comparisons."""

import hashlib
import json
import math
import re
from io import BytesIO
from unicodedata import category

from PIL import Image, ImageDraw, ImageFont

from .models import ClaimReceiptAudit, ReceiptCard, ReceiptItem

if __package__ == "veritas_receipts":  # Small, self-contained Vercel package.
    from .microexpression_scan import TellScanResult, scan_microexpressions
    from .wording_scan import stimulus_windows_from_prediction
else:
    from ..features.microexpression_scan import TellScanResult, scan_microexpressions
    from ..features.wording_scan import stimulus_windows_from_prediction

_RECORD_VERDICTS = {"matches", "contradicts", "qualified_or_omitted"}
_ALTERNATIVES = {
    "contradicts": "The speaker may be referring to a different period or using a narrower definition.",
    "qualified_or_omitted": "The speaker may have assumed the audience already knew the qualification.",
    "dodged": "The speaker may have understood the question differently or needed more time to check.",
}
_ACCUSATION = re.compile(
    r"\b(?:liars?|lying|lies?|lied|dishonest(?:y)?|deceitful|fraud(?:ster|ulent)?|"
    r"perjur(?:y|ed|ing)?|scam(?:mer)?|grifter|con\s+artist|"
    r"(?:intentionally|deliberately|knowingly)\s+(?:misled|deceived|lied|falsified))\b",
    re.I,
)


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
            "receipt_source_type": receipt.source_type if receipt else None,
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


def _strip_controls(text: str) -> str:
    return "".join(c for c in " ".join(text.split()) if category(c) not in {"Cc", "Cf", "Cs"}).strip()


def _neutral(text: str, fallback: str) -> str:
    clean = _strip_controls(text)
    return fallback if not clean or _ACCUSATION.search(clean) else clean


def enforce_steel_man_invariant(audits: list[ClaimReceiptAudit]) -> list[ClaimReceiptAudit]:
    """Remove accusations from generated analysis while preserving the speaker's words."""
    result = []
    for audit in audits:
        benign = _neutral(audit.benign_reading, "")
        if audit.verdict in _ALTERNATIVES and (len(benign) < 12 or len(re.findall(r"[A-Za-z]{2,}", benign)) < 3):
            benign = _ALTERNATIVES[audit.verdict]
        explanation = _neutral(audit.explanation, "The available evidence cannot establish intent.")
        result.append(audit.model_copy(update={"explanation": explanation, "benign_reading": benign}))
    return result


def _first_text(*values) -> str:
    return next((v.strip() for v in values if isinstance(v, str) and v.strip()), "")


def _first(items):
    return items[0] if isinstance(items, list) and items else None


def _checklist(tells, audits, directness, windows, timestamps_available):
    """One slot per measurement. Never let repeated or mislabelled rows add votes."""
    prediction = {
        "receipt_audits": [a.model_dump() for a in audits], "directness_audit": directness,
        "timestamps_available": timestamps_available,
    }
    items = {t.tell_id: t.to_dict() for t in scan_microexpressions(
        prediction=prediction, stimulus_windows=windows,
    )}
    for result in tells or ():
        row = result.to_dict() if isinstance(result, TellScanResult) else result
        if not isinstance(row, dict) or row.get("tell_id") not in items:
            continue
        item = items[row["tell_id"]]
        if row.get("family") != item["family"] or row.get("status") not in ("detected", "normal", "unavailable"):
            continue
        item.update({key: row[key] for key in item if key in row})
        start, end = item["start_s"], item["end_s"]
        timed = (timestamps_available and type(start) in (float, int) and math.isfinite(start) and start >= 0
                 and type(end) in (float, int) and math.isfinite(end) and end >= start)
        detected = item["status"] == "detected"
        if not detected or not timed:
            item.update(start_s=None, end_s=None, crop_path=None)
        item["in_five_sec_window"] = (
            detected and timed and item["in_five_sec_window"] is True
            and (windows is None or any(t <= start <= min(stop, t + 5) for t, stop in windows))
        )
        strength = item["intensity"]
        item["intensity"] = (
            min(1.0, max(0.0, strength)) if detected and type(strength) in (int, float)
            and math.isfinite(strength) else 0.0
        )
    return list(items.values())


def _tell_channel(family, label, items, style):
    group = [t for t in items if t["family"] == family]
    hits = [t for t in group if t["status"] == "detected"]
    timed = [t for t in hits if t["in_five_sec_window"]]
    # An untimed wording observation can be checked against the words. Movement
    # and pitch without an anchor have no weight. Correlated changes saturate.
    strengths = [t["intensity"] * (1 if t["in_five_sec_window"] else 0.5)
                 for t in (hits if family == "wording" else timed)]
    strength = max(strengths, default=0)
    strength += 0.2 * (sum(strengths) - strength)
    if family == "wording":
        if style == "Convincing":
            strength = max(strength, 0.45)
        elif style == "Conveying":
            strength *= 0.8
    available = any(t["status"] != "unavailable" for t in group)
    status = "detected" if hits else "normal" if available else "unavailable"
    if hits:
        summary = f"{len(hits)} changes observed, {len(timed)} within five seconds."
        if len(hits) == 1:
            summary = hits[0]["plain_label"] + (" within five seconds." if timed else " without a five-second link.")
    elif available:
        summary = "No change stood out in the available checks."
    else:
        summary = f"No {label.lower()} check was available."
    return dict(id=family, label=label, score_pct=round(100 * min(1, strength)), status=status, summary=summary)


def compute_deception_confidence(
    receipt_audits: list[ClaimReceiptAudit | dict] | None = None,
    tells_scan: list[TellScanResult | dict] | None = None, directness_audit: dict | None = None, *,
    known_receipts: list[ReceiptItem | dict] | None = None,
    stimulus_windows: list[tuple[float, float]] | None = None, timestamps_available: bool = True,
) -> dict:
    """Rule-based evidence scale, not an estimate of a person's intent.

    Pass checked audits or supply the records for a fresh binding. Confirming a
    reference to pasted text alone cannot lift the primary-record ceiling.
    """
    audits = [ClaimReceiptAudit.model_validate(a) for a in receipt_audits or ()]
    pasted = set()
    if known_receipts is not None:
        known = [ReceiptItem.model_validate(r) for r in known_receipts]
        audits, _ = verify_receipt_citations(audits, known)
        pasted = {r.receipt_id for r in known if r.source_type == "user_text"}
    by_verdict = {}
    for a in audits:
        if (a.citation_verified and _first_text(a.receipt_id) and _first_text(a.receipt_citation)
                and a.receipt_id not in pasted and a.receipt_source_type != "user_text"):
            by_verdict.setdefault(a.verdict, set()).add(a.receipt_id)
    conflicts = by_verdict.get("contradicts", set())
    qualified = by_verdict.get("qualified_or_omitted", set())
    dodges = by_verdict.get("dodged", set())
    adverse = bool(conflicts or qualified or dodges)
    matched = bool(by_verdict.get("matches") and not adverse)
    if conflicts:
        count = len(conflicts)
        reason = f"The answer conflicts with {count} cited record{'s' if count != 1 else ''}"
        record, status, title = 100, "conflict", "Conflicts with the record"
    elif dodges:
        record, status, title = 90, "dodged", "Dodged the question"
        reason = "The cited comparison shows that the question went unanswered"
    elif qualified:
        record, status, title = 85, "qualified", "Left out a qualification"
        reason = "The answer leaves out a qualification in the cited record"
    elif matched:
        record, status, title = 0, "matches", "Matches the record"
        reason = "The cited record supports the answer"
    else:
        record, status, title = 0, "unavailable", "Needs a public record"
        reason = "No primary record confirms a conflict or an unanswered question"

    items = _checklist(tells_scan, audits, directness_audit, stimulus_windows, timestamps_available)
    style = ""
    if directness_audit and directness_audit.get("verified") is not False:
        style = str(directness_audit.get("style")).strip().capitalize()
    channels = [dict(id="record", label="Public record", score_pct=record,
                     status=status, summary=reason + ".")]
    for family, label in (("wording", "Wording"), ("face", "Face"), ("voice", "Voice")):
        channels.append(_tell_channel(family, label, items, style))
    detected = sum(t["status"] == "detected" for t in items)
    timed = sum(t["in_five_sec_window"] for t in items)
    normal = sum(t["status"] == "normal" for t in items)

    # Linear interpolation between policy anchors. All non-record evidence
    # together carries 45 points. A further 25 points reaches Very High.
    support = sum(c["score_pct"] * weight for c, weight in zip(channels, (0.55, 0.20, 0.15, 0.10), strict=True))
    if support <= 45:
        score = round(support * 62 / 45)
    elif support <= 70:
        score = round(62 + (support - 45) * 23 / 25)
    else:
        score = round(85 + (support - 70) * 14 / 30)
    if matched:
        score = min(28, 5 + round(score * 0.27))
        why = reason + ", so signs of stress carry little weight."
    elif not adverse:
        score = min(62, score)
        why = reason + ", so the score cannot exceed 62%."
    elif timed:
        noun = "change was" if timed == 1 else "changes were"
        why = f"{reason}, and {timed} {noun} observed within five seconds."
    else:
        why = reason + "."
    score = min(99, max(0, score))
    band = next(label for floor, label in (
        (85, "Very High"), (70, "High"), (45, "Moderate"), (20, "Low"), (0, "Very Low"),
    ) if score >= floor)
    return {
        "score_pct": score, "band": band, "plain_headline": f"{score}% confidence · {title}",
        "plain_why": why, "capped_by_missing_record": bool(detected or style == "Convincing") and not adverse and not matched,
        "score_note": "This rule-based score weighs evidence of a misleading answer. It cannot establish intent.",
        "channels": channels, "tells_summary": {
            "total_scanned": len(items), "detected_count": detected, "in_window_count": timed,
            "normal_count": normal, "unavailable_count": len(items) - detected - normal, "items": items,
        },
    }


def build_receipt_card(
    clip_dict: dict, prediction_dict: dict, consumer_read: dict, *,
    brand_name: str = "GLASS HOUSE", is_historical_showcase: bool = False,
    timestamps_available: bool = True,
) -> ReceiptCard:
    """Feature the first claim supporting the score, retaining editorial order
    for ties. Never infer a conflict from behavior.
    """
    clip, pred, read = clip_dict, prediction_dict, consumer_read
    raw = (pred.get("claim_receipt_audits") or pred.get("receipt_audits")
           or read.get("claim_receipt_audits") or read.get("receipt_audits") or [])
    audits = [ClaimReceiptAudit.model_validate(row) for row in raw]
    known = None
    for source in (pred, read, clip):
        if "known_receipts" in source or "receipts" in source:
            records = source.get("known_receipts", source.get("receipts")) or []
            known = [ReceiptItem.model_validate(item) for item in records]
            audits, _ = verify_receipt_citations(audits, known)
            break
    audits = enforce_steel_man_invariant(audits)
    checked = dict(pred, receipt_audits=audits, timestamps_available=timestamps_available)
    windows = stimulus_windows_from_prediction(checked)
    tells = read.get("tells_scan")
    if tells is None:
        tells = scan_microexpressions(prediction=checked, stimulus_windows=windows)
    confidence = compute_deception_confidence(
        audits, tells, pred.get("directness_audit"), known_receipts=known,
        stimulus_windows=windows, timestamps_available=timestamps_available,
    )

    # A later verified conflict must not put a high score on an unrelated
    # matching quote. Keep the supplied order in the full list of comparisons.
    verdict = {"conflict": "contradicts", "qualified": "qualified_or_omitted",
               "dodged": "dodged", "matches": "matches"}.get(confidence["channels"][0]["status"])
    pasted = {r.receipt_id for r in known or () if r.source_type == "user_text"}
    audit = next((a for a in audits if a.verdict == verdict and a.citation_verified
                  and a.receipt_id not in pasted), _first(audits))
    cited = bool(audit and audit.citation_verified and audit.receipt_id and audit.receipt_id.strip()
                 and audit.receipt_citation and audit.receipt_citation.strip())
    stamp = "NEEDS RECEIPT"
    if audit and audit.verdict == "dodged":
        stamp = "DODGED QUESTION"
    elif cited and audit.verdict == "matches":
        stamp = "MATCHES RECORD"
    elif cited and audit.verdict in ("contradicts", "qualified_or_omitted"):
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
        speaker=_strip_controls(_first_text(
            clip.get("speaker"), clip.get("speaker_name"), clip.get("speaker_id"),
            pred.get("speaker_id"), "Unidentified speaker",
        )) or "Unidentified speaker",
        event_title=_strip_controls(_first_text(
            clip.get("event_title"), clip.get("title"), "Recorded statement",
        )) or "Recorded statement",
        event_date=_strip_controls(_first_text(clip.get("event_date"), clip.get("source_date"))) or None,
        verdict_stamp=stamp,
        deception_confidence=confidence,
        quote_on_tape=_strip_controls(_first_text(
            audit and audit.claim_text, read.get("quote_on_tape"),
            clip.get("transcript"), "No quotation available.",
        )) or "No quotation available.",
        quote_timestamp_label=label,
        primary_citation=_strip_controls(audit.receipt_citation) if cited else "No verified citation available.",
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
        text = _strip_controls(value)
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
    write(48, 29, card.brand_name, 216 if card.is_historical_showcase else 450, 24, bold=True)
    if isinstance(card.deception_confidence, dict) and "score_pct" in card.deception_confidence:
        score = card.deception_confidence["score_pct"]
        draw.rounded_rectangle((550, 21, 770, 74), radius=8, fill="#161E29", outline=accent, width=2)
        write(566, 28, f"{score}% CONFIDENCE", 188, 17, bold=True)
        write(566, 50, "MISLEADING-ANSWER SCORE", 188, 12, bold=True, color=_SILVER)
    if card.is_historical_showcase:
        draw.rounded_rectangle((278, 30, 533, 63), radius=16, outline="#758398", fill="#202B39")
        write(295, 36, "HISTORICAL PUBLIC RECORD", 225, 13, bold=True, color=_SILVER)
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
    record_channels = (card.deception_confidence or {}).get("channels") or []
    record_label = (
        "ATTACHED EXCERPT"
        if record_channels and record_channels[0].get("status") == "unavailable"
        and card.primary_citation != "No verified citation available."
        else "PRIMARY RECORD"
    )
    write(748, 206, record_label, 380, 15, bold=True, color=_SILVER)
    write(748, 240, card.primary_citation, 380, 20, 3, bold=True)
    write(748, 331, card.cluster_summary, 380, 16, 3, color=_SILVER)

    panel(48, 445, 1152, 603)
    draw.line((598, 466, 598, 582), fill="#394859")
    write(74, 464, "ANOTHER READING", 494, 15, bold=True, color=_SILVER)
    write(74, 496, card.benign_counter_read, 494, 19, 3)
    write(622, 464, "FOLLOW-UP QUESTION", 502, 15, bold=True, color=_SILVER)
    write(622, 496, card.sharpest_follow_up, 502, 20, 3, bold=True)
    write(48, 620, f"SHA-256  /  {card.repro_hash[:24]}…{card.repro_hash[-8:]}   ·   VERIFY PRIMARY SOURCE — CANNOT ESTABLISH INTENT", 974, 14, color=_SILVER)
    write(1030, 620, f"CARD   {card.card_version}", 122, 14, bold=True, color=_SILVER)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()
