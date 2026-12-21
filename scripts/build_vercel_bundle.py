"""Assemble Glass House for deployment from deploy/vercel, without the research runtime.

Use --source-root PATH for showcase media stored in a separate checkout.
Use --require-media for a release build. CI can still exercise the card and API
contracts from tracked reports alone, with a warning about missing footage.
"""

from __future__ import annotations

import argparse
from html import escape as html_escape
import json
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import parse_qs, quote, urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "deploy/vercel"
STATIC = ROOT / "src/veritas/workbench/static"
ORIGIN = "https://glass-house.app"
SHOWCASE = "historical_showcase"
LEAD = "hist_clapper_2013_nsa"
GENERATED = ("public", "api/_data", "api/veritas_receipts")
TEMPLATES = ("vercel.json", "requirements.txt", "api/index.py")

# A checkout may use a virtualenv installed from another worktree.
sys.path.insert(0, str(ROOT / "src"))
from veritas.receipts import ReceiptCard, render_receipt_card_png
from veritas.workbench.consumer import CASE_SLUGS, sample_id, scan_clip_behavior, translate_prediction_to_consumer_read


def _json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _long_path(path: Path) -> Path:
    # Nested frame names can exceed MAX_PATH in deep Windows worktrees.
    if sys.platform == "win32" and not path.drive.startswith("\\\\"):
        return Path("\\\\?\\" + str(path))
    return path


def _copy_media(source: Path, media: Path, clips: list[dict], predictions: dict, strict: bool) -> None:
    """Only publish the four showcase videos and their public frame artifacts."""
    videos = media / SHOWCASE
    frames = media / "artifacts" / SHOWCASE
    videos.mkdir(parents=True)
    frames.mkdir(parents=True)
    missing = []
    for clip in clips:
        filename = Path(clip["video_path"]).name
        if filename != clip["clip_id"] + ".mp4":
            raise ValueError(f"Unexpected showcase file {filename}")
        path = source / "data/videos" / SHOWCASE / filename
        if path.is_file() and path.stat().st_size:
            path.resolve().relative_to(source / "data/videos" / SHOWCASE)
            shutil.copyfile(path, videos / filename)
        else:
            missing.append(filename)

    folder = source / "artifacts" / SHOWCASE
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"} and path.is_file() and path.stat().st_size:
            path.resolve().relative_to(folder)
            out = frames / path.relative_to(folder)
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
    for clip in clips:
        for cue in predictions[clip["clip_id"]]["cues"]:
            for path in cue["frame_artifact_paths"]:
                if not (media / path).is_file():
                    missing.append(path)
    if missing:
        message = (f"Missing {len(missing)} showcase media files, including {missing[0]}. "
                   "Rebuild with --source-root pointing to a checkout with media before deployment.")
        if strict:
            raise FileNotFoundError(message)
        print("Warning:", message, file=sys.stderr)


def _static_crop(url: str) -> str:
    path = parse_qs(urlsplit(url).query)["path"][0]
    if path.startswith("~"):  # The local workbench masks internal filenames.
        path = bytes.fromhex(path[1:]).decode()
    return "/media/artifacts/" + quote(path)


def _static_read(clip: dict, prediction: dict, media: Path) -> dict:
    # Scan only the actual file staged for publication, even when cwd or the
    # checkout providing the media differs from the source checkout.
    staged = dict(clip, video_path=media / SHOWCASE / Path(clip["video_path"]).name)
    artifacts = media / "artifacts"
    behavior = scan_clip_behavior(staged, prediction, None, artifacts,
                                  crop_dir=artifacts / SHOWCASE / clip["clip_id"] / "tells")
    # Resolve the final public crop URLs before hashing the card evidence.
    for row in behavior:
        if url := row["crop_path"]:
            row["crop_path"] = _static_crop(url)
    read = translate_prediction_to_consumer_read(
        staged, prediction, {"behavioral_tells": behavior}, artifacts_dir=artifacts,
    )
    for cue in read["moments"] + read["five_second_clusters"]:
        if url := cue.get("crop_url"):
            cue["crop_url"] = _static_crop(url)
    return read


def _showcase(public: Path, data: Path, source: Path, strict: bool) -> list[dict]:
    clips = json.loads((ROOT / "data/manifests/historical_showcase.json").read_text(encoding="utf-8"))
    report = ROOT / "reports/predictions/c7_glasshouse_historical_showcase.json"
    predictions = {p["clip_id"]: p for p in json.loads(report.read_text(encoding="utf-8"))}
    if len(clips) < 4 or {c["clip_id"] for c in clips} != predictions.keys() or clips[0]["clip_id"] != LEAD:
        raise ValueError("Expected at least four published cases, starting with the Clapper hearing.")
    media = public / "media"
    _copy_media(source, media, clips, predictions, strict)
    cards = media / "cards"
    cards.mkdir()
    samples, details = [], {}
    for clip in clips:
        cid = clip["clip_id"]
        public_id = sample_id(cid)
        pred = predictions[cid]
        read = _static_read(clip, pred, media)
        video = f"/media/{SHOWCASE}/{quote(cid)}.mp4"
        card = read["receipt_card"]
        png = render_receipt_card_png(ReceiptCard.model_validate(card))
        (cards / f"{public_id}.png").write_bytes(png)
        if cid == LEAD:
            (public / "og-card.png").write_bytes(png)
        samples.append({
            "clip_id": public_id, "slug": CASE_SLUGS.get(cid),
            "title": read["event_title"] or read["speaker"],
            "subtitle": clip.get("notes") or read["speaker"], "duration_seconds": clip["duration_seconds"],
            "video_url": video, "consumer_read": read,
            "receipt_card_url": f"/api/clips/{public_id}/receipt-card",
            "receipt_card_png_url": f"/media/cards/{public_id}.png",
            **{key: read[key] for key in ("is_historical_showcase", "arena", "speaker", "speaker_role",
                                         "event_title", "event_date")},
        })
        for cue in pred["cues"]:
            cue["frame_artifact_paths"] = [
                "/media/" + quote(path) for path in cue["frame_artifact_paths"] if (media / path).is_file()
            ]
        comparison = {key: pred.get(key) for key in (
            "contender_id", "calibrated_prob", "raw_score", "ci_low", "ci_high", "decision", "intake_status",
        )}
        details[public_id] = {
            "clip": dict(clip, clip_id=public_id, video_path=video, is_user_upload=False, speaker_label=read["speaker"]),
            "prediction": dict(pred, clip_id=public_id), "consumer_read": read, "receipt_card": card,
            "available_predictions": [pred["contender_id"]],
            "contender_comparison": [dict(comparison, n_cues=len(pred["cues"]))],
            "reference_clips": [], "local_telemetry": None,
        }
    _write(data / "samples.json", _json(samples))
    _write(data / "clips_detail.json", _json(details))
    shutil.copyfile(ROOT / "reports/leaderboard.json", data / "leaderboard.json")
    return samples


def _public_site(public: Path, samples: list[dict]) -> None:
    home = STATIC / "public"
    shutil.copyfile(ROOT / "LICENSE", public / "license.txt")
    for name in ("app.js", "styles.css", "logo.svg", "favicon.svg", "site.webmanifest"):
        shutil.copyfile(home / name, public / name)
    portraits = home / "portraits"
    if portraits.is_dir():
        dest = public / "portraits"
        dest.mkdir()
        for asset in sorted(portraits.iterdir()):
            if asset.is_file() and asset.suffix.lower() in {".webp", ".png", ".jpg", ".jpeg"}:
                shutil.copyfile(asset, dest / asset.name)
    html = (home / "index.html").read_text(encoding="utf-8").replace("/static/public/", "/")
    if html.count("</head>") != 1:
        raise ValueError("Expected one public page head.")
    payload = _json(samples).replace("<", "\\u003c")
    script = f'<script id="initial-samples" type="application/json">{payload}</script>'
    _write(public / "index.html", html.replace("</head>", script + "\n</head>"))

    # Generate clean, edge-cached /case/<slug>/ pages with per-case Open Graph social cards.
    case_urls: list[str] = []
    for sample in samples:
        slug = sample.get("slug")
        if not slug:
            continue
        cr = sample["consumer_read"]
        card = cr.get("receipt_card") or {}
        dc = cr.get("deception_confidence") or {}
        speaker = sample.get("speaker") or "Public record"
        stamp = (card.get("verdict_stamp") or "Public record").title()
        score = dc.get("score_pct")
        score_part = f"{score}% misleading risk" if isinstance(score, int) else ""
        quote_part = card.get("quote_on_tape") or ""
        title_str = f"{speaker} — {stamp} · Glass House"
        desc_parts = [p for p in [f"“{quote_part}”" if quote_part else "", stamp, score_part, dc.get("plain_why")] if p]
        desc_str = " · ".join(desc_parts)[:220]
        canonical = f"{ORIGIN}/case/{slug}"
        og_img = f"{ORIGIN}{sample['receipt_card_png_url']}"
        og_alt = f"Glass House receipt card comparing {speaker}’s recorded statement with the public record."
        page_html = html
        page_html = re.sub(r"<title>.*?</title>", f"<title>{html_escape(title_str)}</title>", page_html, count=1)
        page_html = re.sub(
            r'<link rel="canonical" href="[^"]*">',
            f'<link rel="canonical" href="{html_escape(canonical, quote=True)}">',
            page_html, count=1,
        )
        for attr, val in (
            ('name="description"', desc_str),
            ('property="og:title"', title_str),
            ('property="og:description"', desc_str),
            ('property="og:url"', canonical),
            ('property="og:image"', og_img),
            ('property="og:image:alt"', og_alt),
        ):
            page_html = re.sub(
                rf'<meta {re.escape(attr)} content="[^"]*">',
                f'<meta {attr} content="{html_escape(val, quote=True)}">',
                page_html, count=1,
            )
        slug_script = f'<script id="initial-case" type="application/json">{_json(slug)}</script>'
        case_dir = public / "case" / slug
        case_dir.mkdir(parents=True, exist_ok=True)
        _write(case_dir / "index.html", page_html.replace("</head>", f"{script}\n{slug_script}\n</head>"))
        case_urls.append(f"  <url><loc>{canonical}</loc></url>")

    _write(public / "robots.txt", f"User-agent: *\nAllow: /\nDisallow: /api/\nSitemap: {ORIGIN}/sitemap.xml\n")
    url_lines = "\n".join([
        f"  <url><loc>{ORIGIN}/</loc></url>",
        f"  <url><loc>{ORIGIN}/research</loc></url>",
        *case_urls,
    ])
    _write(public / "sitemap.xml", f"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">
{url_lines}
</urlset>
""")


def _research(public: Path) -> None:
    destination = public / "research"
    destination.mkdir()
    shutil.copyfile(STATIC / "styles.css", destination / "styles.css")
    html = (STATIC / "index.html").read_text(encoding="utf-8").replace("/static/", "/research/")
    script = (STATIC / "app.js").read_text(encoding="utf-8")
    # The local 150 MB intake and background-job UI has no cloud equivalent.
    # Keep the inspector and benchmark, and send uploads to the public studio.
    html = html[:html.index('<section id="analyze"')] + html[html.index('<section id="benchmark"'):]
    html = html.replace('data-view="analyze"', 'id="upload-link"').replace("FiveTell App", "Glass House")
    script = (script[:script.index("// A file replacement")]
              + script[script.index("function table("):script.index("async function loadJobs(")]
              + script[script.index("const auroc ="):])
    for before, after in (
        ("'nav button'", "'nav button[data-view]'"),
        ("if (id === 'analyze') loadJobs();", ""),
        ("const uploadNames = new Map();", "$('upload-link').onclick = () => location.assign('/#upload');"),
        ("uploadNames.get(c.clip_id) || ", ""),
        ("uploadNames.get(c.clip_id), ", ""),
        ("'/api/artifact?path=' + encode(path)", "escapeHTML(path)"),
        ("'/api/video/' + encode(c.clip_id)", "c.video_path"),
    ):
        if before not in script:
            raise ValueError(f"Research template changed near {before!r}")
        script = script.replace(before, after)
    _write(destination / "index.html", html)
    _write(destination / "app.js", script)


def _check_destination(output: Path) -> None:
    for name in ("api", *GENERATED, *TEMPLATES):
        target = output / name
        if target.resolve() != target:
            raise ValueError(f"Refusing to replace a link: {target}")
    if not output.exists():
        return
    if output == TEMPLATE:
        if not any((output / name).exists() for name in GENERATED):
            return
    elif not any(output.iterdir()):
        return
    # Only ever replace the contents of a recognized deployment directory.
    home = output / "public/index.html"
    if not (home.is_file() and 'id="initial-samples"' in home.read_text(encoding="utf-8")
            and (output / "api/_data/samples.json").is_file()
            and (output / "api/veritas_receipts/sue_engine.py").is_file()):
        raise FileExistsError(f"Refusing to replace unrelated files in {output}")


def _install(stage: Path, output: Path, names: tuple[str, ...]) -> None:
    # Keep every old path until all replacements (including custom templates)
    # have succeeded. A failed rollback must leave the backup available.
    backup = stage / "previous"
    backup.mkdir()
    changed = []
    try:
        for name in names:
            target = output / name
            previous = backup / target.name
            if target.exists():
                target.rename(previous)
            changed.append(name)
            (stage / name).rename(target)
    except BaseException:
        for name in reversed(changed):
            target = output / name
            previous = backup / target.name
            if target.exists():
                target.rename(stage / name)
            if previous.exists():
                previous.rename(target)
        raise
    shutil.rmtree(backup)


def build_vercel_bundle(
    source_root: Path | str | None = None,
    output_dir: Path | str | None = None,
    *,
    require_media: bool = False,
) -> Path:
    """Build from this checkout, optionally reading ignored media from another."""
    source = _long_path(Path(source_root or ROOT).resolve())
    output = Path(output_dir or TEMPLATE).resolve()
    if not source.is_dir():
        raise NotADirectoryError(source)
    _check_destination(output)
    output.mkdir(parents=True, exist_ok=True)
    # Finish all transforms before replacing previously generated trees. This
    # also removes stale media and package files, without touching .vercel.
    stage = _long_path(output / f".build-{uuid4().hex[:12]}")
    stage.mkdir()
    try:
        data = stage / "api/_data"
        data.mkdir(parents=True)
        package = stage / "api/veritas_receipts"
        package.mkdir()
        for name in ("__init__", "models", "parser", "edgar", "federal_register", "usaspending",
                     "treasury", "bls", "fda", "congress", "sue_engine", "evidence", "video_links", "hosted_oauth", "mcp_server"):
            shutil.copyfile(ROOT / f"src/veritas/receipts/{name}.py", package / f"{name}.py")
        for name in ("microexpression_scan", "wording_scan"):
            shutil.copyfile(ROOT / f"src/veritas/features/{name}.py", package / f"{name}.py")
        samples = _showcase(stage / "public", data, source, require_media)
        _public_site(stage / "public", samples)
        _research(stage / "public")
        server_card = json.dumps({
            "serverInfo": {"name": "glass-house", "version": "1.0.0"},
            "description": "Zero-API-key source-available MCP server for checking statements on video against official U.S. government records (SEC EDGAR, USAspending, Federal Register, U.S. Treasury Fiscal Data, Bureau of Labor Statistics, openFDA) and rendering SHA-256 Receipt Cards.",
            "transport": {"type": "streamable-http", "url": f"{ORIGIN}/api/mcp"},
            "stdio": {"command": "uvx", "args": ["--from", "git+https://github.com/Aculeus-inc/glass-house", "glass-house-mcp"]},
            "authentication": {"type": "none"},
            "homepage": ORIGIN,
            "repository": "https://github.com/Aculeus-inc/glass-house",
            "license": "VFL-1.0",
        }, indent=2)
        _write(stage / "public/.well-known/mcp/server-card.json", server_card)
        _write(stage / "public/mcp.json", server_card)
        if (ROOT / "server.json").is_file():
            _write(stage / "public/.well-known/mcp/server.json", (ROOT / "server.json").read_text(encoding="utf-8"))
        if (ROOT / "glama.json").is_file():
            _write(stage / "public/.well-known/glama.json", (ROOT / "glama.json").read_text(encoding="utf-8"))
        for name in TEMPLATES:
            if output != TEMPLATE:
                shutil.copyfile(TEMPLATE / name, stage / name)
            elif not (TEMPLATE / name).is_file():
                raise FileNotFoundError(TEMPLATE / name)
        (output / "api").mkdir(exist_ok=True)
        _install(stage, output, GENERATED if output == TEMPLATE else GENERATED + TEMPLATES)
    finally:
        backup = stage / "previous"
        if not backup.exists() or not any(backup.iterdir()):
            shutil.rmtree(stage)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT, help="Checkout with showcase videos and frames")
    parser.add_argument("--output-dir", type=Path, default=TEMPLATE)
    parser.add_argument("--require-media", action="store_true", help="Fail if any published video or frame is missing")
    args = parser.parse_args()
    print(build_vercel_bundle(args.source_root, args.output_dir, require_media=args.require_media))
