"""SSRF-safe video link resolution and bounded download for X, Bluesky, and direct MP4/WebM URLs.

Shared verbatim between the local workbench and the Vercel serverless bundle (zero extra deps).
"""

from __future__ import annotations

import base64
import html as _html
import io
import ipaddress
import json
import re
import shutil
import socket
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unicodedata import category
from urllib.parse import quote, urljoin, urlsplit
from xml.etree import ElementTree as _ET

import httpx
from PIL import Image

USER_AGENT = "GlassHouse/1.0 (+https://glass-house.app)"
CLOUD_MAX_LINK_BYTES = 20 * 1024 * 1024
LOCAL_MAX_LINK_BYTES = 150 * 1024 * 1024
_MAX_JSON_BYTES = 4 * 1024 * 1024
_MAX_THUMB_BYTES = 4 * 1024 * 1024
_MAX_REDIRECTS = 4

_X_HOSTS = frozenset({
    "x.com", "www.x.com", "mobile.x.com", "m.x.com",
    "twitter.com", "www.twitter.com", "mobile.twitter.com", "m.twitter.com",
    "fxtwitter.com", "www.fxtwitter.com", "fixupx.com", "www.fixupx.com",
    "vxtwitter.com", "www.vxtwitter.com", "fixvx.com", "www.fixvx.com",
})
_X_STATUS_RE = re.compile(r"^/(?:i/web/|[^/]+/)?status(?:es)?/(\d{1,25})(?:/.*)?$", re.I)

_BSKY_HOSTS = frozenset({"bsky.app", "www.bsky.app"})
_BSKY_POST_RE = re.compile(r"^/profile/([A-Za-z0-9.:_-]{2,253})/post/([A-Za-z0-9_-]{4,64})(?:/.*)?$")

_YT_HOSTS = frozenset({"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be"})
_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")

_STREAMING_PAGE_HOSTS = frozenset({
    "tiktok.com", "www.tiktok.com", "vm.tiktok.com",
    "instagram.com", "www.instagram.com",
    "facebook.com", "www.facebook.com", "fb.watch",
    "vimeo.com", "www.vimeo.com",
    "twitch.tv", "www.twitch.tv", "clips.twitch.tv",
    "reddit.com", "www.reddit.com", "old.reddit.com", "v.redd.it",
    "c-span.org", "www.c-span.org",
})

_TCO_RE = re.compile(r"https?://t\.co/[A-Za-z0-9]+")


class VideoLinkError(ValueError):
    """Plain-language error safe to display directly to a visitor."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ResolvedVideoLink:
    provider: str
    provider_label: str
    source_url: str
    media_url: str
    fallback_media_urls: tuple[str, ...]
    extension: str
    filename: str
    speaker: str
    title: str
    caption_text: str
    duration_seconds: float | None
    thumbnail_url: str | None
    transcript: str = ""
    transcript_segments: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class DownloadedVideo:
    resolved: ResolvedVideoLink
    data: bytes
    extension: str
    filename: str
    media_url: str
    thumbnail_data_url: str | None


def _clean_text(text: str | None, limit: int = 400) -> str:
    if not isinstance(text, str):
        return ""
    stripped = "".join(c for c in text if c in "\n\t " or category(c) not in {"Cc", "Cf", "Cs"})
    cleaned = " ".join(_TCO_RE.sub("", stripped).split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(0, limit - 1)].rsplit(" ", 1)[0].rstrip(",;:") + "…"


def _safe_stem(value: str, fallback: str = "linked-video") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip(".-_")
    return (cleaned[:64] or fallback)


def _is_public_ip(raw_ip: str) -> bool:
    try:
        addr = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def _resolve_host_ips(host: str) -> list[str]:
    infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    return sorted({info[4][0] for info in infos if info and info[4]})


def validate_public_https_url(raw_url: str) -> str:
    """Validate that raw_url is a public HTTPS URL with no credentials or private-IP targets."""
    if not isinstance(raw_url, str):
        raise VideoLinkError("Paste a valid video link starting with https://.")
    candidate = raw_url.strip()
    if not candidate or len(candidate) > 2048 or any(ch.isspace() for ch in candidate):
        raise VideoLinkError("Paste a valid video link starting with https://.")
    if candidate.startswith(("x.com/", "twitter.com/", "bsky.app/", "youtube.com/", "youtu.be/", "www.")):
        candidate = "https://" + candidate
    parsed = urlsplit(candidate)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise VideoLinkError("Only public https:// video links are supported.")
    if parsed.username or parsed.password:
        raise VideoLinkError("Links with embedded credentials aren’t supported.")
    if parsed.port not in (None, 443):
        raise VideoLinkError("Only standard HTTPS video links are supported.")
    host = parsed.hostname.lower().rstrip(".")
    if (not host or host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".home.arpa"))
            or "." not in host):
        raise VideoLinkError("Enter a public web link.")
    # Reject private/local IP literals immediately before any DNS lookup.
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        pass
    else:
        if not _is_public_ip(host.strip("[]")):
            raise VideoLinkError("Private or local network links aren’t allowed.")
        return candidate
    try:
        ips = _resolve_host_ips(host)
    except OSError:
        raise VideoLinkError("That website couldn’t be reached. Check the link and try again.") from None
    if not ips or not all(_is_public_ip(ip) for ip in ips):
        raise VideoLinkError("Private or local network links aren’t allowed.")
    return candidate


def valid_video_magic(header: bytes, extension: str) -> bool:
    if extension == ".mp4":
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if extension == ".webm":
        return header.startswith(b"\x1a\x45\xdf\xa3")
    if extension == ".mov":
        return len(header) >= 8 and header[4:8] in {b"ftyp", b"moov", b"wide", b"mdat"}
    if extension == ".mkv":
        return header.startswith(b"\x1a\x45\xdf\xa3")
    return False


def _extension_from_hints(url: str, content_type: str, header: bytes = b"") -> str | None:
    if header:
        if valid_video_magic(header, ".mp4"):
            return ".mp4"
        if valid_video_magic(header, ".webm"):
            return ".webm"
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if ct in {"video/mp4", "application/mp4"}:
        return ".mp4"
    if ct == "video/webm":
        return ".webm"
    suffix = Path(urlsplit(url).path).suffix.lower()
    if suffix in {".mp4", ".webm"}:
        return suffix
    return None


def _safe_stream_get(
    url: str,
    *,
    max_bytes: int,
    timeout: float = 25.0,
    transport: httpx.BaseTransport | None = None,
    allowed_media_only: bool = False,
) -> tuple[str, str, bytes]:
    """Fetch a public HTTPS URL with per-hop SSRF checks and a hard byte cap."""
    current = validate_public_https_url(url)
    headers = {"User-Agent": USER_AGENT, "Accept": "*/*"}
    with httpx.Client(
        transport=transport,
        follow_redirects=False,
        trust_env=False,
        timeout=httpx.Timeout(timeout, connect=8.0),
        headers=headers,
    ) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            with client.stream("GET", current) as response:
                if response.status_code in {301, 302, 303, 307, 308}:
                    location = response.headers.get("location", "").strip()
                    if not location:
                        raise VideoLinkError("The video link redirected without a destination.", 502)
                    current = validate_public_https_url(urljoin(current, location))
                    continue
                if response.status_code == 404:
                    raise VideoLinkError("That link wasn’t found or the post isn’t public.", 404)
                if response.status_code in {401, 403}:
                    raise VideoLinkError("That video isn’t publicly accessible without signing in.", 422)
                if response.status_code >= 400:
                    raise VideoLinkError("The video host returned an error. Try again or upload a file.", 502)
                raw_len = response.headers.get("content-length")
                if raw_len and raw_len.isdigit() and int(raw_len) > max_bytes:
                    mb = max_bytes // (1024 * 1024)
                    raise VideoLinkError(
                        f"That video is larger than the {mb} MB link limit. Trim it or use the free local app.",
                        413,
                    )
                ct = (response.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
                if allowed_media_only and ct.startswith("text/"):
                    raise VideoLinkError(
                        "That link points to a webpage, not a video file. Paste an X or Bluesky post link or a direct MP4/WebM link.",
                        422,
                    )
                buf = bytearray()
                for chunk in response.iter_bytes():
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        mb = max_bytes // (1024 * 1024)
                        raise VideoLinkError(
                            f"That video is larger than the {mb} MB link limit. Trim it or use the free local app.",
                            413,
                        )
                return current, ct, bytes(buf)
    raise VideoLinkError("That video link redirected too many times.", 400)


def _fetch_json(url: str, *, transport: httpx.BaseTransport | None = None) -> dict[str, Any]:
    _, _, body = _safe_stream_get(url, max_bytes=_MAX_JSON_BYTES, timeout=15.0, transport=transport)
    try:
        data = json.loads(body.decode("utf-8", errors="strict"))
    except (ValueError, UnicodeDecodeError):
        raise VideoLinkError("Could not read metadata from that link.", 502) from None
    if not isinstance(data, dict):
        raise VideoLinkError("Could not read metadata from that link.", 502)
    return data


def _pick_x_variants(video_obj: dict[str, Any], duration: float | None, max_bytes: int) -> list[str]:
    candidates: list[tuple[int, str]] = []
    seen: set[str] = set()
    for bucket in ("formats", "variants"):
        for item in video_obj.get(bucket) or []:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            if not isinstance(url, str) or not url.startswith("https://") or url in seen:
                continue
            ct = str(item.get("mime_type") or item.get("content_type") or "").lower()
            container = str(item.get("container") or "").lower()
            if ct == "video/mp4" or container == "mp4" or ".mp4" in urlsplit(url).path.lower():
                bitrate = item.get("bitrate")
                bps = int(bitrate) if isinstance(bitrate, (int, float)) and bitrate > 0 else 0
                seen.add(url)
                candidates.append((bps, url))
    fallback = video_obj.get("url")
    if isinstance(fallback, str) and fallback.startswith("https://") and fallback not in seen:
        candidates.append((0, fallback))
    if not candidates:
        return []
    # Prefer the highest bitrate whose estimated size fits comfortably inside max_bytes.
    # Always retain lower-bitrate fallbacks in case the real stream is larger than estimated.
    dur = duration if isinstance(duration, (int, float)) and duration > 0 else 60.0
    budget = int(max_bytes * 0.90)
    fitting = sorted([(bps, u) for bps, u in candidates if bps > 0 and (bps * dur / 8) <= budget], reverse=True)
    smallest_first = sorted([c for c in candidates if c not in fitting], key=lambda pair: (pair[0] or 10**12))
    ordered = [u for _, u in fitting] + [u for _, u in smallest_first]
    return ordered


def _resolve_x(
    tweet_id: str,
    *,
    max_bytes: int,
    transport: httpx.BaseTransport | None = None,
) -> ResolvedVideoLink:
    data = _fetch_json(f"https://api.fxtwitter.com/i/status/{tweet_id}", transport=transport)
    tweet = data.get("tweet")
    if not isinstance(tweet, dict):
        raise VideoLinkError("That X post wasn’t found or isn’t public.", 404)
    # Check the post's own video first, then fall back to a quoted post's video.
    target = tweet
    videos = (tweet.get("media") or {}).get("videos") or []
    if not videos and isinstance(tweet.get("quote"), dict):
        q_videos = (tweet["quote"].get("media") or {}).get("videos") or []
        if q_videos:
            target = tweet["quote"]
            videos = q_videos
    if not videos or not isinstance(videos[0], dict):
        raise VideoLinkError("That X post doesn’t contain a downloadable video.", 422)
    video_obj = videos[0]
    duration = video_obj.get("duration")
    dur_s = float(duration) if isinstance(duration, (int, float)) and duration > 0 else None
    urls = _pick_x_variants(video_obj, dur_s, max_bytes)
    if not urls:
        raise VideoLinkError("No playable MP4 video stream was found on that X post.", 422)
    # Validate every chosen stream URL before returning.
    clean_urls = [validate_public_https_url(u) for u in urls[:4]]
    author = target.get("author") or {}
    handle = _safe_stem(str(author.get("screen_name") or "post"), "post")
    speaker = _clean_text(author.get("name") or author.get("screen_name"), 120) or "X speaker"
    caption = _clean_text(target.get("text"), 600)
    title = _clean_text(target.get("text"), 130) or f"Video from @{handle}"
    thumb = video_obj.get("thumbnail_url")
    thumb_url = validate_public_https_url(thumb) if isinstance(thumb, str) and thumb.startswith("https://") else None
    return ResolvedVideoLink(
        provider="x",
        provider_label="X",
        source_url=f"https://x.com/{handle}/status/{tweet_id}",
        media_url=clean_urls[0],
        fallback_media_urls=tuple(clean_urls[1:]),
        extension=".mp4",
        filename=f"x-{handle}-{tweet_id}.mp4",
        speaker=speaker,
        title=title,
        caption_text=caption,
        duration_seconds=dur_s,
        thumbnail_url=thumb_url,
    )


def _resolve_bluesky(
    actor: str,
    rkey: str,
    *,
    transport: httpx.BaseTransport | None = None,
) -> ResolvedVideoLink:
    did = actor
    if not did.startswith("did:"):
        resolved = _fetch_json(
            f"https://public.api.bsky.app/xrpc/com.atproto.identity.resolveHandle?handle={quote(actor, safe='')}",
            transport=transport,
        )
        did = str(resolved.get("did") or "").strip()
        if not did.startswith("did:"):
            raise VideoLinkError("That Bluesky account wasn’t found.", 404)
    at_uri = f"at://{did}/app.bsky.feed.post/{rkey}"
    payload = _fetch_json(
        f"https://public.api.bsky.app/xrpc/app.bsky.feed.getPosts?uris={quote(at_uri, safe='')}",
        transport=transport,
    )
    posts = payload.get("posts") or []
    if not posts or not isinstance(posts[0], dict):
        raise VideoLinkError("That Bluesky post wasn’t found or isn’t public.", 404)
    post = posts[0]
    embed = post.get("embed") or {}
    cid = embed.get("cid") or (embed.get("media") or {}).get("cid")
    if not cid:
        rec_embed = (post.get("record") or {}).get("embed") or {}
        vid_ref = (rec_embed.get("video") or (rec_embed.get("media") or {}).get("video") or {}).get("ref") or {}
        cid = vid_ref.get("$link")
    if not isinstance(cid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{16,128}", cid):
        raise VideoLinkError("That Bluesky post doesn’t contain a video.", 422)
    if did.startswith("did:plc:"):
        did_doc = _fetch_json(f"https://plc.directory/{quote(did, safe=':')}", transport=transport)
    elif did.startswith("did:web:"):
        web_host = did[len("did:web:"):]
        did_doc = _fetch_json(f"https://{web_host}/.well-known/did.json", transport=transport)
    else:
        raise VideoLinkError("That Bluesky video host isn’t supported yet.", 422)
    pds = next(
        (s.get("serviceEndpoint") for s in (did_doc.get("service") or [])
         if isinstance(s, dict) and s.get("id") in {"#atproto_pds", did + "#atproto_pds"}),
        None,
    )
    if not isinstance(pds, str):
        raise VideoLinkError("Could not locate the Bluesky video server for that post.", 502)
    pds_base = validate_public_https_url(pds.rstrip("/"))
    media_url = f"{pds_base}/xrpc/com.atproto.sync.getBlob?did={quote(did, safe=':')}&cid={quote(cid, safe='')}"
    author = post.get("author") or {}
    handle = _safe_stem(str(author.get("handle") or actor), "bluesky")
    speaker = _clean_text(author.get("displayName") or author.get("handle"), 120) or "Bluesky speaker"
    record_text = (post.get("record") or {}).get("text")
    caption = _clean_text(record_text, 600)
    title = _clean_text(record_text, 130) or f"Video from @{handle}"
    thumb = embed.get("thumbnail") or (embed.get("media") or {}).get("thumbnail")
    thumb_url = validate_public_https_url(thumb) if isinstance(thumb, str) and thumb.startswith("https://") else None
    return ResolvedVideoLink(
        provider="bluesky",
        provider_label="Bluesky",
        source_url=f"https://bsky.app/profile/{handle}/post/{rkey}",
        media_url=media_url,
        fallback_media_urls=(),
        extension=".mp4",
        filename=f"bsky-{handle}-{rkey}.mp4",
        speaker=speaker,
        title=title,
        caption_text=caption,
        duration_seconds=None,
        thumbnail_url=thumb_url,
    )


def _extract_youtube_id(parsed) -> str | None:
    host = (parsed.hostname or "").lower()
    parts = [p for p in parsed.path.split("/") if p]
    if host == "youtu.be" and parts and _YT_ID_RE.fullmatch(parts[0]):
        return parts[0]
    if host in _YT_HOSTS:
        if parts and parts[0] in {"shorts", "embed", "live"} and len(parts) >= 2 and _YT_ID_RE.fullmatch(parts[1]):
            return parts[1]
        from urllib.parse import parse_qs
        vid = (parse_qs(parsed.query).get("v") or [""])[0]
        if _YT_ID_RE.fullmatch(vid):
            return vid
    return None


def fetch_youtube_transcript(
    video_id: str,
    *,
    transport: httpx.BaseTransport | None = None,
) -> tuple[str, list[dict[str, Any]], float | None]:
    """Fetch keyless public English timed captions via YouTube's Innertube Android player client.

    Returns (full_transcript, segments, duration_seconds). Fails closed cleanly to ("", [], None).
    """
    if not _YT_ID_RE.fullmatch(video_id):
        return "", [], None
    try:
        with httpx.Client(
            transport=transport,
            trust_env=False,
            timeout=httpx.Timeout(10.0, connect=5.0),
            headers={"User-Agent": "com.google.android.youtube/20.10.38 (Linux; U; Android 14)"},
        ) as client:
            player = client.post(
                "https://www.youtube.com/youtubei/v1/player?prettyPrint=false",
                json={
                    "videoId": video_id,
                    "context": {
                        "client": {
                            "clientName": "ANDROID",
                            "clientVersion": "20.10.38",
                            "hl": "en",
                            "gl": "US",
                        }
                    },
                },
            )
            if player.status_code != 200:
                return "", [], None
            pdata = player.json()
            if not isinstance(pdata, dict):
                return "", [], None
            vd = pdata.get("videoDetails") or {}
            raw_len = vd.get("lengthSeconds")
            duration = float(raw_len) if isinstance(raw_len, (int, float, str)) and str(raw_len).isdigit() else None
            tracks = (
                (pdata.get("captions") or {})
                .get("playerCaptionsTracklistRenderer", {})
                .get("captionTracks")
                or []
            )
            if not isinstance(tracks, list) or not tracks:
                return "", [], duration
            # Prefer manual English captions, then auto-generated English, then first track.
            chosen = (
                next((t for t in tracks if str(t.get("languageCode", "")).lower().startswith("en") and t.get("kind") != "asr"), None)
                or next((t for t in tracks if str(t.get("languageCode", "")).lower().startswith("en")), None)
                or tracks[0]
            )
            base_url = chosen.get("baseUrl") if isinstance(chosen, dict) else None
            if not isinstance(base_url, str) or not base_url.startswith("https://www.youtube.com/"):
                return "", [], duration
            cap_url = validate_public_https_url(base_url + ("&fmt=srv3" if "fmt=" not in base_url else ""))
            cap_resp = client.get(cap_url)
            if cap_resp.status_code != 200 or not cap_resp.text.strip():
                return "", [], duration
            root = _ET.fromstring(cap_resp.text)
            segments: list[dict[str, Any]] = []
            for p_el in root.iter("p"):
                raw_t = p_el.attrib.get("t")
                raw_d = p_el.attrib.get("d", "2000")
                if raw_t is None:
                    continue
                try:
                    start_s = round(max(0.0, int(raw_t) / 1000.0), 2)
                    dur_s = max(0.2, int(raw_d) / 1000.0)
                except ValueError:
                    continue
                pieces = [s.text for s in p_el.iter("s") if s.text] if list(p_el) else ([p_el.text] if p_el.text else [])
                text = " ".join(_html.unescape("".join(pieces)).split()).strip()
                if text:
                    segments.append({"start_s": start_s, "end_s": round(start_s + dur_s, 2), "text": text})
                    if len(segments) >= 240:
                        break
            if not segments:
                for t_el in root.iter("text"):
                    raw_s = t_el.attrib.get("start")
                    raw_d = t_el.attrib.get("dur", "2.0")
                    if raw_s is None:
                        continue
                    try:
                        start_s = round(max(0.0, float(raw_s)), 2)
                        dur_s = max(0.2, float(raw_d))
                    except ValueError:
                        continue
                    text = " ".join(_html.unescape(t_el.text or "").split()).strip()
                    if text:
                        segments.append({"start_s": start_s, "end_s": round(start_s + dur_s, 2), "text": text})
                        if len(segments) >= 240:
                            break
            transcript = " ".join(s["text"] for s in segments).strip()
            return transcript[:32000], segments, duration
    except Exception:
        return "", [], None


def _resolve_youtube(
    video_id: str,
    *,
    transport: httpx.BaseTransport | None = None,
) -> ResolvedVideoLink:
    canonical = f"https://www.youtube.com/watch?v={video_id}"
    speaker, title, thumb_url = "", f"YouTube video {video_id}", None
    try:
        meta = _fetch_json(
            f"https://www.youtube.com/oembed?url={quote(canonical, safe='')}&format=json",
            transport=transport,
        )
        speaker = _clean_text(meta.get("author_name"), 120)
        title = _clean_text(meta.get("title"), 130) or title
        thumb = meta.get("thumbnail_url")
        if isinstance(thumb, str) and thumb.startswith("https://"):
            thumb_url = validate_public_https_url(thumb)
    except VideoLinkError:
        pass
    transcript, segments, duration = fetch_youtube_transcript(video_id, transport=transport)
    return ResolvedVideoLink(
        provider="youtube",
        provider_label="YouTube",
        source_url=canonical,
        media_url=canonical,
        fallback_media_urls=(),
        extension=".mp4",
        filename=f"youtube-{video_id}.mp4",
        speaker=speaker,
        title=title,
        caption_text=title,
        duration_seconds=duration,
        thumbnail_url=thumb_url,
        transcript=transcript,
        transcript_segments=tuple(segments),
    )


def resolve_video_link(
    raw_url: str,
    *,
    max_bytes: int = CLOUD_MAX_LINK_BYTES,
    allow_ytdlp: bool = False,
    allow_youtube_direct: bool = False,
    transport: httpx.BaseTransport | None = None,
) -> ResolvedVideoLink:
    """Resolve a public X, Bluesky, YouTube (Gemini/local), or direct MP4/WebM link."""
    clean_url = validate_public_https_url(raw_url)
    parsed = urlsplit(clean_url)
    host = (parsed.hostname or "").lower()

    if host in _X_HOSTS:
        match = _X_STATUS_RE.match(parsed.path)
        if not match:
            raise VideoLinkError("Paste a direct X post link (like https://x.com/user/status/123456…).")
        return _resolve_x(match.group(1), max_bytes=max_bytes, transport=transport)

    if host in _BSKY_HOSTS:
        match = _BSKY_POST_RE.match(parsed.path)
        if not match:
            raise VideoLinkError("Paste a direct Bluesky post link (like https://bsky.app/profile/…/post/…).")
        return _resolve_bluesky(match.group(1), match.group(2), transport=transport)

    if host in _YT_HOSTS:
        vid = _extract_youtube_id(parsed)
        if not vid:
            raise VideoLinkError("Paste a direct YouTube video link (like https://www.youtube.com/watch?v=…).")
        if allow_youtube_direct:
            return _resolve_youtube(vid, transport=transport)
        if allow_ytdlp:
            return ResolvedVideoLink(
                provider="ytdlp",
                provider_label="YouTube",
                source_url=f"https://www.youtube.com/watch?v={vid}",
                media_url=f"https://www.youtube.com/watch?v={vid}",
                fallback_media_urls=(),
                extension=".mp4",
                filename=f"youtube-{vid}.mp4",
                speaker="",
                title=f"YouTube video {vid}",
                caption_text="",
                duration_seconds=None,
                thumbnail_url=None,
            )
        raise VideoLinkError(
            "YouTube links analyze directly with a free Google Gemini API key (connect in Account), "
            "or run the free local app.",
            422,
        )

    suffix = Path(parsed.path).suffix.lower()
    if host in _STREAMING_PAGE_HOSTS and suffix not in {".mp4", ".webm"}:
        if allow_ytdlp:
            return ResolvedVideoLink(
                provider="ytdlp",
                provider_label="Web video",
                source_url=clean_url,
                media_url=clean_url,
                fallback_media_urls=(),
                extension=".mp4",
                filename=_safe_stem(f"{host}-{parsed.path.rsplit('/', 1)[-1]}", "web-video") + ".mp4",
                speaker="",
                title=host,
                caption_text="",
                duration_seconds=None,
                thumbnail_url=None,
            )
        raise VideoLinkError(
            "YouTube and streaming pages block web downloads. Paste an X or Bluesky video link, "
            "a direct MP4/WebM link, or run the free local app for YouTube links.",
            422,
        )

    name = Path(parsed.path).name
    stem = _safe_stem(Path(name).stem if name else host, "direct-video")
    ext = suffix if suffix in {".mp4", ".webm"} else ".mp4"
    return ResolvedVideoLink(
        provider="direct",
        provider_label="Direct video",
        source_url=clean_url,
        media_url=clean_url,
        fallback_media_urls=(),
        extension=ext,
        filename=f"{stem}{ext}",
        speaker="",
        title=name or host,
        caption_text="",
        duration_seconds=None,
        thumbnail_url=None,
    )


def fetch_thumbnail_data_url(
    thumbnail_url: str | None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> str | None:
    """Safely fetch and resize a video poster into a tiny data:image/jpeg URI (<= 32 KB)."""
    if not thumbnail_url:
        return None
    try:
        _, _, raw = _safe_stream_get(thumbnail_url, max_bytes=_MAX_THUMB_BYTES, timeout=10.0, transport=transport)
        with Image.open(io.BytesIO(raw)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((384, 384), Image.Resampling.LANCZOS)
            for quality in (72, 58, 45):
                out = io.BytesIO()
                rgb.save(out, format="JPEG", quality=quality, optimize=True)
                encoded = "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode("ascii")
                if len(encoded) <= 32768:
                    return encoded
    except Exception:
        return None
    return None


def _download_with_ytdlp(url: str, max_bytes: int) -> tuple[bytes, str, str]:
    binary = shutil.which("yt-dlp")
    if not binary:
        raise VideoLinkError(
            "Install yt-dlp on your computer to fetch YouTube or streaming pages, "
            "or paste an X, Bluesky, or direct MP4 link.",
            422,
        )
    with tempfile.TemporaryDirectory(prefix="glasshouse_link_") as tmp:
        out_tpl = str(Path(tmp) / "clip.%(ext)s")
        proc = subprocess.run(
            [
                binary, "--no-playlist", "--no-warnings",
                "--max-filesize", str(max_bytes),
                "-f", "best[ext=mp4][vcodec!=none][acodec!=none]/best[ext=mp4]/best",
                "-o", out_tpl, "--", url,
            ],
            capture_output=True, text=True, timeout=180,
        )
        files = sorted(Path(tmp).glob("clip.*"))
        if proc.returncode != 0 or not files:
            raise VideoLinkError("Couldn’t download a playable clip from that page.", 422)
        chosen = files[0]
        ext = chosen.suffix.lower()
        if ext not in {".mp4", ".webm", ".mkv", ".mov"}:
            raise VideoLinkError("That link didn’t return an MP4, WebM, MOV, or MKV video.", 422)
        raw = chosen.read_bytes()
        if not raw or len(raw) > max_bytes:
            raise VideoLinkError("That video exceeds the size limit.", 413)
        return raw, ext, chosen.name


def download_video_link(
    raw_url: str,
    *,
    max_bytes: int = CLOUD_MAX_LINK_BYTES,
    allow_ytdlp: bool = False,
    include_thumbnail: bool = True,
    resolved: ResolvedVideoLink | None = None,
    transport: httpx.BaseTransport | None = None,
) -> DownloadedVideo:
    """Resolve and download a video link with strict SSRF checks, byte limits, and magic-byte verification."""
    if resolved is None:
        resolved = resolve_video_link(raw_url, max_bytes=max_bytes, allow_ytdlp=allow_ytdlp, transport=transport)
    if resolved.provider == "ytdlp":
        data, ext, fname = _download_with_ytdlp(resolved.source_url, max_bytes)
        if not valid_video_magic(data[:16], ext):
            raise VideoLinkError("The downloaded file is not a playable video.", 422)
        return DownloadedVideo(
            resolved=resolved, data=data, extension=ext, filename=fname,
            media_url=resolved.source_url, thumbnail_data_url=None,
        )

    last_err: VideoLinkError | None = None
    for candidate_url in (resolved.media_url, *resolved.fallback_media_urls):
        try:
            final_url, content_type, data = _safe_stream_get(
                candidate_url, max_bytes=max_bytes, timeout=35.0, transport=transport, allowed_media_only=True,
            )
            ext = _extension_from_hints(final_url, content_type, data[:16])
            if ext not in {".mp4", ".webm"} or not valid_video_magic(data[:16], ext):
                raise VideoLinkError(
                    "That link didn’t return a playable MP4 or WebM video. Try an X or Bluesky post link or a direct MP4 URL.",
                    422,
                )
            filename = Path(resolved.filename).with_suffix(ext).name
            thumb = fetch_thumbnail_data_url(resolved.thumbnail_url, transport=transport) if include_thumbnail else None
            return DownloadedVideo(
                resolved=resolved,
                data=data,
                extension=ext,
                filename=filename,
                media_url=final_url,
                thumbnail_data_url=thumb,
            )
        except VideoLinkError as exc:
            last_err = exc
            if exc.status_code == 413:
                continue  # Try the next lower-bitrate MP4 variant!
            raise
    raise last_err or VideoLinkError("Could not download a video within the size limit.", 413)
