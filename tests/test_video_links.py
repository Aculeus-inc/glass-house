"""Unit & security tests for SSRF-safe video link resolution (X, Bluesky, direct MP4/WebM)."""

from __future__ import annotations

import io
import json

import httpx
import pytest
from PIL import Image

from veritas.receipts import video_links as vl


def _mp4_bytes(size: int = 64) -> bytes:
    body = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"
    return body.ljust(max(size, len(body)), b"\x00")


def _jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 36), "navy").save(buf, format="JPEG")
    return buf.getvalue()


@pytest.fixture
def public_dns(monkeypatch):
    monkeypatch.setattr(vl, "_resolve_host_ips", lambda host: ["93.184.216.34"])


@pytest.mark.parametrize("bad_url", [
    "",
    "not a url",
    "http://example.org/video.mp4",
    "file:///etc/passwd",
    "ftp://example.org/video.mp4",
    "https://user:pass@example.org/video.mp4",
    "https://example.org:8443/video.mp4",
    "https://localhost/video.mp4",
    "https://printer.local/video.mp4",
    "https://metadata.internal/video.mp4",
    "https://127.0.0.1/video.mp4",
    "https://169.254.169.254/latest/meta-data/",
    "https://10.0.0.5/video.mp4",
    "https://192.168.1.1/video.mp4",
    "https://[::1]/video.mp4",
    "https://[::ffff:127.0.0.1]/video.mp4",
])
def test_ssrf_url_validation_rejects_unsafe_targets(bad_url):
    with pytest.raises(vl.VideoLinkError):
        vl.validate_public_https_url(bad_url)


def test_ssrf_blocks_dns_rebinding_to_private_ip(monkeypatch):
    monkeypatch.setattr(vl, "_resolve_host_ips", lambda host: ["169.254.169.254"])
    with pytest.raises(vl.VideoLinkError, match="Private or local"):
        vl.validate_public_https_url("https://rebind.example.org/clip.mp4")


def test_ssrf_blocks_redirect_to_private_ip(monkeypatch):
    def fake_dns(host: str) -> list[str]:
        return ["93.184.216.34"] if host == "cdn.example.org" else ["169.254.169.254"]

    monkeypatch.setattr(vl, "_resolve_host_ips", fake_dns)
    transport = httpx.MockTransport(lambda req: httpx.Response(
        302, headers={"location": "https://169.254.169.254/latest/meta-data/"},
    ))
    with pytest.raises(vl.VideoLinkError, match="Private or local"):
        vl.download_video_link("https://cdn.example.org/clip.mp4", transport=transport)


def test_x_link_picks_best_fitting_mp4_and_falls_back_on_oversize(public_dns):
    big_url = "https://video.twimg.com/ext_tw_video/1/vid/1280x720/big.mp4"
    small_url = "https://video.twimg.com/ext_tw_video/1/vid/480x270/small.mp4"
    thumb_url = "https://pbs.twimg.com/ext_tw_video_thumb/1/img/thumb.jpg"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://api.fxtwitter.com/i/status/1845442658397049011":
            return httpx.Response(200, json={
                "code": 200,
                "tweet": {
                    "text": "Watch this testimony https://t.co/abc123",
                    "author": {"name": "C-SPAN", "screen_name": "cspan"},
                    "media": {
                        "videos": [{
                            "duration": 20.0,
                            "thumbnail_url": thumb_url,
                            "formats": [
                                {"container": "mp4", "mime_type": "video/mp4", "bitrate": 800_000, "url": big_url},
                                {"container": "mp4", "mime_type": "video/mp4", "bitrate": 256_000, "url": small_url},
                            ],
                        }],
                    },
                },
            })
        if url == big_url:
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=_mp4_bytes(4096))
        if url == small_url:
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=_mp4_bytes(512))
        if url == thumb_url:
            return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=_jpeg_bytes())
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    downloaded = vl.download_video_link(
        "https://x.com/cspan/status/1845442658397049011?s=20", max_bytes=2048, transport=transport,
    )
    assert downloaded.resolved.provider == "x"
    assert downloaded.resolved.speaker == "C-SPAN"
    assert "t.co" not in downloaded.resolved.caption_text
    assert downloaded.media_url == small_url
    assert downloaded.extension == ".mp4"
    assert downloaded.thumbnail_data_url and downloaded.thumbnail_data_url.startswith("data:image/jpeg;base64,")


def test_x_quote_tweet_video_resolved(public_dns):
    mp4_url = "https://video.twimg.com/ext_tw_video/2/vid/clip.mp4"
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={
        "code": 200,
        "tweet": {
            "text": "Look at what they said here",
            "author": {"name": "Commenter", "screen_name": "commenter"},
            "media": {},
            "quote": {
                "text": "Original hearing clip",
                "author": {"name": "Senate Committee", "screen_name": "senate"},
                "media": {"videos": [{"duration": 12.0, "url": mp4_url, "formats": []}]},
            },
        },
    }))
    resolved = vl.resolve_video_link("https://twitter.com/commenter/status/9999999999", transport=transport)
    assert resolved.speaker == "Senate Committee"
    assert resolved.media_url == mp4_url


def test_bluesky_link_resolves_to_pds_blob(public_dns):
    did = "did:plc:abc1234567890"
    cid = "bafkreihdwdcefgh4dqkjv67uzcmw7ojee6xedzdetojuzjevtenxquvyku"
    blob_url = f"https://pds.example.org/xrpc/com.atproto.sync.getBlob?did={did}&cid={cid}"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "resolveHandle" in url:
            return httpx.Response(200, json={"did": did})
        if "getPosts" in url:
            return httpx.Response(200, json={"posts": [{
                "author": {"handle": "press.example.org", "displayName": "Press Desk"},
                "record": {"text": "Briefing excerpt"},
                "embed": {"cid": cid, "thumbnail": "https://video.bsky.app/thumb.jpg"},
            }]})
        if url.startswith("https://plc.directory/"):
            return httpx.Response(200, json={"service": [{"id": "#atproto_pds", "serviceEndpoint": "https://pds.example.org"}]})
        if url == blob_url:
            return httpx.Response(200, headers={"content-type": "video/mp4"}, content=_mp4_bytes(256))
        if url == "https://video.bsky.app/thumb.jpg":
            return httpx.Response(200, headers={"content-type": "image/jpeg"}, content=_jpeg_bytes())
        return httpx.Response(404)

    downloaded = vl.download_video_link(
        "https://bsky.app/profile/press.example.org/post/3k7abc1234", transport=httpx.MockTransport(handler),
    )
    assert downloaded.resolved.provider == "bluesky"
    assert downloaded.resolved.speaker == "Press Desk"
    assert downloaded.extension == ".mp4"
    assert downloaded.thumbnail_data_url is not None


def test_direct_link_validates_magic_and_rejects_html(public_dns):
    html_transport = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "text/html"}, text="<html>nope</html>"),
    )
    with pytest.raises(vl.VideoLinkError, match="webpage"):
        vl.download_video_link("https://cdn.example.org/watch.mp4", transport=html_transport)

    bad_magic = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "video/mp4"}, content=b"NOT_AN_MP4_FILE_DATA"),
    )
    with pytest.raises(vl.VideoLinkError, match="playable MP4"):
        vl.download_video_link("https://cdn.example.org/bad.mp4", transport=bad_magic)


def test_youtube_returns_honest_cloud_message(public_dns):
    with pytest.raises(vl.VideoLinkError, match="free local app"):
        vl.resolve_video_link("https://www.youtube.com/watch?v=dQw4w9WgXcQ", allow_ytdlp=False)
