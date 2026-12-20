"""Configure Vercel environment variables and flip Sign in with ChatGPT live on glass-house.app.

Usage:
    uv run python scripts/enable_hosted_chatgpt_oauth.py --client-id oaiapp_... [--client-secret ...]

What it does:
  1. Validates the OpenAI OAuth client ID (from https://platform.openai.com/oauth-apps).
  2. Sets OPENAI_OAUTH_CLIENT_ID, OPENAI_OAUTH_REDIRECT_URI, optional OPENAI_OAUTH_CLIENT_SECRET,
     and a freshly generated 48-byte GLASS_HOUSE_SESSION_SECRET in Vercel Production (via stdin,
     never echoing secrets).
  3. Redeploys deploy/vercel to production (`vercel deploy --prod --yes`).
  4. Verifies live GET https://glass-house.app/api/auth/status reports openai_oauth_available=true
     and POST /api/auth/openai/start returns a real authorize_url accepted by auth.openai.com.
"""

from __future__ import annotations

import argparse
import getpass
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
VERCEL_DIR = ROOT / "deploy" / "vercel"
SITE = "https://glass-house.app"
DEFAULT_REDIRECT = SITE + "/api/auth/openai/callback"


def _run_vercel(args: list[str], *, stdin_text: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    vercel_bin = shutil.which("vercel")
    if not vercel_bin:
        raise SystemExit("Vercel CLI not found on PATH. Install it with: npm i -g vercel")
    return subprocess.run(
        [vercel_bin, *args],
        cwd=str(VERCEL_DIR),
        input=stdin_text,
        text=True,
        capture_output=True,
        check=check,
    )


def _set_vercel_env(name: str, value: str, *, sensitive: bool) -> None:
    # Remove any existing production value cleanly before adding.
    _run_vercel(["env", "rm", name, "production", "--yes"], check=False)
    cmd = ["env", "add", name, "production", "--yes"]
    if sensitive:
        cmd.append("--sensitive")
    res = _run_vercel(cmd, stdin_text=value, check=False)
    if res.returncode != 0:
        # Fallback if older CLI rejects --sensitive or --yes on add
        res2 = _run_vercel(["env", "add", name, "production"], stdin_text=value, check=False)
        if res2.returncode != 0:
            raise SystemExit(f"Failed to set Vercel env {name}: {(res2.stderr or res.stderr).strip()}")
    print(f"  [ok] Set Vercel Production env: {name}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Enable hosted Sign in with ChatGPT on https://glass-house.app")
    parser.add_argument("--client-id", required=True, help="OpenAI OAuth client ID (e.g. oaiapp_...)")
    parser.add_argument("--client-secret", default="", help="Optional client secret (omit for public PKCE clients)")
    parser.add_argument("--prompt-secret", action="store_true", help="Prompt securely for client secret (no shell history)")
    parser.add_argument("--redirect-uri", default=DEFAULT_REDIRECT, help=f"Registered callback URL (default: {DEFAULT_REDIRECT})")
    parser.add_argument("--skip-deploy", action="store_true", help="Set env vars only without redeploying")
    args = parser.parse_args(argv)

    client_id = args.client_id.strip()
    if not client_id or client_id == "dynamic_agent_client" or len(client_id) < 6:
        raise SystemExit("Provide a valid registered OpenAI OAuth client ID (typically starting with oaiapp_).")
    client_secret = args.client_secret.strip()
    if args.prompt_secret and not client_secret:
        client_secret = getpass.getpass("OpenAI OAuth Client Secret (leave blank for public client): ").strip()
    session_secret = secrets.token_urlsafe(48)

    print("Configuring Vercel Production environment for glass-house.app...")
    _set_vercel_env("OPENAI_OAUTH_CLIENT_ID", client_id, sensitive=False)
    _set_vercel_env("OPENAI_OAUTH_REDIRECT_URI", args.redirect_uri.strip(), sensitive=False)
    _set_vercel_env("GLASS_HOUSE_SESSION_SECRET", session_secret, sensitive=True)
    if client_secret:
        _set_vercel_env("OPENAI_OAUTH_CLIENT_SECRET", client_secret, sensitive=True)
    else:
        _run_vercel(["env", "rm", "OPENAI_OAUTH_CLIENT_SECRET", "production", "--yes"], check=False)

    if not args.skip_deploy:
        print("Deploying production bundle so new environment variables take effect...")
        dep = _run_vercel(["deploy", "--prod", "--yes"], check=False)
        if dep.returncode != 0:
            raise SystemExit(f"Vercel production deploy failed:\n{dep.stderr}")
        print("  [ok] Production deployment ready.")

    print("Verifying live Sign in with ChatGPT on https://glass-house.app...")
    with httpx.Client(base_url=SITE, timeout=20.0) as client:
        st = client.get("/api/auth/status")
        st.raise_for_status()
        status_json = st.json()
        if not status_json.get("openai_oauth_available"):
            raise SystemExit(f"Expected openai_oauth_available=true, got: {status_json}")
        start = client.post("/api/auth/openai/start", headers={"Origin": SITE})
        start.raise_for_status()
        auth_url = start.json()["authorize_url"]
        oai = httpx.get(auth_url, follow_redirects=False, timeout=15.0)
        if oai.status_code not in (302, 303):
            raise SystemExit(
                f"OpenAI rejected the authorize request (HTTP {oai.status_code}). "
                f"Check that {args.redirect_uri} is registered on {client_id}.\nBody: {oai.text[:300]}"
            )
    print(f"  [ok] LIVE! Continue with ChatGPT is now active on {SITE} (OpenAI redirect verified: HTTP {oai.status_code}).")


if __name__ == "__main__":
    main()
