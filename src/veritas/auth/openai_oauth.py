"""OpenAI authorization code flow. Only installation and public client IDs persist."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from threading import RLock
from urllib.parse import urlencode, urlsplit

import httpx
import jwt

ISSUER = "https://auth.openai.com"
DISCOVERY_URL = ISSUER + "/.well-known/openid-configuration"
AUTHORIZE_URL = ISSUER + "/api/accounts/authorize"
TOKEN_URL = ISSUER + "/api/accounts/oauth/token"
RESOURCE = "https://api.openai.com/v1"
MANAGE_USAGE_URL = "https://chatgpt.com/settings/usage"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + PLAN_SCOPE
DYNAMIC = "dynamic_agent_client"
COOKIE = "fivetell_session"
_INSTALL_LOCK = RLock()


class AuthError(ValueError):
    """Safe to translate to a generic sign-in error."""


@dataclass(repr=False)
class Pending:
    state: str
    nonce: str
    verifier: str
    redirect: str
    client_id: str
    expires: float
    localhost: bool = False
    receipt: str = ""
    response: dict | None = None


@dataclass(repr=False)
class Session:
    lock: RLock = field(default_factory=RLock)
    owner: str = field(default_factory=lambda: secrets.token_hex(20))
    touched: float = field(default_factory=time.monotonic)
    mode: str = "none"
    explicit: bool = False
    pending: Pending | None = None
    api_key: str = ""
    client_id: str = ""
    subject: str = ""
    email: str = ""
    access_token: str = ""
    refresh_token: str = ""
    expires: float = 0
    plan_sharing_enabled: bool = False
    first_sign_in_confirmation_needed: bool = False
    confirmed: set[tuple[str, str]] = field(default_factory=set)
    generation: int = 0

    def switch(self, mode: str, key: str = "") -> None:
        self.generation += 1
        self.pending = None
        self.mode, self.explicit, self.api_key = mode, True, key
        self.subject = self.email = self.client_id = ""
        self.access_token = self.refresh_token = ""
        self.expires = 0
        self.plan_sharing_enabled = self.first_sign_in_confirmation_needed = False
        if mode == "none":
            self.owner = secrets.token_hex(20)

    def status(self, local: bool, oauth: bool, client_id: str | None = None) -> dict:
        with self.lock:
            if not self.explicit:
                self.mode = "local_codex" if local else "none"
            mode = self.mode if local or self.mode != "local_codex" else "none"
            out = {
                "mode": mode,
                "local_codex_available": local,
                "openai_oauth_available": oauth,
                "plan_sharing_enabled": self.plan_sharing_enabled,
                "first_sign_in_confirmation_needed": self.first_sign_in_confirmation_needed,
                "api_key_masked": "..." + self.api_key[-4:] if self.api_key else None,
                "email": self.email or None,
                "manage_usage_url": MANAGE_USAGE_URL,
            }
            if client_id and client_id != DYNAMIC:
                out["oauth_client_id"] = client_id
            return out

    def grant(self, tokens: dict, *, identity: tuple[str, dict] | None = None) -> None:
        token = tokens.get("access_token")
        scope = tokens.get("scope", "")
        if not isinstance(scope, str):
            raise AuthError
        enabled = PLAN_SCOPE in scope.split() if identity or "scope" in tokens else self.plan_sharing_enabled
        if enabled and (not isinstance(token, str) or not token):
            raise AuthError
        refresh = tokens.get("refresh_token", "" if identity else self.refresh_token)
        if not isinstance(refresh, str):
            raise AuthError
        expires = time.time() + int(tokens.get("expires_in", 3600))
        if identity:
            client_id, claims = identity
            self.switch("chatgpt_oauth")
            self.subject, self.client_id = claims["sub"], client_id
            self.email = claims.get("email") or ""
        self.expires = expires
        self.access_token, self.refresh_token = token or "", refresh
        self.plan_sharing_enabled = enabled
        self.first_sign_in_confirmation_needed = enabled and (self.client_id, self.subject) not in self.confirmed


class OpenAIOAuth:
    def __init__(self, config_dir: Path | None = None, transport: httpx.BaseTransport | None = None):
        self.directory = config_dir or Path(os.getenv("LOCALAPPDATA") or Path.home() / ".config") / "fivetell"
        self.transport = transport
        self.client_id = os.getenv("OPENAI_OAUTH_CLIENT_ID")
        self.redirect = os.getenv("OPENAI_OAUTH_REDIRECT_URI")
        self._secret = os.getenv("OPENAI_OAUTH_CLIENT_SECRET")
        self._lock = RLock()
        self._sessions: dict[str, Session] = {}
        self._next_cleanup = 0.0

    def session(self, cookie: str | None) -> tuple[str, Session]:
        now = time.monotonic()
        with self._lock:
            if now >= self._next_cleanup:
                self._sessions = {k: s for k, s in self._sessions.items() if now - s.touched < 86400}
                self._next_cleanup = now + 300
            current = self._sessions.get(cookie or "")
            if cookie and current and now - current.touched < 86400:
                current.touched = now
                return cookie, current
            sid = secrets.token_urlsafe(32)
            self._sessions[sid] = Session()
            return sid, self._sessions[sid]

    def rotate(self, sid: str, current: Session) -> str:
        with self._lock:
            if self._sessions.get(sid) is not current:
                raise AuthError
            del self._sessions[sid]
            replacement = secrets.token_urlsafe(32)
            self._sessions[replacement] = current
            return replacement

    def _registration(self, issued: str | None = None) -> dict:
        with _INSTALL_LOCK:
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = self.directory / "registration.json"
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if issued is None:
                    return data
            else:
                data = {"ext_agent_host_id": uuid.uuid4().urn}
            if issued:
                data["client_id"] = issued
            tmp = path.with_suffix("." + secrets.token_hex(10))
            try:
                with os.fdopen(os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_EXCL, 0o600), "w") as f:
                    json.dump(data, f)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
            return data

    def available(self, loopback: bool) -> bool:
        if self.client_id or self.redirect:
            return bool(self.client_id and self.redirect and self.client_id != DYNAMIC)
        return loopback

    def start(
        self,
        session: Session,
        loopback: bool,
        port: int,
        localhost: bool = False,
        *,
        reconsent: bool = False,
    ) -> str:
        if not self.available(loopback):
            raise AuthError
        extra = {}
        with session.lock:
            if self.client_id and self.redirect:
                client_id, redirect = self.client_id, self.redirect
            else:
                registration = self._registration()
                client_id = registration.get("client_id", DYNAMIC)
                redirect = f"http://127.0.0.1:{port}/auth/callback"
                extra["ext_agent_host_id"] = registration["ext_agent_host_id"]
                if client_id == DYNAMIC:
                    extra["agent_name_hint"] = "Glass House"
            # Do not retain ID tokens or put them in the browser's start response.
            if client_id == session.client_id and session.email:
                extra["login_hint"] = session.email
            if reconsent or (session.mode == "chatgpt_oauth" and not session.plan_sharing_enabled):
                extra["prompt"] = "consent"
            attempt = Pending(secrets.token_urlsafe(32), secrets.token_urlsafe(32),
                              secrets.token_urlsafe(64), redirect, client_id, time.monotonic() + 600)
            attempt.localhost = localhost and not self.client_id
            session.pending = attempt
            digest = hashlib.sha256(attempt.verifier.encode()).digest()
            return AUTHORIZE_URL + "?" + urlencode({
                "client_id": client_id, "response_type": "code", "redirect_uri": redirect,
                "scope": SCOPES, "resource": RESOURCE, "state": attempt.state, "nonce": attempt.nonce,
                "code_challenge_method": "S256",
                "code_challenge": base64.urlsafe_b64encode(digest).decode().rstrip("="), **extra,
            })

    def _request(self, url: str, data: dict | None = None) -> dict:
        with httpx.Client(transport=self.transport, timeout=15) as client:
            if data is not None:
                if self.client_id and self._secret:
                    data["client_secret"] = self._secret
                response = client.post(url, data=data)
            else:
                response = client.get(url)
            response.raise_for_status()
            result = response.json() if response.content else {}
            if not isinstance(result, dict):
                raise AuthError
            return result

    def _endpoint(self, name: str) -> str:
        discovery = self._request(DISCOVERY_URL)
        url = discovery[name]
        if (discovery.get("issuer", ISSUER) != ISSUER or not isinstance(url, str)
                or urlsplit(url).scheme != "https"):
            raise AuthError
        return url

    def _verify(self, token: str, client_id: str, nonce: str) -> dict:
        keys = self._request(self._endpoint("jwks_uri"))["keys"]
        kid = jwt.get_unverified_header(token)["kid"]
        key, = [k for k in keys if isinstance(k, dict) and k.get("kid") == kid and k.get("use", "sig") == "sig"
                and k.get("kty") == "RSA" and k.get("alg", "RS256") == "RS256"]
        claims = jwt.decode(token, jwt.PyJWK.from_dict(key).key, algorithms=["RS256"],
                            audience=client_id, issuer=ISSUER,
                            options={"require": ["exp", "iss", "aud", "nonce", "sub"], "strict_aud": True})
        if claims["nonce"] != nonce or not claims["sub"]:
            raise AuthError
        return claims

    def localhost_return(self, params: dict, port: int) -> str | None:
        # A browser cannot send a localhost cookie to 127.0.0.1. Return a single-use
        # receipt to the original origin and require its cookie before exchanging.
        with self._lock:
            candidates = list(self._sessions.values())
        for session in candidates:
            attempt = session.pending
            if not attempt or not attempt.localhost or attempt.state != params.get("state"):
                continue
            with session.lock:
                if (session.pending is not attempt or attempt.receipt or time.monotonic() >= attempt.expires
                        or urlsplit(attempt.redirect).port != port):
                    raise AuthError
                attempt.receipt = secrets.token_urlsafe(32)
                attempt.response = params
                return f"http://localhost:{port}/auth/callback?receipt={attempt.receipt}"
        return None

    def callback(self, session: Session, params: dict) -> bool:
        with session.lock:
            attempt = session.pending
            if attempt and attempt.receipt:
                if not secrets.compare_digest(attempt.receipt, params.get("receipt", "")):
                    raise AuthError
                params = attempt.response or {}
            if not attempt or not secrets.compare_digest(attempt.state, params.get("state", "")):
                raise AuthError
            session.pending = None
            if time.monotonic() >= attempt.expires:
                raise AuthError
            if params.get("error") == "access_denied":
                return False
            if "error" in params or not params.get("code") or params.get("iss", ISSUER) != ISSUER:
                raise AuthError
            issued = params.get("client_id", attempt.client_id)
            if not issued.strip() or issued == DYNAMIC:
                raise AuthError
            if attempt.client_id == DYNAMIC:
                self._registration(issued)
            elif issued != attempt.client_id:
                raise AuthError
            tokens = self._request(TOKEN_URL, {
                "grant_type": "authorization_code", "client_id": issued, "code": params["code"],
                "code_verifier": attempt.verifier, "redirect_uri": attempt.redirect, "resource": RESOURCE,
            })
            claims = self._verify(tokens["id_token"], issued, attempt.nonce)
            session.grant(tokens, identity=(issued, claims))
            return True

    def bearer(self, session: Session, generation: int) -> str:
        with session.lock:
            if session.generation != generation:
                raise AuthError
            if session.mode == "api_key":
                return session.api_key
            if session.mode != "chatgpt_oauth" or not session.plan_sharing_enabled:
                raise AuthError
            if session.expires <= time.time() + 60:
                if not session.refresh_token:
                    raise AuthError
                try:
                    tokens = self._request(TOKEN_URL, {
                        "grant_type": "refresh_token", "client_id": session.client_id,
                        "refresh_token": session.refresh_token, "resource": RESOURCE,
                    })
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code in (400, 401):
                        try:
                            err_code = str((exc.response.json() or {}).get("error") or "").lower()
                        except ValueError:
                            err_code = ""
                        if err_code in {
                            "invalid_grant", "invalid_refresh_token", "token_expired",
                            "refresh_token_expired", "refresh_token_invalidated", "refresh_token_reused",
                        }:
                            session.switch("none")
                    raise AuthError from None
                session.grant(tokens)
            if not session.plan_sharing_enabled or session.expires <= time.time():
                raise AuthError
            return session.access_token

    def logout(self, session: Session) -> None:
        with session.lock:
            refresh, client_id = session.refresh_token, session.client_id
            session.switch("none")
        if refresh:
            try:
                self._request(self._endpoint("revocation_endpoint"), {
                    "token": refresh, "token_type_hint": "refresh_token", "client_id": client_id,
                })
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                raise AuthError("Signed out here. Check your ChatGPT connection settings.") from exc
