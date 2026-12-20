"""Stateless hosted Sign in with ChatGPT (OAuth 2.0 PKCE + OIDC) for serverless deployments.

Uses AES-256-GCM sealed HttpOnly cookies (split across short-lived pending, access, and refresh
cookies to stay well below browser 4 KB cookie limits) and RS256 JWKS verification against
https://auth.openai.com/.well-known/openid-configuration.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx
import jwt
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

ISSUER = "https://auth.openai.com"
DISCOVERY_URL = ISSUER + "/.well-known/openid-configuration"
DEFAULT_AUTHORIZE_URL = ISSUER + "/api/accounts/authorize"
DEFAULT_TOKEN_URL = ISSUER + "/api/accounts/oauth/token"
RESOURCE = "https://api.openai.com/v1"
MANAGE_USAGE_URL = "https://chatgpt.com/settings/usage"
PLAN_SCOPE = "chatgpt.tokens.use.direct"
SCOPES = "openid profile email offline_access resource.invoke " + PLAN_SCOPE
DYNAMIC_CLIENT = "dynamic_agent_client"

PENDING_COOKIE = "__Secure-gh-op"
ACCESS_COOKIE = "__Secure-gh-oa"
REFRESH_COOKIE = "__Secure-gh-or"

_MIN_SECRET_LEN = 32
_PENDING_TTL_S = 600
_COOKIE_MAX_AGE_S = 30 * 24 * 3600
_DISCOVERY_TTL_S = 3600.0
_JWKS_TTL_S = 3600.0
_UNUSABLE_REFRESH_ERRORS = frozenset({
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
})


class HostedOAuthError(ValueError):
    """Safe to convert into a generic user-facing sign-in error."""


@dataclass(frozen=True)
class HostedOAuthSession:
    client_id: str
    subject: str
    email: str
    access_token: str
    refresh_token: str
    expires_at: float
    plan_sharing_enabled: bool
    confirmed: bool


class HostedOpenAIOAuth:
    """Stateless OAuth 2.0 PKCE + OIDC handler for hosted HTTPS deployments."""

    def __init__(self, transport: httpx.BaseTransport | None = None):
        self.transport = transport
        self._discovery_cache: tuple[float, dict[str, Any]] | None = None
        self._jwks_cache: tuple[float, list[dict[str, Any]]] | None = None

    @property
    def client_id(self) -> str:
        return (os.getenv("OPENAI_OAUTH_CLIENT_ID") or "").strip()

    @property
    def client_secret(self) -> str:
        return (os.getenv("OPENAI_OAUTH_CLIENT_SECRET") or "").strip()

    @property
    def configured_redirect_uri(self) -> str:
        return (os.getenv("OPENAI_OAUTH_REDIRECT_URI") or "").strip()

    @property
    def session_secret(self) -> str:
        return (os.getenv("GLASS_HOUSE_SESSION_SECRET") or "").strip()

    def available(self) -> bool:
        cid = self.client_id
        secret = self.session_secret
        return bool(cid and cid != DYNAMIC_CLIENT and len(secret) >= _MIN_SECRET_LEN)

    def redirect_uri(self, request_base_url: str) -> str:
        if self.configured_redirect_uri:
            return self.configured_redirect_uri
        return request_base_url.rstrip("/") + "/api/auth/openai/callback"

    def _derive_key(self, purpose: str) -> bytes:
        secret = self.session_secret
        if len(secret) < _MIN_SECRET_LEN:
            raise HostedOAuthError("Session encryption secret is not configured.")
        hkdf = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=b"glass-house-hosted-oauth-v1",
            info=purpose.encode("ascii"),
        )
        return hkdf.derive(secret.encode("utf-8"))

    def seal(self, purpose: str, payload: dict[str, Any]) -> str:
        key = self._derive_key(purpose)
        nonce = secrets.token_bytes(12)
        aad = f"glass-house:oauth:{purpose}".encode("ascii")
        raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        ct = AESGCM(key).encrypt(nonce, raw, aad)
        return base64.urlsafe_b64encode(nonce + ct).decode("ascii").rstrip("=")

    def unseal(self, purpose: str, token: str | None) -> dict[str, Any] | None:
        if not token or not isinstance(token, str) or len(token) > 4096:
            return None
        if not self.available():
            return None
        try:
            padded = token + "=" * (-len(token) % 4)
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
            if len(raw) < 29:
                return None
            nonce, ct = raw[:12], raw[12:]
            aad = f"glass-house:oauth:{purpose}".encode("ascii")
            plain = AESGCM(self._derive_key(purpose)).decrypt(nonce, ct, aad)
            obj = json.loads(plain.decode("utf-8"))
            return obj if isinstance(obj, dict) else None
        except (ValueError, TypeError, InvalidTag, HostedOAuthError):
            return None

    def _http_json(self, url: str, data: dict[str, str] | None = None) -> dict[str, Any]:
        with httpx.Client(transport=self.transport, trust_env=False, timeout=15.0) as client:
            if data is not None:
                form = dict(data)
                if self.client_secret:
                    form["client_secret"] = self.client_secret
                response = client.post(url, data=form)
            else:
                response = client.get(url)
            response.raise_for_status()
            body = response.json() if response.content else {}
            if not isinstance(body, dict):
                raise HostedOAuthError("Invalid upstream OAuth response.")
            return body

    def _discovery(self) -> dict[str, Any]:
        now = time.monotonic()
        if self._discovery_cache and now < self._discovery_cache[0]:
            return self._discovery_cache[1]
        doc = self._http_json(DISCOVERY_URL)
        if doc.get("issuer") != ISSUER:
            raise HostedOAuthError("Unexpected OpenID issuer.")
        self._discovery_cache = (now + _DISCOVERY_TTL_S, doc)
        return doc

    def _endpoint(self, name: str, fallback: str | None = None) -> str:
        doc = self._discovery()
        target = doc.get(name) or fallback
        if not isinstance(target, str) or urlsplit(target).scheme != "https":
            raise HostedOAuthError(f"Invalid OAuth endpoint: {name}")
        return target

    def _jwks(self, *, force_refresh: bool = False) -> list[dict[str, Any]]:
        now = time.monotonic()
        if not force_refresh and self._jwks_cache and now < self._jwks_cache[0]:
            return self._jwks_cache[1]
        keys = self._http_json(self._endpoint("jwks_uri")).get("keys")
        if not isinstance(keys, list):
            raise HostedOAuthError("Invalid JWKS response.")
        valid = [k for k in keys if isinstance(k, dict)]
        self._jwks_cache = (now + _JWKS_TTL_S, valid)
        return valid

    def _verify_id_token(self, id_token: str, client_id: str, nonce: str) -> dict[str, Any]:
        header = jwt.get_unverified_header(id_token)
        kid = header.get("kid")
        if not isinstance(kid, str) or not kid:
            raise HostedOAuthError("Missing signing key ID.")
        for force in (False, True):
            keys = self._jwks(force_refresh=force)
            matches = [
                k for k in keys
                if k.get("kid") == kid
                and k.get("use", "sig") == "sig"
                and k.get("kty") == "RSA"
                and k.get("alg", "RS256") == "RS256"
            ]
            if len(matches) == 1:
                claims = jwt.decode(
                    id_token,
                    jwt.PyJWK.from_dict(matches[0]).key,
                    algorithms=["RS256"],
                    audience=client_id,
                    issuer=ISSUER,
                    options={"require": ["exp", "iss", "aud", "nonce", "sub"], "strict_aud": True},
                )
                if claims.get("nonce") != nonce or not claims.get("sub"):
                    raise HostedOAuthError("ID token nonce or subject mismatch.")
                return claims
            if force:
                break
        raise HostedOAuthError("Matching JWKS signing key not found.")

    def start(
        self,
        request_base_url: str,
        *,
        existing: HostedOAuthSession | None = None,
        reconsent: bool = False,
    ) -> tuple[str, str]:
        """Return (authorize_url, sealed_pending_cookie)."""
        if not self.available():
            raise HostedOAuthError("Hosted ChatGPT sign-in is not configured.")
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        redirect = self.redirect_uri(request_base_url)
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
        params: dict[str, str] = {
            "client_id": self.client_id,
            "response_type": "code",
            "redirect_uri": redirect,
            "scope": SCOPES,
            "resource": RESOURCE,
            "state": state,
            "nonce": nonce,
            "code_challenge_method": "S256",
            "code_challenge": challenge,
        }
        if existing and existing.client_id == self.client_id and existing.email:
            params["login_hint"] = existing.email
        if reconsent or (existing and not existing.plan_sharing_enabled):
            params["prompt"] = "consent"
        pending_cookie = self.seal("pending", {
            "state": state,
            "nonce": nonce,
            "verifier": verifier,
            "redirect": redirect,
            "exp": int(time.time()) + _PENDING_TTL_S,
        })
        auth_url = DEFAULT_AUTHORIZE_URL + "?" + urlencode(params)
        return auth_url, pending_cookie

    def complete_callback(
        self,
        pending_token: str | None,
        params: dict[str, str],
        *,
        previously_confirmed_sub: str = "",
    ) -> tuple[bool, HostedOAuthSession | None]:
        """Verify callback, exchange authorization code, validate ID token, return (connected, session)."""
        if not self.available():
            raise HostedOAuthError("Hosted ChatGPT sign-in is not configured.")
        pending = self.unseal("pending", pending_token)
        if not pending:
            raise HostedOAuthError("Missing or expired sign-in transaction.")
        expected_state = str(pending.get("state") or "")
        given_state = str(params.get("state") or "")
        if not expected_state or not secrets.compare_digest(expected_state, given_state):
            raise HostedOAuthError("State verification failed.")
        if time.time() >= float(pending.get("exp") or 0):
            raise HostedOAuthError("Sign-in transaction expired.")
        if params.get("error") == "access_denied":
            return False, None
        if "error" in params or not params.get("code"):
            raise HostedOAuthError("Authorization failed.")
        if params.get("iss", ISSUER) != ISSUER:
            raise HostedOAuthError("Unexpected authorization issuer.")
        returned_cid = params.get("client_id")
        if returned_cid and returned_cid != self.client_id:
            raise HostedOAuthError("Unexpected client ID on callback.")
        token_url = self._endpoint("token_endpoint", DEFAULT_TOKEN_URL)
        tokens = self._http_json(token_url, {
            "grant_type": "authorization_code",
            "client_id": self.client_id,
            "code": params["code"],
            "code_verifier": str(pending["verifier"]),
            "redirect_uri": str(pending["redirect"]),
            "resource": RESOURCE,
        })
        id_token = tokens.get("id_token")
        if not isinstance(id_token, str) or not id_token:
            raise HostedOAuthError("Missing ID token.")
        claims = self._verify_id_token(id_token, self.client_id, str(pending["nonce"]))
        scope = tokens.get("scope", "")
        if not isinstance(scope, str):
            raise HostedOAuthError("Invalid scope response.")
        plan_enabled = PLAN_SCOPE in scope.split()
        access = tokens.get("access_token") or ""
        refresh = tokens.get("refresh_token") or ""
        if plan_enabled and (not isinstance(access, str) or not access):
            raise HostedOAuthError("Missing access token for plan sharing.")
        if not isinstance(refresh, str):
            raise HostedOAuthError("Invalid refresh token.")
        expires_in = int(tokens.get("expires_in", 3600))
        sub = str(claims["sub"])
        email = str(claims.get("email") or "")
        confirmed = bool(previously_confirmed_sub and secrets.compare_digest(previously_confirmed_sub, sub))
        return True, HostedOAuthSession(
            client_id=self.client_id,
            subject=sub,
            email=email,
            access_token=access,
            refresh_token=refresh,
            expires_at=time.time() + max(60, expires_in),
            plan_sharing_enabled=plan_enabled,
            confirmed=confirmed,
        )

    def read_session(
        self,
        access_cookie: str | None,
        refresh_cookie: str | None,
    ) -> HostedOAuthSession | None:
        if not self.available():
            return None
        acc = self.unseal("access", access_cookie)
        if not acc:
            return None
        if acc.get("cid") != self.client_id or not acc.get("sub"):
            return None
        ref = self.unseal("refresh", refresh_cookie)
        refresh_token = ""
        if ref and ref.get("cid") == self.client_id and ref.get("sub") == acc.get("sub"):
            refresh_token = str(ref.get("rt") or "")
        return HostedOAuthSession(
            client_id=str(acc["cid"]),
            subject=str(acc["sub"]),
            email=str(acc.get("email") or ""),
            access_token=str(acc.get("at") or ""),
            refresh_token=refresh_token,
            expires_at=float(acc.get("exp") or 0.0),
            plan_sharing_enabled=bool(acc.get("plan")),
            confirmed=bool(acc.get("conf")),
        )

    def seal_session(self, session: HostedOAuthSession) -> tuple[str, str]:
        """Return (sealed_access_cookie, sealed_refresh_cookie)."""
        acc_cookie = self.seal("access", {
            "cid": session.client_id,
            "sub": session.subject,
            "email": session.email,
            "at": session.access_token,
            "exp": int(session.expires_at),
            "plan": session.plan_sharing_enabled,
            "conf": session.confirmed,
        })
        ref_cookie = ""
        if session.refresh_token:
            ref_cookie = self.seal("refresh", {
                "cid": session.client_id,
                "sub": session.subject,
                "rt": session.refresh_token,
            })
        return acc_cookie, ref_cookie

    def ensure_fresh_access(
        self,
        session: HostedOAuthSession,
    ) -> tuple[HostedOAuthSession, bool, bool]:
        """Ensure session has a valid non-expiring access token.

        Returns (updated_session, cookies_changed, session_revoked).
        """
        if not session.plan_sharing_enabled:
            raise HostedOAuthError("ChatGPT plan sharing is not enabled.")
        if session.access_token and session.expires_at > time.time() + 60:
            return session, False, False
        if not session.refresh_token:
            raise HostedOAuthError("Refresh token unavailable.")
        token_url = self._endpoint("token_endpoint", DEFAULT_TOKEN_URL)
        try:
            tokens = self._http_json(token_url, {
                "grant_type": "refresh_token",
                "client_id": session.client_id,
                "refresh_token": session.refresh_token,
                "resource": RESOURCE,
            })
        except httpx.HTTPStatusError as exc:
            revoked = False
            if exc.response.status_code in (400, 401):
                try:
                    code = str((exc.response.json() or {}).get("error") or "").lower()
                except ValueError:
                    code = ""
                revoked = code in _UNUSABLE_REFRESH_ERRORS
            return session, False, revoked
        new_access = tokens.get("access_token")
        if not isinstance(new_access, str) or not new_access:
            raise HostedOAuthError("Refresh returned no access token.")
        new_refresh = tokens.get("refresh_token")
        if new_refresh is None:
            new_refresh = session.refresh_token
        elif not isinstance(new_refresh, str):
            raise HostedOAuthError("Invalid replacement refresh token.")
        scope = tokens.get("scope")
        plan_enabled = PLAN_SCOPE in scope.split() if isinstance(scope, str) else session.plan_sharing_enabled
        expires_in = int(tokens.get("expires_in", 3600))
        updated = HostedOAuthSession(
            client_id=session.client_id,
            subject=session.subject,
            email=session.email,
            access_token=new_access,
            refresh_token=new_refresh,
            expires_at=time.time() + max(60, expires_in),
            plan_sharing_enabled=plan_enabled,
            confirmed=session.confirmed,
        )
        return updated, True, False

    def revoke(self, session: HostedOAuthSession | None) -> str | None:
        """Best-effort revoke refresh token at OpenAI's revocation endpoint. Returns warning text on failure."""
        if not session or not session.refresh_token or not self.available():
            return None
        try:
            rev_url = self._endpoint("revocation_endpoint")
            self._http_json(rev_url, {
                "token": session.refresh_token,
                "token_type_hint": "refresh_token",
                "client_id": session.client_id,
            })
            return None
        except (httpx.HTTPError, KeyError, TypeError, ValueError, HostedOAuthError):
            return "Signed out here. Check your ChatGPT connection settings."

    @staticmethod
    def cookie_settings(*, max_age: int | None = None, samesite: str = "lax") -> dict[str, Any]:
        opts: dict[str, Any] = dict(path="/api", secure=True, httponly=True, samesite=samesite)
        if max_age is not None:
            opts["max_age"] = max_age
        return opts
