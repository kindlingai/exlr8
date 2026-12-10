"""Campfire (exlr8 quant) OpenAPI v1 HTTP client with strict origin & secret safety.

Implements https://campfire.kindlingai.dev/api/v1/openapi.json:
- Protocol version negotiation (`GET /api/config`, `X-Protocol-Version: 1`, `426` handling)
- Unauthenticated active job discovery (`GET /api/jobs`)
- Idempotent slot claiming (`POST /api/claims` with reused `request` token on 5xx retries)
- Origin-bound Hessian downloads (`hess/expert`, `hess/shared`) with routed/shared cache separation
  and Content-Disposition filename sanitization
- Direct through-site PUT (`claim.upload`) and presigned S3 PUT (`upload_url` -> PUT with zero
  Authorization/X-Protocol-Version -> `upload_done` with sha256)
- Safe claim release (`DELETE /api/claims/{job}/{layer}/{expert}`) on errors and SIGINT/SIGTERM
- Strict `0600` `--key-file` permission enforcement and zero secret leakage in logs/exceptions
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import secrets
import signal
import socket
import stat
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

PROTOCOL_VERSION = 1
_CONTENT_DISP_RE = re.compile(r'filename="([^"]+)"')
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class CampfireError(RuntimeError):
    """Base error for Campfire HTTP protocol failures (secrets always redacted)."""

    def __init__(self, message: str, *, status: int | None = None, body: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class ProtocolMismatchError(CampfireError):
    """Raised on HTTP 426 Upgrade Required or incompatible /api/config protocol_versions."""

    def __init__(
        self,
        message: str,
        *,
        supported_versions: tuple[int, ...] = (),
        status: int = 426,
        body: str | None = None,
    ) -> None:
        super().__init__(message, status=status, body=body)
        self.supported_versions = supported_versions


class NoOpenSlotsError(CampfireError):
    """Raised on HTTP 409 when Campfire reports no open eligible slots."""


class SecretKey:
    """In-memory API key container that never reveals its value in repr/str/logs."""

    __slots__ = ("_value",)

    def __init__(self, value: str) -> None:
        cleaned = value.strip()
        if not cleaned or any(ch in cleaned for ch in ("\r", "\n", "\x00")):
            raise ValueError("API key must be a non-empty single-line string")
        self._value = cleaned

    def bearer_header(self) -> str:
        return f"Bearer {self._value}"

    def redact(self, text: str) -> str:
        if not self._value:
            return text
        return text.replace(self._value, "<REDACTED>")

    def __repr__(self) -> str:
        return "SecretKey(<REDACTED>)"

    def __str__(self) -> str:
        return "<REDACTED>"


def load_key_file(path: str | Path) -> SecretKey:
    """Load Campfire API key from a regular file strictly enforcing 0600-class permissions.

    Refuses symlinks, non-regular files, and any group/other permission bits (mode & 0o077 != 0).
    """
    p = Path(path)
    try:
        st = os.lstat(p)
    except OSError as exc:
        raise PermissionError(f"cannot access key file {p}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise PermissionError(f"key file {p} must not be a symlink")
    if not stat.S_ISREG(st.st_mode):
        raise PermissionError(f"key file {p} must be a regular file")
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077:
        raise PermissionError(
            f"key file {p} has overly permissive mode {oct(mode)}; must have no group/other permissions (chmod 600)"
        )
    raw = p.read_text(encoding="utf-8")
    return SecretKey(raw)


def _effective_port(parsed: urllib.parse.SplitResult) -> int:
    if parsed.port is not None:
        return int(parsed.port)
    return 443 if parsed.scheme == "https" else 80


def _is_loopback_host(host: str) -> bool:
    return host.lower() in ("127.0.0.1", "localhost", "::1")


def validate_site_url(url: str, *, allow_loopback_http: bool = True) -> tuple[str, tuple[str, str, int]]:
    """Validate Campfire base URL and return (normalized_base_url, (scheme, host, port))."""
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.username or parsed.password:
        raise ValueError("site URL must not contain embedded credentials")
    if parsed.scheme == "https":
        if not host:
            raise ValueError(f"invalid site URL {url!r}")
    elif parsed.scheme == "http" and allow_loopback_http and _is_loopback_host(host):
        pass
    else:
        raise ValueError(f"Campfire --url must use https:// (http:// is allowed only for loopback tests): {url!r}")
    if parsed.query or parsed.fragment:
        raise ValueError("site base URL must not contain query or fragment")
    origin = (parsed.scheme, host, _effective_port(parsed))
    return url.rstrip("/"), origin


def ensure_same_origin(expected_origin: tuple[str, str, int], url: str, *, label: str) -> str:
    """Ensure a site-returned URL stays strictly on the configured Campfire origin."""
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.username or parsed.password:
        raise CampfireError(f"refused {label} URL containing embedded credentials")
    if parsed.scheme not in ("https", "http") or not host:
        raise CampfireError(f"refused invalid {label} URL")
    got_origin = (parsed.scheme, host, _effective_port(parsed))
    if got_origin != expected_origin:
        raise CampfireError(
            f"refused cross-origin {label} URL: expected origin {expected_origin}, got {got_origin}"
        )
    return url


def validate_external_upload_url(url: str, *, allow_loopback: bool = False) -> str:
    """Validate a presigned S3 upload URL against SSRF, link-local metadata IPs, and unsafe schemes."""
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if parsed.username or parsed.password:
        raise CampfireError("refused presigned upload URL containing embedded credentials")
    if parsed.scheme == "https":
        if not host:
            raise CampfireError("refused presigned upload URL with empty host")
    elif parsed.scheme == "http" and allow_loopback and _is_loopback_host(host):
        pass
    else:
        raise CampfireError(f"refused presigned upload URL with disallowed scheme {parsed.scheme!r}")

    def _check_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
        if ip.is_loopback:
            if not allow_loopback:
                raise CampfireError(f"refused presigned upload URL pointing to loopback address {ip}")
            return
        if ip.is_link_local or ip.is_private or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
            raise CampfireError(f"refused presigned upload URL pointing to non-public address {ip}")

    try:
        _check_ip(ipaddress.ip_address(host))
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, None)
        except OSError:
            infos = []
        for info in infos:
            _check_ip(ipaddress.ip_address(info[4][0]))
    return url


def validate_content_disposition_filename(header_val: str | None) -> str | None:
    """Validate Content-Disposition filename (OpenAPI spec: refuse any filename containing '/')."""
    if not header_val:
        return None
    m = _CONTENT_DISP_RE.search(header_val)
    if not m:
        return None
    fname = m.group(1)
    if "/" in fname or "\\" in fname or ".." in fname or "\x00" in fname or not _SAFE_FILENAME_RE.fullmatch(fname):
        raise CampfireError(f"refused unsafe Content-Disposition filename {fname!r}")
    return fname


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuses all HTTP redirects so Authorization/X-Protocol-Version can never leak."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"refused HTTP {code} redirect for security (origin binding)",
            headers,
            fp,
        )


def _parse_protocol_versions_header(val: str | None) -> tuple[int, ...]:
    if not val:
        return ()
    out: list[int] = []
    for part in val.split(","):
        part = part.strip()
        if part.isdigit():
            out.append(int(part))
    return tuple(out)


@dataclass(frozen=True)
class ClaimEncode:
    hessian_id: str
    widths: tuple[float, ...]
    shared_widths: tuple[float, ...]
    damping: float
    codebooks: dict[str, str]
    refine: tuple[int, ...]
    args: tuple[str, ...]


@dataclass(frozen=True)
class Claim:
    job: str
    job_version: int
    model: str
    weights_id: str | None
    layer: int
    expert: int
    shared: bool
    expires_at: int
    hessians: dict[str, str]
    upload: str
    upload_url: str | None
    upload_done: str | None
    encode: ClaimEncode

    @property
    def slot_key(self) -> tuple[str, int, int]:
        return (self.job, self.layer, self.expert)

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "Claim":
        enc = doc["encode"]
        return cls(
            job=str(doc["job"]),
            job_version=int(doc["job_version"]),
            model=str(doc["model"]),
            weights_id=doc.get("weights_id"),
            layer=int(doc["layer"]),
            expert=int(doc["expert"]),
            shared=bool(doc["shared"]),
            expires_at=int(doc["expires_at"]),
            hessians={str(k): str(v) for k, v in doc["hessians"].items()},
            upload=str(doc["upload"]),
            upload_url=str(doc["upload_url"]) if doc.get("upload_url") else None,
            upload_done=str(doc["upload_done"]) if doc.get("upload_done") else None,
            encode=ClaimEncode(
                hessian_id=str(enc["hessian_id"]),
                widths=tuple(int(w) if float(w).is_integer() else float(w) for w in enc["widths"]),
                shared_widths=tuple(int(w) if float(w).is_integer() else float(w) for w in enc["shared_widths"]),
                damping=float(enc["damping"]),
                codebooks={str(k): str(v) for k, v in enc["codebooks"].items()},
                refine=tuple(int(r) for r in enc.get("refine", ())),
                args=tuple(str(a) for a in enc.get("args", ())),
            ),
        )


class ClaimGuard:
    """Thread-safe registry of active claims with SIGINT/SIGTERM automatic release."""

    def __init__(self, client: "CampfireClient") -> None:
        self._client = client
        self._lock = threading.RLock()
        self._active: dict[tuple[str, int, int], Claim] = {}
        self.stop_event = threading.Event()
        self.signal_received: int | None = None
        self._prev_handlers: dict[int, Any] = {}

    def register(self, claim: Claim) -> None:
        with self._lock:
            self._active[claim.slot_key] = claim

    def unregister(self, claim: Claim) -> None:
        with self._lock:
            self._active.pop(claim.slot_key, None)

    def active_claims(self) -> list[Claim]:
        with self._lock:
            return list(self._active.values())

    def release_all_active(self) -> int:
        released = 0
        for claim in self.active_claims():
            try:
                self._client.release_claim(claim.job, claim.layer, claim.expert)
                released += 1
            except Exception:
                pass
            finally:
                self.unregister(claim)
        return released

    def _on_signal(self, signum: int, _frame: Any) -> None:
        # Never perform network I/O or acquire non-reentrant locks inside a signal handler;
        # unwind via KeyboardInterrupt so the caller's finally block releases all active claims safely.
        self.signal_received = signum
        self.stop_event.set()
        raise KeyboardInterrupt(f"received signal {signum}")

    def install_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._prev_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, self._on_signal)

    def restore_signal_handlers(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        for sig, prev in self._prev_handlers.items():
            signal.signal(sig, prev)
        self._prev_handlers.clear()


class CampfireClient:
    """Strict protocol v1 HTTP client for Campfire coordination sites."""

    def __init__(
        self,
        base_url: str,
        key: SecretKey | None = None,
        *,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff: float = 1.0,
        allow_loopback_external: bool = False,
    ) -> None:
        self.base_url, self.origin = validate_site_url(base_url, allow_loopback_http=True)
        self._key = key
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff = retry_backoff
        self._allow_loopback_external = allow_loopback_external or _is_loopback_host(self.origin[1])
        self._opener = urllib.request.build_opener(_NoRedirectHandler())

    def _redact(self, text: str) -> str:
        return self._key.redact(text) if self._key is not None else text

    def _resolve_site_url(self, url_or_path: str, *, label: str) -> str:
        if url_or_path.startswith("/") and not url_or_path.startswith("//"):
            candidate = f"{self.base_url}{url_or_path}"
        else:
            candidate = url_or_path
        return ensure_same_origin(self.origin, candidate, label=label)

    def _site_request(
        self,
        method: str,
        url_or_path: str,
        *,
        auth: bool = False,
        json_body: Mapping[str, Any] | None = None,
        raw_body: bytes | None = None,
        extra_headers: Mapping[str, str] | None = None,
        retry_on_5xx: bool = False,
    ) -> tuple[int, dict[str, str], bytes]:
        if url_or_path.startswith("/") and not url_or_path.startswith("//"):
            url = f"{self.base_url}{url_or_path}"
        else:
            url = ensure_same_origin(self.origin, url_or_path, label="site")

        body: bytes | None = raw_body
        headers: dict[str, str] = {
            "User-Agent": "exlr8-rocm-worker/0.1.0",
            "X-Protocol-Version": str(PROTOCOL_VERSION),
        }
        if json_body is not None:
            body = json.dumps(json_body, separators=(",", ":")).encode("utf-8")
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        elif body is not None:
            headers["Content-Length"] = str(len(body))
        if extra_headers:
            headers.update(extra_headers)
        if auth:
            if self._key is None:
                raise CampfireError("authenticated Campfire request requires --key-file")
            headers["Authorization"] = self._key.bearer_header()

        attempts = (self._max_retries + 1) if retry_on_5xx else 1
        last_err: Exception | None = None
        for attempt in range(attempts):
            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with self._opener.open(req, timeout=self._timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    return status, resp_headers, resp.read()
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
                err_raw = exc.read()
                err_text = self._redact(err_raw.decode("utf-8", errors="replace"))
                err_msg = err_text
                try:
                    parsed_err = json.loads(err_text)
                    if isinstance(parsed_err, dict) and isinstance(parsed_err.get("error"), str):
                        err_msg = self._redact(parsed_err["error"])
                except json.JSONDecodeError:
                    pass

                if status == 426:
                    versions = _parse_protocol_versions_header(resp_headers.get("x-protocol-versions"))
                    raise ProtocolMismatchError(
                        f"HTTP 426 Upgrade Required: {err_msg} (supported protocol versions: {versions or 'unknown'})",
                        supported_versions=versions,
                        status=426,
                        body=err_text,
                    ) from None
                if status == 409 and err_msg.lower().startswith("no open slots"):
                    raise NoOpenSlotsError(f"HTTP 409: {err_msg}", status=409, body=err_text) from None
                if retry_on_5xx and status >= 500 and attempt + 1 < attempts:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    last_err = CampfireError(f"HTTP {status}: {err_msg}", status=status, body=err_text)
                    continue
                raise CampfireError(f"HTTP {status} on {method} {urllib.parse.urlsplit(url).path}: {err_msg}", status=status, body=err_text) from None
            except urllib.error.URLError as exc:
                msg = self._redact(str(exc.reason))
                if retry_on_5xx and attempt + 1 < attempts:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    last_err = CampfireError(f"network error: {msg}")
                    continue
                raise CampfireError(f"network error on {method} {urllib.parse.urlsplit(url).path}: {msg}") from None

        assert last_err is not None
        raise last_err

    def get_config(self) -> dict[str, Any]:
        """GET /api/config and verify protocol version 1 compatibility."""
        _, _, raw = self._site_request("GET", "/api/config", auth=False, retry_on_5xx=True)
        doc = json.loads(raw.decode("utf-8"))
        versions = tuple(int(v) for v in doc.get("protocol_versions", ()))
        if PROTOCOL_VERSION not in versions:
            raise ProtocolMismatchError(
                f"Campfire site does not support protocol version {PROTOCOL_VERSION}; supports {versions}",
                supported_versions=versions,
                status=426,
            )
        return doc

    def list_jobs(self) -> list[dict[str, Any]]:
        """Unauthenticated GET /api/jobs for active job discovery."""
        _, _, raw = self._site_request("GET", "/api/jobs", auth=False, retry_on_5xx=True)
        return list(json.loads(raw.decode("utf-8")))

    def list_claims(self) -> list[Claim]:
        """Authenticated GET /api/claims listing caller's active unexpired claims."""
        _, _, raw = self._site_request("GET", "/api/claims", auth=True, retry_on_5xx=True)
        return [Claim.from_dict(c) for c in json.loads(raw.decode("utf-8"))]

    def create_claim(
        self,
        *,
        encoder: str,
        encoding: int = 2,
        codebooks: Sequence[str] | None = None,
        job_version: int = 6,
        job: str | None = None,
        weights: Sequence[str] | None = None,
        cached: Mapping[str, Sequence[int]] | None = None,
        layer: int | None = None,
        expert: int | None = None,
        count: int | None = None,
        request_id: str | None = None,
    ) -> list[Claim]:
        """POST /api/claims with fresh idempotency request token reused on 5xx retries."""
        req_token = request_id or secrets.token_urlsafe(18)
        payload: dict[str, Any] = {
            "encoder": encoder,
            "encoding": int(encoding),
            "job_version": int(job_version),
            "request": req_token,
        }
        if codebooks is not None:
            payload["codebooks"] = list(codebooks)
        if job is not None:
            payload["job"] = job
        elif weights:
            payload["weights"] = list(weights)
        if cached:
            payload["cached"] = {k: list(v) for k, v in cached.items()}
        if layer is not None:
            payload["layer"] = int(layer)
        if expert is not None:
            payload["expert"] = int(expert)
        if count is not None:
            payload["count"] = int(count)

        _, _, raw = self._site_request("POST", "/api/claims", auth=True, json_body=payload, retry_on_5xx=True)
        doc = json.loads(raw.decode("utf-8"))
        if count is not None:
            return [Claim.from_dict(c) for c in doc["claims"]]
        return [Claim.from_dict(doc)]

    def release_claim(self, job: str, layer: int, expert: int) -> dict[str, Any]:
        """DELETE /api/claims/{job}/{layer}/{expert}."""
        path = f"/api/claims/{urllib.parse.quote(job, safe='')}/{int(layer)}/{int(expert)}"
        _, _, raw = self._site_request("DELETE", path, auth=True, retry_on_5xx=False)
        return dict(json.loads(raw.decode("utf-8")))

    def release_all_claims(self, *, job: str | None = None) -> dict[str, Any]:
        """DELETE /api/claims[?job=J]."""
        path = "/api/claims"
        if job is not None:
            path += "?" + urllib.parse.urlencode({"job": job})
        _, _, raw = self._site_request("DELETE", path, auth=True, retry_on_5xx=False)
        return dict(json.loads(raw.decode("utf-8")))

    def download_hessians(
        self,
        claim: Claim,
        *,
        hess_cache_dir: str | Path | None = None,
    ) -> tuple[bytes | None, bytes]:
        """Fetch (expert_hess_bytes_or_None, shared_hess_bytes) with origin checks and safe caching.

        Per OpenAPI spec: routed `hess/shared` (mlp_in only) is safe to cache per
        `(job, hessian_id, layer)`, whereas shared-slot `hess/shared` (which also includes
        `shared_down_in`) MUST NOT share a cache entry with routed slots.
        """
        shared_url = self._resolve_site_url(claim.hessians["shared"], label="hessians.shared")
        shared_bytes: bytes | None = None

        cache_path: Path | None = None
        if hess_cache_dir is not None and not claim.shared:
            cdir = Path(hess_cache_dir).resolve()
            cdir.mkdir(parents=True, exist_ok=True)
            safe_key = hashlib.sha256(
                f"routed:{claim.job}:{claim.encode.hessian_id}:{claim.layer}".encode("utf-8")
            ).hexdigest()[:24]
            cache_path = cdir / f"hess-{claim.layer:03d}-routed-shared-{safe_key}.safetensors"
            if cache_path.is_file():
                shared_bytes = cache_path.read_bytes()

        if shared_bytes is None:
            _, hdrs, shared_bytes = self._site_request("GET", shared_url, auth=True, retry_on_5xx=True)
            validate_content_disposition_filename(hdrs.get("content-disposition"))
            if cache_path is not None:
                tmp = cache_path.with_suffix(".tmp")
                tmp.write_bytes(shared_bytes)
                tmp.replace(cache_path)

        expert_bytes: bytes | None = None
        if not claim.shared:
            if "expert" not in claim.hessians:
                raise CampfireError("routed claim missing hessians.expert URL")
            exp_url = self._resolve_site_url(claim.hessians["expert"], label="hessians.expert")
            _, hdrs, expert_bytes = self._site_request("GET", exp_url, auth=True, retry_on_5xx=True)
            validate_content_disposition_filename(hdrs.get("content-disposition"))

        return expert_bytes, shared_bytes

    def upload_piece(self, claim: Claim, piece_bytes: bytes) -> dict[str, Any]:
        """Upload serialized exlr8-v2-job piece via presigned S3 PUT or direct site PUT."""
        size = len(piece_bytes)
        if size <= 8:
            raise ValueError(f"piece size {size} is too small")
        sha256_hex = hashlib.sha256(piece_bytes).hexdigest()

        if claim.upload_url and claim.upload_done:
            # Presigned S3 upload flow (OpenAPI v1):
            # 1. POST claim.upload_url (site origin, authenticated)
            url_ep = self._resolve_site_url(claim.upload_url, label="upload_url")
            done_ep = self._resolve_site_url(claim.upload_done, label="upload_done")
            _, _, raw_presign = self._site_request(
                "POST", url_ep, auth=True, json_body={"size": size}, retry_on_5xx=True
            )
            presign = json.loads(raw_presign.decode("utf-8"))
            if presign.get("method") != "PUT":
                raise CampfireError(f"unexpected presigned upload method {presign.get('method')!r}")
            put_url = validate_external_upload_url(
                str(presign["url"]), allow_loopback=self._allow_loopback_external
            )
            put_headers_raw = presign.get("headers") or {}
            if str(put_headers_raw.get("Content-Length")) != str(size):
                raise CampfireError("presigned upload Content-Length header does not match piece size")

            # 2. PUT to presigned S3 URL: STRICTLY NO Authorization and NO X-Protocol-Version!
            put_headers = {"Content-Length": str(size)}
            req = urllib.request.Request(put_url, data=piece_bytes, headers=put_headers, method="PUT")
            try:
                with self._opener.open(req, timeout=self._timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    if status not in (200, 201, 204):
                        raise CampfireError(f"presigned S3 PUT returned unexpected status {status}", status=status)
            except urllib.error.HTTPError as exc:
                err_text = self._redact(exc.read().decode("utf-8", errors="replace"))
                raise CampfireError(f"presigned S3 PUT failed with HTTP {exc.code}: {err_text}", status=int(exc.code)) from None
            except urllib.error.URLError as exc:
                raise CampfireError(f"presigned S3 PUT network error: {self._redact(str(exc.reason))}") from None

            # 3. POST claim.upload_done (site origin, authenticated) with sha256
            _, _, raw_done = self._site_request(
                "POST", done_ep, auth=True, json_body={"sha256": sha256_hex}, retry_on_5xx=True
            )
            return dict(json.loads(raw_done.decode("utf-8")))

        # Direct through-site PUT upload (OpenAPI v1)
        direct_url = self._resolve_site_url(claim.upload, label="upload")
        _, _, raw_reply = self._site_request(
            "PUT",
            direct_url,
            auth=True,
            raw_body=piece_bytes,
            extra_headers={"Content-Type": "application/octet-stream"},
            retry_on_5xx=True,
        )
        return dict(json.loads(raw_reply.decode("utf-8")))
