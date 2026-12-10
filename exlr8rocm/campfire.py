"""Campfire (exlr8 quant) OpenAPI v1 HTTP client with strict origin & secret safety.

Implements https://campfire.kindlingai.dev/api/v1/openapi.json:
- Protocol version negotiation (`GET /api/config`, `X-Protocol-Version: 1`, `426` handling)
- Unauthenticated active job discovery (`GET /api/jobs`)
- Idempotent slot claiming (`POST /api/claims` with reused `request` token on 5xx/transport retries)
- Origin-bound Hessian downloads (`hess/expert`, `hess/shared`) with routed/shared cache separation,
  atomic mkstemp cache writes, and Content-Disposition filename sanitization
- Direct through-site PUT (`claim.upload`) and presigned S3 PUT (`upload_url` -> raw `http.client`
  PUT sending ONLY `Content-Length` -> `upload_done` with sha256)
- Safe claim release (`DELETE /api/claims/{job}/{layer}/{expert}`) with 5xx retries (<=5s timeout),
  tracked-state preservation on transient failures, and double-signal-safe `ClaimGuard` cleanup
- Strict `O_NOFOLLOW` + `fstat` (`st_uid == geteuid()`, `mode & 0o077 == 0`) `--key-file` enforcement
  and zero secret leakage in logs/exceptions
"""
from __future__ import annotations

import contextlib
import hashlib
import http.client
import ipaddress
import json
import logging
import os
import re
import secrets
import signal
import socket
import ssl
import stat
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

LOG = logging.getLogger("exlr8rocm")

PROTOCOL_VERSION = 1
_CONTENT_DISP_RE = re.compile(r'filename="([^"]+)"')
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_KEY_VALUE_RE = re.compile(r"^[\x21-\x7e]+$")
_S3_CODE_RE = re.compile(r"<Code>\s*([^<]{1,128})\s*</Code>")
_CTRL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_CGNAT_NET = ipaddress.IPv4Network("100.64.0.0/10")
_MAX_KEY_FILE_BYTES = 4096
_MAX_DELETE_TIMEOUT_SEC = 5.0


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
        if not cleaned or not _KEY_VALUE_RE.fullmatch(cleaned):
            raise ValueError("API key must be a non-empty printable ASCII token (^[\\x21-\\x7e]+$)")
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


def atomic_write_bytes(dst: Path, data: bytes) -> None:
    """Atomically write bytes to `dst` via mkstemp(dir=dst.parent) + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(data)
        os.replace(tmp_name, dst)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_key_file(path: str | Path) -> SecretKey:
    """Load Campfire API key via O_RDONLY|O_NOFOLLOW + fstat enforcing ownership and 0600-class mode.

    Refuses symlinks, non-regular files, owner uid != effective uid, group/other permission bits,
    and non-ASCII or whitespace-containing keys.
    """
    p = Path(path)
    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        fd = os.open(p, flags)
    except OSError as exc:
        raise PermissionError(f"cannot securely open key file {p}: {exc}") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise PermissionError(f"key file {p} must be a regular file")
        if hasattr(os, "geteuid") and st.st_uid != os.geteuid():
            raise PermissionError(f"key file {p} owner uid {st.st_uid} != effective uid {os.geteuid()}")
        mode = stat.S_IMODE(st.st_mode)
        if mode & 0o077:
            raise PermissionError(
                f"key file {p} has overly permissive mode {oct(mode)}; must have no group/other permissions (chmod 600)"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            raw_bytes = f.read(_MAX_KEY_FILE_BYTES + 1)
        if len(raw_bytes) > _MAX_KEY_FILE_BYTES:
            raise ValueError(f"key file {p} exceeds maximum allowed key size ({_MAX_KEY_FILE_BYTES} bytes)")
        try:
            raw_text = raw_bytes.decode("ascii")
        except UnicodeDecodeError as exc:
            raise ValueError(f"key file {p} must contain printable ASCII only") from exc
        return SecretKey(raw_text)
    finally:
        if fd >= 0:
            os.close(fd)


def _effective_port(parsed: urllib.parse.SplitResult) -> int:
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid URL port: {exc}") from exc
    if port is not None:
        return int(port)
    return 443 if parsed.scheme == "https" else 80


def _has_ctrl_or_space(url: str) -> bool:
    return any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in url)


def _is_loopback_host(host: str) -> bool:
    return host.lower() in ("127.0.0.1", "localhost", "::1")


def validate_site_url(url: str, *, allow_loopback_http: bool = True) -> tuple[str, tuple[str, str, int]]:
    """Validate Campfire base URL and return (normalized_base_url, (scheme, host, port))."""
    if _has_ctrl_or_space(url):
        raise ValueError("site URL must not contain control characters or whitespace")
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if "@" in parsed.netloc or parsed.username or parsed.password:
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
    if _has_ctrl_or_space(url):
        raise CampfireError(f"refused {label} URL containing control characters or whitespace")
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if "@" in parsed.netloc or parsed.username or parsed.password:
        raise CampfireError(f"refused {label} URL containing embedded credentials")
    if parsed.scheme not in ("https", "http") or not host:
        raise CampfireError(f"refused invalid {label} URL")
    try:
        got_origin = (parsed.scheme, host, _effective_port(parsed))
    except ValueError as exc:
        raise CampfireError(f"refused {label} URL with invalid port") from exc
    if got_origin != expected_origin:
        raise CampfireError(
            f"refused cross-origin {label} URL: expected origin {expected_origin}, got {got_origin}"
        )
    return url


def validate_safe_remote_url(
    url: str,
    *,
    allow_loopback: bool = False,
    label: str = "external",
) -> str:
    """Shared SSRF URL validator used for presigned uploads and remote HF endpoints/redirects.

    - Enforces https:// (or http:// strictly for loopback hosts when allow_loopback=True).
    - Refuses embedded credentials, control characters/whitespace, and invalid ports.
    - Unwraps IPv6 ipv4_mapped addresses (e.g. ::ffff:127.0.0.1, ::ffff:100.64.0.1).
    - Requires every resolved IP to be globally routable (ip.is_global; blocks RFC1918, ULA,
      CGNAT 100.64.0.0/10, loopback, link-local, multicast, unspecified, reserved).
    - Fails closed on DNS resolution errors or empty DNS responses.
    """
    if _has_ctrl_or_space(url):
        raise CampfireError(f"refused {label} URL containing control characters or whitespace")
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if "@" in parsed.netloc or parsed.username or parsed.password:
        raise CampfireError(f"refused {label} URL containing embedded credentials")
    if not host:
        raise CampfireError(f"refused {label} URL with empty host")
    try:
        _effective_port(parsed)
    except ValueError as exc:
        raise CampfireError(f"refused {label} URL with invalid port") from exc
    if parsed.scheme == "https":
        pass
    elif parsed.scheme == "http" and allow_loopback and _is_loopback_host(host):
        pass
    else:
        raise CampfireError(f"refused {label} URL with disallowed scheme {parsed.scheme!r}")

    def _check_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.is_loopback:
            if not allow_loopback:
                raise CampfireError(f"refused {label} URL pointing to loopback address {ip}")
            return
        if (
            not ip.is_global
            or ip.is_private
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_unspecified
            or ip.is_reserved
            or (isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET)
        ):
            raise CampfireError(f"refused {label} URL pointing to non-global address {ip}")

    bare_host = host.split("%", 1)[0]
    try:
        parsed_ip = ipaddress.ip_address(bare_host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(bare_host, None)
        except OSError as exc:
            raise CampfireError(f"refused {label} URL: DNS resolution failed for {host!r}: {exc}") from None
        if not infos:
            raise CampfireError(f"refused {label} URL: DNS resolution returned no addresses for {host!r}")
        for info in infos:
            addr_str = str(info[4][0]).split("%", 1)[0]
            _check_ip(ipaddress.ip_address(addr_str))
    else:
        _check_ip(parsed_ip)
    return url


def validate_external_upload_url(url: str, *, allow_loopback: bool = False) -> str:
    """Validate a presigned S3 upload URL against SSRF, CGNAT/RFC1918/ULA, link-local, and unsafe schemes."""
    return validate_safe_remote_url(url, allow_loopback=allow_loopback, label="presigned upload")


def validate_content_disposition_filename(header_val: str | None) -> str | None:
    """Validate Content-Disposition filename (OpenAPI spec: refuse any filename containing '/')."""
    if not header_val:
        return None
    m = _CONTENT_DISP_RE.search(header_val)
    if not m:
        return None
    fname = m.group(1)
    if (
        "/" in fname
        or "\\" in fname
        or ".." in fname
        or "\x00" in fname
        or fname in (".", "..")
        or not _SAFE_FILENAME_RE.fullmatch(fname)
    ):
        raise CampfireError(f"refused unsafe Content-Disposition filename {fname!r}")
    return fname


def _sanitize_s3_error(status: int, raw_body: bytes) -> str:
    """Format a safe S3 PUT failure summary containing only HTTP status and sanitized <Code>."""
    snippet = raw_body[:4096].decode("utf-8", errors="replace")
    m = _S3_CODE_RE.search(snippet)
    if m:
        code = _CTRL_CHARS_RE.sub(" ", m.group(1)).strip()[:64]
        if code:
            return f"HTTP {status} (S3 Code={code})"
    return f"HTTP {status}"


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
    """Thread-safe registry of active claims and pending claim tokens with signal-safe release."""

    def __init__(self, client: "CampfireClient") -> None:
        self._client = client
        self._lock = threading.RLock()
        self._active: dict[tuple[str, int, int], Claim] = {}
        self._pending_requests: set[str] = set()
        self.stop_event = threading.Event()
        self.signal_received: int | None = None
        self._prev_handlers: dict[int, Any] = {}
        self._defer_depth = 0
        self._deferred_signal: int | None = None
        self._cleaning_up = False

    def register(self, claim: Claim) -> None:
        with self._lock:
            self._active[claim.slot_key] = claim

    def unregister(self, claim: Claim) -> None:
        with self._lock:
            self._active.pop(claim.slot_key, None)

    def register_pending_request(self, token: str) -> None:
        with self._lock:
            self._pending_requests.add(token)

    def clear_pending_request(self, token: str) -> None:
        with self._lock:
            self._pending_requests.discard(token)

    def pending_requests(self) -> list[str]:
        with self._lock:
            return sorted(self._pending_requests)

    def active_claims(self) -> list[Claim]:
        with self._lock:
            return list(self._active.values())

    @contextlib.contextmanager
    def defer_signals(self) -> Iterator[None]:
        """Defer raising KeyboardInterrupt across atomic claim create+register sequences."""
        self._defer_depth += 1
        try:
            yield
        finally:
            self._defer_depth -= 1
            if self._defer_depth == 0 and self._deferred_signal is not None and not self._cleaning_up:
                sig = self._deferred_signal
                self._deferred_signal = None
                raise KeyboardInterrupt(f"received deferred signal {sig}")

    def release_all_active(self) -> int:
        """Release all tracked active claims with per-claim BaseException isolation.

        Once cleanup starts, incoming signals are only recorded and never abort releasing
        the remaining claims. Claims whose DELETE fails transiently (e.g. HTTP 503 / timeout)
        are kept in tracked state rather than silently dropped.
        """
        self._cleaning_up = True
        released = 0
        try:
            pending = self.pending_requests()
            if pending:
                LOG.warning(
                    "cleanup started with %d unresolved in-flight claim request token(s): %s",
                    len(pending),
                    ",".join(pending),
                )
            for claim in self.active_claims():
                try:
                    self._client.release_claim(claim.job, claim.layer, claim.expert, timeout=_MAX_DELETE_TIMEOUT_SEC)
                    self.unregister(claim)
                    released += 1
                except CampfireError as exc:
                    if exc.status in (404, 410):
                        LOG.info(
                            "claim %s/%d/%d already absent on server (HTTP %d); removing from tracked state",
                            claim.job,
                            claim.layer,
                            claim.expert,
                            exc.status,
                        )
                        self.unregister(claim)
                    else:
                        LOG.warning(
                            "failed to release claim %s/%d/%d (kept tracked): %s",
                            claim.job,
                            claim.layer,
                            claim.expert,
                            self._client._redact(str(exc)),
                        )
                except BaseException as exc:
                    LOG.warning(
                        "interrupted while releasing claim %s/%d/%d (kept tracked): %s",
                        claim.job,
                        claim.layer,
                        claim.expert,
                        self._client._redact(str(exc)),
                    )
        finally:
            self._cleaning_up = False
        return released

    def _on_signal(self, signum: int, _frame: Any) -> None:
        # Never perform network I/O or acquire locks inside a signal handler.
        self.signal_received = signum
        self.stop_event.set()
        if self._cleaning_up:
            # Once cleanup starts, only record the signal; never abort releasing the rest of the batch.
            return
        if self._defer_depth > 0:
            self._deferred_signal = signum
            return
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
        timeout: float | None = None,
        deadline: float | None = None,
        retry_backoff: float | None = None,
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

        base_timeout = self._timeout if timeout is None else float(timeout)
        backoff_base = self._retry_backoff if retry_backoff is None else float(retry_backoff)
        attempts = (self._max_retries + 1) if retry_on_5xx else 1
        url_path = urllib.parse.urlsplit(url).path
        last_err: CampfireError | None = None

        for attempt in range(attempts):
            req_timeout = base_timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                req_timeout = min(req_timeout, remaining)

            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with self._opener.open(req, timeout=req_timeout) as resp:
                    status = int(getattr(resp, "status", 200))
                    resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                    return status, resp_headers, resp.read()
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                resp_headers = {k.lower(): v for k, v in exc.headers.items()} if exc.headers else {}
                try:
                    err_raw = exc.read()
                except (TimeoutError, ConnectionError, http.client.HTTPException, OSError):
                    err_raw = b""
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

                err_obj = CampfireError(
                    f"HTTP {status} on {method} {url_path}: {err_msg}",
                    status=status,
                    body=err_text,
                )
                if retry_on_5xx and status >= 500 and attempt + 1 < attempts:
                    delay = backoff_base * (2 ** attempt)
                    if deadline is not None and (time.monotonic() + delay) >= deadline:
                        last_err = err_obj
                        break
                    time.sleep(delay)
                    last_err = err_obj
                    continue
                raise err_obj from None
            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                http.client.HTTPException,
                OSError,
            ) as exc:
                raw_msg = str(exc.reason) if isinstance(exc, urllib.error.URLError) else f"{type(exc).__name__}: {exc}"
                msg = self._redact(raw_msg)
                err_obj = CampfireError(f"network error on {method} {url_path}: {msg}")
                if retry_on_5xx and attempt + 1 < attempts:
                    delay = backoff_base * (2 ** attempt)
                    if deadline is not None and (time.monotonic() + delay) >= deadline:
                        last_err = err_obj
                        break
                    time.sleep(delay)
                    last_err = err_obj
                    continue
                raise err_obj from None

        if last_err is not None:
            raise last_err
        raise CampfireError(f"request deadline exceeded on {method} {url_path}")

    def _presigned_s3_put(self, put_url: str, piece_bytes: bytes) -> None:
        """PUT piece bytes directly via http.client sending ONLY Content-Length (zero User-Agent/Content-Type)."""
        parsed = urllib.parse.urlsplit(put_url)
        host = parsed.hostname
        if not host:
            raise CampfireError("presigned S3 PUT URL missing host")
        port = _effective_port(parsed)
        target_path = parsed.path or "/"
        if parsed.query:
            target_path = f"{target_path}?{parsed.query}"
        size = len(piece_bytes)

        attempts = self._max_retries + 1
        last_err: CampfireError | None = None
        for attempt in range(attempts):
            conn: http.client.HTTPConnection | None = None
            try:
                if parsed.scheme == "https":
                    conn = http.client.HTTPSConnection(
                        host,
                        port=port,
                        timeout=self._timeout,
                        context=ssl.create_default_context(),
                    )
                else:
                    conn = http.client.HTTPConnection(host, port=port, timeout=self._timeout)
                # skip_accept_encoding=True + explicit Content-Length only:
                # zero User-Agent, zero Content-Type, zero Authorization, zero X-Protocol-Version.
                conn.putrequest("PUT", target_path, skip_accept_encoding=True)
                conn.putheader("Content-Length", str(size))
                conn.endheaders(message_body=piece_bytes)
                resp = conn.getresponse()
                status = int(resp.status)
                raw_body = resp.read(4096)
                if status in (200, 201, 204):
                    return
                summary = self._redact(_sanitize_s3_error(status, raw_body))
                err_obj = CampfireError(f"presigned S3 PUT failed: {summary}", status=status)
                if (status >= 500 or status in (408, 429)) and attempt + 1 < attempts:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    last_err = err_obj
                    continue
                raise err_obj
            except CampfireError:
                raise
            except (TimeoutError, ConnectionError, http.client.HTTPException, OSError) as exc:
                raw_msg = re.sub(r"\?[^\s'\"\\)]*", "?<redacted>", f"{type(exc).__name__}: {exc}")
                msg = self._redact(_CTRL_CHARS_RE.sub(" ", raw_msg).strip()[:256])
                err_obj = CampfireError(f"presigned S3 PUT transport error: {msg}")
                if attempt + 1 < attempts:
                    time.sleep(self._retry_backoff * (2 ** attempt))
                    last_err = err_obj
                    continue
                raise err_obj from None
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass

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
        """POST /api/claims with fresh idempotency request token reused on 5xx/transport retries."""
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

    def release_claim(
        self,
        job: str,
        layer: int,
        expert: int,
        *,
        timeout: float = _MAX_DELETE_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        """DELETE /api/claims/{job}/{layer}/{expert} with 5xx retries within <=5s total budget."""
        path = f"/api/claims/{urllib.parse.quote(job, safe='')}/{int(layer)}/{int(expert)}"
        eff_timeout = min(max(0.1, float(timeout)), _MAX_DELETE_TIMEOUT_SEC)
        deadline = time.monotonic() + eff_timeout
        _, _, raw = self._site_request(
            "DELETE",
            path,
            auth=True,
            retry_on_5xx=True,
            timeout=eff_timeout,
            deadline=deadline,
            retry_backoff=min(self._retry_backoff, 0.25),
        )
        return dict(json.loads(raw.decode("utf-8")))

    def release_all_claims(
        self,
        *,
        job: str | None = None,
        timeout: float = _MAX_DELETE_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        """DELETE /api/claims[?job=J] with 5xx retries within <=5s total budget."""
        path = "/api/claims"
        if job is not None:
            path += "?" + urllib.parse.urlencode({"job": job})
        eff_timeout = min(max(0.1, float(timeout)), _MAX_DELETE_TIMEOUT_SEC)
        deadline = time.monotonic() + eff_timeout
        _, _, raw = self._site_request(
            "DELETE",
            path,
            auth=True,
            retry_on_5xx=True,
            timeout=eff_timeout,
            deadline=deadline,
            retry_backoff=min(self._retry_backoff, 0.25),
        )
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
                atomic_write_bytes(cache_path, shared_bytes)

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

            # 2. PUT to presigned S3 URL via raw http.client (ONLY Content-Length).
            self._presigned_s3_put(put_url, piece_bytes)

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
