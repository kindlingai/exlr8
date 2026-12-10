"""Source checkpoint weight loaders for EXLR8 Campfire workers.

Supports:
- Local BF16/FP16/FP32 sharded checkpoints (`--bf16 <dir>`) using direct safetensors byte seeks.
- Remote Hugging Face Hub checkpoints (`--hf-cache <dir>`) using HTTP byte-range requests
  so only the claimed expert's tensors are ever downloaded.

Both modes verify `weights_id = sha256(config.json || model.safetensors.index.json)` (HESSIAN.md).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Protocol

import numpy as np

from .campfire import CampfireError, atomic_write_bytes, validate_safe_remote_url
from .safetensors_io import (
    MAX_CHECKPOINT_HEADER_BYTES,
    decode_tensor_bytes,
    read_safetensors_header_file,
    read_tensor_slice_file,
    tensor_nbytes,
)

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
# Reject dot-only segments (".", "..") and ".." anywhere in HF repo id.
_HF_REPO_RE = re.compile(r"^(?!\.+(/|$))(?!.*\.\.)[A-Za-z0-9._-]+/(?!\.+$)[A-Za-z0-9._-]+$")
_HF_REV_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")


def compute_weights_id_bytes(config_bytes: bytes, index_bytes: bytes) -> str:
    """Compute canonical weights_id = hex(sha256(config.json || model.safetensors.index.json))."""
    h = hashlib.sha256()
    h.update(config_bytes)
    h.update(index_bytes)
    return h.hexdigest()


def compute_weights_id(model_dir: str | Path) -> str:
    """Compute HESSIAN.md weights_id from a local checkpoint root directory."""
    root = Path(model_dir)
    return compute_weights_id_bytes(
        (root / "config.json").read_bytes(),
        (root / "model.safetensors.index.json").read_bytes(),
    )


def _safe_shard_name(name: str) -> str:
    if not name or name in (".", "..") or "/" in name or "\\" in name or ".." in name or "\x00" in name:
        raise ValueError(f"unsafe shard filename {name!r}")
    if not _SAFE_SEGMENT_RE.fullmatch(name):
        raise ValueError(f"unexpected shard filename characters in {name!r}")
    return name


def _candidate_tensor_names(
    layer: int,
    expert: int,
    shared: bool,
    proj: str,
    *,
    expert_names: Mapping[str, str] | None = None,
    tensor_prefix: str | None = None,
) -> list[str]:
    """Build ordered candidate HF tensor names for (layer, expert, shared, proj)."""
    candidates: list[str] = []
    if expert_names:
        key = f"shared.{proj}" if shared else proj
        tmpl = expert_names.get(key)
        if tmpl:
            pfx = tensor_prefix if tensor_prefix is not None else "model.layers."
            base = tmpl.format(e=expert)
            candidates.append(f"{pfx}{layer}.{base}.weight")

    ds_map = {"gate": "w1", "up": "w3", "down": "w2"}
    w_name = ds_map[proj]
    if shared:
        candidates.extend(
            [
                f"model.layers.{layer}.mlp.shared_experts.{proj}_proj.weight",
                f"model.layers.{layer}.mlp.shared_expert.{proj}_proj.weight",
                f"layers.{layer}.ffn.shared_experts.{w_name}.weight",
                f"layers.{layer}.mlp.shared_experts.{proj}_proj.weight",
                f"model.layers.{layer}.block_sparse_moe.shared_experts.{proj}_proj.weight",
            ]
        )
    else:
        candidates.extend(
            [
                f"model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.weight",
                f"layers.{layer}.ffn.experts.{expert}.{w_name}.weight",
                f"layers.{layer}.mlp.experts.{expert}.{proj}_proj.weight",
                f"model.layers.{layer}.block_sparse_moe.experts.{expert}.{w_name}.weight",
                f"model.layers.{layer}.block_sparse_moe.experts.{expert}.{proj}_proj.weight",
            ]
        )
    return candidates


def resolve_expert_tensor_names(
    weight_map: Mapping[str, str],
    layer: int,
    expert: int,
    shared: bool,
    projections: tuple[str, ...],
    *,
    expert_names: Mapping[str, str] | None = None,
    tensor_prefix: str | None = None,
) -> dict[str, tuple[str, str]]:
    """Resolve each projection to (hf_tensor_name, shard_filename)."""
    resolved: dict[str, tuple[str, str]] = {}
    for proj in projections:
        found: tuple[str, str] | None = None
        for cand in _candidate_tensor_names(
            layer, expert, shared, proj, expert_names=expert_names, tensor_prefix=tensor_prefix
        ):
            if cand in weight_map:
                found = (cand, _safe_shard_name(weight_map[cand]))
                break
        if found is None:
            raise KeyError(
                f"could not resolve HF tensor name for layer={layer} expert={expert} shared={shared} proj={proj!r}"
            )
        resolved[proj] = found
    return resolved


class ExpertWeightsProvider(Protocol):
    """Protocol implemented by local and remote byte-range checkpoint loaders."""

    @property
    def weights_id(self) -> str: ...

    @property
    def weights_name(self) -> str: ...

    @property
    def swiglu_limit(self) -> str: ...

    def load_expert(
        self,
        layer: int,
        expert: int,
        shared: bool,
        projections: tuple[str, ...],
    ) -> dict[str, np.ndarray]: ...


class LocalCheckpointWeights:
    """Reads single expert tensors via direct file seek from a local sharded checkpoint."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        expected_weights_id: str | None = None,
        expert_names: Mapping[str, str] | None = None,
        tensor_prefix: str | None = None,
    ) -> None:
        self.root = Path(model_dir).resolve()
        cfg_bytes = (self.root / "config.json").read_bytes()
        idx_bytes = (self.root / "model.safetensors.index.json").read_bytes()
        self._weights_id = compute_weights_id_bytes(cfg_bytes, idx_bytes)
        if expected_weights_id is not None and self._weights_id != expected_weights_id:
            raise ValueError(
                f"local checkpoint weights_id {self._weights_id} != expected {expected_weights_id}"
            )
        self.config: dict[str, Any] = json.loads(cfg_bytes.decode("utf-8"))
        idx_doc = json.loads(idx_bytes.decode("utf-8"))
        self.weight_map: dict[str, str] = dict(idx_doc.get("weight_map", {}))
        self.expert_names = expert_names
        self.tensor_prefix = tensor_prefix
        self._header_cache: dict[str, tuple[dict[str, Any], int]] = {}

    @property
    def weights_id(self) -> str:
        return self._weights_id

    @property
    def weights_name(self) -> str:
        return self.root.name

    @property
    def swiglu_limit(self) -> str:
        val = self.config.get("swiglu_limit", 0)
        return str(val)

    def _shard_header(self, shard: str) -> tuple[dict[str, Any], int]:
        cached = self._header_cache.get(shard)
        if cached is not None:
            return cached
        safe_shard = _safe_shard_name(shard)
        # Compare lexically (without resolve()) so standard HF hub-cache symlinks
        # pointing from snapshots/<rev>/model-*.safetensors into ../../blobs/<sha> work.
        shard_path = Path(os.path.normpath(str(self.root / safe_shard)))
        if shard_path.parent != self.root:
            raise ValueError(f"shard path escapes checkpoint root: {shard!r}")
        header, _, data_start = read_safetensors_header_file(
            shard_path, max_header_bytes=MAX_CHECKPOINT_HEADER_BYTES
        )
        self._header_cache[shard] = (header, data_start)
        return header, data_start

    def load_expert(
        self,
        layer: int,
        expert: int,
        shared: bool,
        projections: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        resolved = resolve_expert_tensor_names(
            self.weight_map,
            layer,
            expert,
            shared,
            projections,
            expert_names=self.expert_names,
            tensor_prefix=self.tensor_prefix,
        )
        out: dict[str, np.ndarray] = {}
        for proj, (tname, shard) in resolved.items():
            header, data_start = self._shard_header(shard)
            arr = read_tensor_slice_file(self.root / shard, tname, header=header, data_start=data_start)
            out[proj] = np.ascontiguousarray(arr, dtype=np.float32)
        return out


def _validate_hf_endpoint(url: str, *, allow_loopback: bool = False) -> str:
    try:
        validate_safe_remote_url(url, allow_loopback=allow_loopback, label="HF endpoint")
    except CampfireError as exc:
        raise ValueError(str(exc)) from None
    return url.rstrip("/")


class _SafeHFRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler for HF Hub range GETs that strips Authorization cross-origin and blocks SSRF."""

    def __init__(self, initial_origin: tuple[str, str, int], *, allow_loopback: bool = False) -> None:
        self._initial_origin = initial_origin
        self._allow_loopback = allow_loopback

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            validate_safe_remote_url(newurl, allow_loopback=self._allow_loopback, label="HF redirect")
        except CampfireError as exc:
            raise urllib.error.URLError(str(exc)) from None
        parsed = urllib.parse.urlsplit(newurl)
        host = (parsed.hostname or "").lower()
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if (parsed.scheme, host, port) != self._initial_origin:
            # Never forward HF token to CDN/storage redirects.
            for k in list(new_req.headers):
                if k.lower() == "authorization":
                    del new_req.headers[k]
            for k in list(new_req.unredirected_hdrs):
                if k.lower() == "authorization":
                    del new_req.unredirected_hdrs[k]
        return new_req


class RemoteHFWeights:
    """Byte-range Hugging Face Hub weight loader backed by a local `--hf-cache` directory.

    Only fetches `config.json`, `model.safetensors.index.json`, the safetensors JSON header of
    referenced shards, and the exact HTTP byte range of each claimed expert's tensors.
    """

    def __init__(
        self,
        hf_repo: str,
        revision: str,
        cache_dir: str | Path,
        *,
        expected_weights_id: str | None = None,
        endpoint: str = "https://huggingface.co",
        hf_token: str | None = None,
        timeout: float = 60.0,
        allow_loopback: bool = False,
        expert_names: Mapping[str, str] | None = None,
        tensor_prefix: str | None = None,
    ) -> None:
        if not _HF_REPO_RE.fullmatch(hf_repo):
            raise ValueError(f"invalid Hugging Face repo id {hf_repo!r}")
        if not _HF_REV_RE.fullmatch(revision) or ".." in revision:
            raise ValueError(f"invalid Hugging Face revision {revision!r}")
        self.hf_repo = hf_repo
        self.revision = revision
        self.endpoint = _validate_hf_endpoint(endpoint, allow_loopback=allow_loopback)
        self._hf_token = hf_token if hf_token is not None else os.environ.get("HF_TOKEN")
        self._timeout = timeout
        self._allow_loopback = allow_loopback
        self.expert_names = expert_names
        self.tensor_prefix = tensor_prefix

        safe_repo = hf_repo.replace("/", "--")
        safe_rev = revision.replace("/", "_")
        self.cache_root = Path(cache_dir).resolve() / f"{safe_repo}@{safe_rev}"
        self.headers_dir = self.cache_root / "headers"
        self.slices_dir = self.cache_root / "slices"
        self.headers_dir.mkdir(parents=True, exist_ok=True)
        self.slices_dir.mkdir(parents=True, exist_ok=True)

        parsed = urllib.parse.urlsplit(self.endpoint)
        origin = (parsed.scheme, (parsed.hostname or "").lower(), parsed.port or (443 if parsed.scheme == "https" else 80))
        self._opener = urllib.request.build_opener(
            _SafeHFRedirectHandler(origin, allow_loopback=allow_loopback)
        )

        cfg_bytes = self._fetch_cached_file("config.json")
        idx_bytes = self._fetch_cached_file("model.safetensors.index.json")
        self._weights_id = compute_weights_id_bytes(cfg_bytes, idx_bytes)
        if expected_weights_id is not None and self._weights_id != expected_weights_id:
            raise ValueError(
                f"remote HF checkpoint {hf_repo}@{revision} weights_id {self._weights_id} != expected {expected_weights_id}"
            )
        self.config: dict[str, Any] = json.loads(cfg_bytes.decode("utf-8"))
        idx_doc = json.loads(idx_bytes.decode("utf-8"))
        self.weight_map: dict[str, str] = dict(idx_doc.get("weight_map", {}))
        self._header_cache: dict[str, tuple[dict[str, Any], int]] = {}

    @property
    def weights_id(self) -> str:
        return self._weights_id

    @property
    def weights_name(self) -> str:
        return self.hf_repo

    @property
    def swiglu_limit(self) -> str:
        return str(self.config.get("swiglu_limit", 0))

    def _file_url(self, filename: str) -> str:
        safe = _safe_shard_name(filename)
        return f"{self.endpoint}/{self.hf_repo}/resolve/{urllib.parse.quote(self.revision, safe='')}/{safe}"

    def _http_get(
        self,
        url: str,
        *,
        byte_range: tuple[int, int] | None = None,
        max_bytes: int | None = None,
    ) -> bytes:
        headers: dict[str, str] = {"User-Agent": "exlr8-rocm-worker/0.1.0"}
        if self._hf_token:
            headers["Authorization"] = f"Bearer {self._hf_token}"
        if byte_range is not None:
            lo, hi = byte_range
            if lo < 0 or hi < lo:
                raise ValueError(f"invalid byte range {byte_range}")
            headers["Range"] = f"bytes={lo}-{hi}"
        req = urllib.request.Request(url, headers=headers, method="GET")
        with self._opener.open(req, timeout=self._timeout) as resp:
            status = getattr(resp, "status", 200)
            if byte_range is not None:
                want_len = byte_range[1] - byte_range[0] + 1
                if status == 206:
                    body = resp.read(want_len + 1)
                    if len(body) != want_len:
                        raise IOError(f"byte range {byte_range} returned {len(body)} bytes, expected {want_len}")
                    return body
                if status == 200:
                    # Bounded fallback for local test mocks that ignore Range; never OOM on giant shards.
                    cap = max(byte_range[1] + 1, want_len)
                    if cap > MAX_CHECKPOINT_HEADER_BYTES:
                        raise IOError(f"server ignored Range header (HTTP 200) for offset {byte_range}")
                    body = resp.read(cap + 1)
                    if len(body) < byte_range[1] + 1:
                        raise IOError(f"byte range {byte_range} returned {len(body)} bytes, expected {want_len}")
                    return body[byte_range[0] : byte_range[1] + 1]
                raise IOError(f"unexpected HTTP status {status} for byte range {byte_range}")
            limit = max_bytes if max_bytes is not None else MAX_CHECKPOINT_HEADER_BYTES
            body = resp.read(limit + 1)
            if len(body) > limit:
                raise IOError(f"remote response exceeded maximum allowed size ({limit} bytes)")
            return body

    def _fetch_cached_file(self, filename: str) -> bytes:
        safe = _safe_shard_name(filename)
        dst = self.cache_root / safe
        if dst.is_file():
            return dst.read_bytes()
        data = self._http_get(self._file_url(safe))
        atomic_write_bytes(dst, data)
        return data

    def _shard_header(self, shard: str) -> tuple[dict[str, Any], int]:
        cached = self._header_cache.get(shard)
        if cached is not None:
            return cached
        safe = _safe_shard_name(shard)
        meta_path = self.headers_dir / f"{safe}.header.json"
        if meta_path.is_file():
            doc = json.loads(meta_path.read_text(encoding="utf-8"))
            res = (doc["header"], int(doc["data_start"]))
            self._header_cache[shard] = res
            return res

        url = self._file_url(safe)
        prefix = self._http_get(url, byte_range=(0, 7))
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > MAX_CHECKPOINT_HEADER_BYTES:
            raise ValueError(
                f"remote shard {safe!r} has invalid header length {header_len} (limit {MAX_CHECKPOINT_HEADER_BYTES})"
            )
        raw_hdr = self._http_get(url, byte_range=(8, 8 + header_len - 1))
        header = json.loads(raw_hdr.decode("utf-8"))
        header.pop("__metadata__", None)
        data_start = 8 + header_len
        atomic_write_bytes(
            meta_path,
            json.dumps({"data_start": data_start, "header": header}).encode("utf-8"),
        )
        self._header_cache[shard] = (header, data_start)
        return header, data_start

    def load_expert(
        self,
        layer: int,
        expert: int,
        shared: bool,
        projections: tuple[str, ...],
    ) -> dict[str, np.ndarray]:
        resolved = resolve_expert_tensor_names(
            self.weight_map,
            layer,
            expert,
            shared,
            projections,
            expert_names=self.expert_names,
            tensor_prefix=self.tensor_prefix,
        )
        out: dict[str, np.ndarray] = {}
        for proj, (tname, shard) in resolved.items():
            header, data_start = self._shard_header(shard)
            if tname not in header:
                raise KeyError(f"remote shard {shard!r} missing tensor {tname!r}")
            info = header[tname]
            offsets = info.get("data_offsets")
            if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
                raise ValueError(f"remote shard {shard!r} tensor {tname!r} has malformed data_offsets")
            start, end = int(offsets[0]), int(offsets[1])
            expected_nbytes = tensor_nbytes(info["dtype"], info["shape"])
            if start < 0 or end < start or (end - start) != expected_nbytes:
                raise ValueError(
                    f"remote shard {shard!r} tensor {tname!r} has invalid data_offsets [{start}, {end}] "
                    f"(expected {expected_nbytes} bytes)"
                )
            slice_key = hashlib.sha256(f"{shard}:{tname}:{start}:{end}".encode("utf-8")).hexdigest()[:24]
            slice_path = self.slices_dir / f"{slice_key}.bin"
            if slice_path.is_file() and slice_path.stat().st_size == (end - start):
                raw = slice_path.read_bytes()
            else:
                raw = self._http_get(self._file_url(shard), byte_range=(data_start + start, data_start + end - 1))
                atomic_write_bytes(slice_path, raw)
            arr = decode_tensor_bytes(raw, info["dtype"], info["shape"])
            out[proj] = np.ascontiguousarray(arr, dtype=np.float32)
        return out
