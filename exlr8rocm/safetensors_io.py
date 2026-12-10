"""Zero-dependency safetensors framing, parsing, BF16 conversion, and canonical writing.

Implements the exact container framing rules enforced by Campfire and PIECE.md / HESSIAN.md.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

MAX_HEADER_BYTES = 1 << 20                  # 1 MiB (PIECE.md framing rule for pieces/Hessians)
MAX_CHECKPOINT_HEADER_BYTES = 100 << 20     # 100 MiB (large MoE source checkpoint shards)

DTYPE_ITEMSIZE: dict[str, int] = {
    "I8": 1,
    "U8": 1,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

NP_DTYPE_FROM_ST: dict[str, np.dtype] = {
    "I8": np.dtype("<i1"),
    "U8": np.dtype("<u1"),
    "I16": np.dtype("<i2"),
    "F16": np.dtype("<f2"),
    "I32": np.dtype("<i4"),
    "F32": np.dtype("<f4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "F64": np.dtype("<f8"),
}

ST_DTYPE_FROM_NP: dict[np.dtype, str] = {
    np.dtype("int8"): "I8",
    np.dtype("uint8"): "U8",
    np.dtype("<i2"): "I16",
    np.dtype("int16"): "I16",
    np.dtype("<f2"): "F16",
    np.dtype("float16"): "F16",
    np.dtype("<i4"): "I32",
    np.dtype("int32"): "I32",
    np.dtype("<f4"): "F32",
    np.dtype("float32"): "F32",
    np.dtype("<i8"): "I64",
    np.dtype("int64"): "I64",
    np.dtype("<u8"): "U64",
    np.dtype("uint64"): "U64",
    np.dtype("<f8"): "F64",
    np.dtype("float64"): "F64",
}


def bf16_bytes_to_f32(raw: bytes | memoryview | np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """Convert raw little-endian BF16 bytes into a float32 NumPy array of `shape`."""
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(tuple(shape))


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Convert float32 array to little-endian BF16 bytes (round-to-nearest-even)."""
    a = np.ascontiguousarray(arr, dtype="<f4")
    u32 = a.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    # Preserve NaNs without overflowing into infinity.
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    u16 = (rounded >> np.uint32(16)).astype("<u2")
    if np.any(nan_mask):
        u16 = np.where(nan_mask, np.uint16(0x7FC0), u16).astype("<u2")
    return u16.tobytes()


def tensor_nbytes(dtype: str, shape: Sequence[int]) -> int:
    if dtype not in DTYPE_ITEMSIZE:
        raise ValueError(f"unsupported safetensors dtype {dtype!r}")
    elems = 1
    for dim in shape:
        if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
            raise ValueError(f"invalid tensor shape dimension {dim!r}")
        elems *= dim
    return elems * DTYPE_ITEMSIZE[dtype]


def parse_safetensors_header(
    data: bytes | memoryview,
    *,
    max_tensors: int | None = None,
    max_header_bytes: int = MAX_HEADER_BYTES,
) -> tuple[dict[str, Any], dict[str, str], int]:
    """Parse and strictly validate safetensors framing on an in-memory buffer.

    Returns (tensor_table, metadata, data_start).
    """
    total = len(data)
    if total < 8:
        raise ValueError(f"safetensors payload too short ({total} bytes)")
    header_len = struct.unpack_from("<Q", data, 0)[0]
    if header_len > max_header_bytes or 8 + header_len > total:
        raise ValueError(f"invalid safetensors header length {header_len} for total size {total}")
    try:
        header = json.loads(bytes(data[8 : 8 + header_len]).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid safetensors JSON header: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError("safetensors header must be a JSON object")

    raw_meta = header.pop("__metadata__", None)
    meta: dict[str, str] = {}
    if raw_meta is not None:
        if not isinstance(raw_meta, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in raw_meta.items()
        ):
            raise ValueError("__metadata__ must be a string-to-string JSON object")
        meta = dict(raw_meta)

    if max_tensors is not None and len(header) > max_tensors:
        raise ValueError(f"safetensors has {len(header)} tensors, limit is {max_tensors}")

    entries: list[tuple[int, int, str]] = []
    for name, info in header.items():
        if not isinstance(info, dict):
            raise ValueError(f"tensor {name!r} entry is not an object")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if dtype not in DTYPE_ITEMSIZE or not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"tensor {name!r} has malformed entry {info!r}")
        start, end = offsets
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or isinstance(start, bool)
            or isinstance(end, bool)
            or start < 0
            or end < start
        ):
            raise ValueError(f"tensor {name!r} has invalid offsets {offsets!r}")
        expected = tensor_nbytes(dtype, shape)
        if end - start != expected:
            raise ValueError(f"tensor {name!r} byte length {end - start} != expected {expected}")
        entries.append((start, end, name))

    entries.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, name in entries:
        if start != cursor:
            raise ValueError(f"tensor {name!r} offset {start} breaks contiguity (expected {cursor})")
        cursor = end

    data_start = 8 + header_len
    if data_start + cursor != total:
        raise ValueError(f"safetensors size mismatch: 8 + {header_len} + {cursor} != {total}")

    return header, meta, data_start


def decode_tensor_bytes(raw: bytes | memoryview, dtype: str, shape: Sequence[int]) -> np.ndarray:
    """Decode raw tensor bytes to a NumPy array (BF16 is promoted to float32)."""
    if dtype == "BF16":
        return bf16_bytes_to_f32(raw, shape)
    if dtype not in NP_DTYPE_FROM_ST:
        raise ValueError(f"unsupported dtype {dtype!r}")
    return np.frombuffer(raw, dtype=NP_DTYPE_FROM_ST[dtype]).reshape(tuple(shape)).copy()


def load_safetensors_bytes(data: bytes | memoryview) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load all tensors and metadata from an in-memory safetensors buffer."""
    header, meta, data_start = parse_safetensors_header(data)
    view = memoryview(data)
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        start, end = info["data_offsets"]
        tensors[name] = decode_tensor_bytes(view[data_start + start : data_start + end], info["dtype"], info["shape"])
    return tensors, meta


def load_safetensors_file(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Load all tensors and metadata from a safetensors file on disk."""
    return load_safetensors_bytes(Path(path).read_bytes())


def read_safetensors_header_file(
    path: str | Path,
    *,
    max_header_bytes: int = MAX_HEADER_BYTES,
) -> tuple[dict[str, Any], dict[str, str], int]:
    """Read only the JSON header of a safetensors file without loading tensor bytes."""
    p = Path(path)
    total = p.stat().st_size
    with p.open("rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{p}: truncated header length")
        header_len = struct.unpack("<Q", prefix)[0]
        if header_len == 0 or header_len > max_header_bytes or 8 + header_len > total:
            raise ValueError(f"{p}: invalid header length {header_len} (limit {max_header_bytes})")
        raw_hdr = f.read(header_len)
        if len(raw_hdr) != header_len:
            raise ValueError(f"{p}: truncated header")
    header = json.loads(raw_hdr.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError(f"{p}: safetensors header must be a JSON object")
    meta = header.pop("__metadata__", None) or {}
    return header, meta, 8 + header_len


def read_tensor_slice_file(
    path: str | Path,
    tensor_name: str,
    header: Mapping[str, Any] | None = None,
    data_start: int | None = None,
    *,
    max_header_bytes: int = MAX_HEADER_BYTES,
) -> np.ndarray:
    """Read a single tensor from a local safetensors shard using direct file seek."""
    p = Path(path)
    if header is None or data_start is None:
        header, _, data_start = read_safetensors_header_file(p, max_header_bytes=max_header_bytes)
    if tensor_name not in header:
        raise KeyError(f"{p}: tensor {tensor_name!r} not found")
    info = header[tensor_name]
    offsets = info.get("data_offsets")
    if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
        raise ValueError(f"{p}: tensor {tensor_name!r} has malformed data_offsets")
    start, end = int(offsets[0]), int(offsets[1])
    expected_nbytes = tensor_nbytes(info["dtype"], info["shape"])
    if start < 0 or end < start or (end - start) != expected_nbytes:
        raise ValueError(
            f"{p}: tensor {tensor_name!r} has invalid data_offsets [{start}, {end}] "
            f"(expected {expected_nbytes} bytes for {info['dtype']} {info['shape']})"
        )
    with p.open("rb") as f:
        f.seek(data_start + start)
        raw = f.read(end - start)
    if len(raw) != end - start:
        raise IOError(f"{p}: short read for tensor {tensor_name!r}")
    return decode_tensor_bytes(raw, info["dtype"], info["shape"])


def serialize_safetensors_canonical(
    tensors: Sequence[tuple[str, np.ndarray] | tuple[str, str, Sequence[int], bytes]],
    metadata: Mapping[str, str],
) -> bytes:
    """Serialize tensors and metadata into canonical safetensors bytes (PIECE.md).

    - `__metadata__` keys sorted lexicographically.
    - Tensor entries emitted in ascending `data_offsets[0]` order.
    - Compact JSON (separators=(",", ":"), ensure_ascii=True), space-padded to a multiple of 8 bytes.
    """
    sorted_meta = {str(k): str(v) for k, v in sorted(metadata.items())}
    header: dict[str, Any] = {"__metadata__": sorted_meta}
    blobs: list[bytes] = []
    offset = 0

    for item in tensors:
        if len(item) == 2:
            name, arr = item
            a = np.ascontiguousarray(arr)
            st_dtype = ST_DTYPE_FROM_NP.get(a.dtype)
            if st_dtype is None:
                raise TypeError(f"unsupported dtype for tensor {name!r}: {a.dtype}")
            raw = a.astype(NP_DTYPE_FROM_ST[st_dtype], copy=False).tobytes()
            shape = [int(d) for d in a.shape]
        else:
            name, st_dtype, shape_seq, raw = item
            shape = [int(d) for d in shape_seq]
            expected = tensor_nbytes(st_dtype, shape)
            if len(raw) != expected:
                raise ValueError(f"tensor {name!r} raw byte length {len(raw)} != expected {expected}")

        header[name] = {
            "dtype": st_dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    if len(hdr_bytes) > MAX_HEADER_BYTES:
        raise ValueError(f"serialized header length {len(hdr_bytes)} exceeds 1 MiB")
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(blobs)
