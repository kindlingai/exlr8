"""EXLR8 trellis codebooks, OCP E4M3FN rounding, tile packing, and Hadamard-128.

Pure NumPy reference implementation matching FORMAT.md, PIECE.md, loader/exlr8.py,
and kernels/exlr8_hip/exlr8_enc_common.h bit for bit.
"""
from __future__ import annotations

import math

import numpy as np

MCG_MULT = 0xCBAC1FED
MCG2_MULT = 0xBCA14C51
MUL1_MULT = 0x83DCD12D
PMUL1X_1 = 0x13755EC1
PMUL1X_2 = 0xF8D9B559

C_MUL1 = 0.00676727294921875  # fp16 0x1EEE
D_MUL1 = -10.3828125          # fp16 0xC931

CODEBOOK_IDS: dict[str, int] = {
    "mcg": 0,
    "mul1": 1,
    "pmcgx": 2,
    "pmul1x": 3,
    "mcg-f16": 4,
    "mul1-f16": 5,
    "pmcgx-f16": 6,
    "pmul1x-f16": 7,
}

# Default codebooks advertised to Campfire v1 (PIECE.md specified codebooks).
SUPPORTED_CAMPFIRE_CODEBOOKS: tuple[str, ...] = ("mcg", "mul1", "pmcgx")

# Exact required prefixes checked by Campfire (PIECE.md & GET /api/config -> codebooks).
# Note the `/` separator between pair codebook multipliers in piece metadata.
CODEBOOK_PREFIXES: dict[str, str] = {
    "mcg": "mcg 0xCBAC1FED",
    "mul1": "mul1 0x83DCD12D",
    "pmcgx": "pmcgx V2 L20 0xCBAC1FED/0xBCA14C51",
    "pmul1x": "pmul1x V2 L20 0x13755EC1/0xF8D9B559",
    "pmul1x-f16": "pmul1x-f16 V2 L20 0x13755EC1/0xF8D9B559",
    "mcg-f16": "mcg-f16 0xCBAC1FED",
    "mul1-f16": "mul1-f16 0x83DCD12D",
    "pmcgx-f16": "pmcgx-f16 V2 L20 0xCBAC1FED/0xBCA14C51",
}

_E4M3_SUFFIX = ", every value rounded to E4M3 inside the search (round to nearest even, saturating finite)"
_F16_SUFFIX = ", fp16"

CODEBOOK_METADATA: dict[str, str] = {
    cb: prefix + (_F16_SUFFIX if cb.endswith("-f16") else _E4M3_SUFFIX)
    for cb, prefix in CODEBOOK_PREFIXES.items()
}

_PAIR_BASES = frozenset(("pmcgx", "pmul1x"))
_BYTE_SUM_BASES = frozenset(("mul1", "pmul1x"))


def is_pair_codebook(cb: str) -> bool:
    return cb.removesuffix("-f16") in _PAIR_BASES


def codebook_id(cb: str) -> int:
    if cb not in CODEBOOK_IDS:
        raise ValueError(f"unknown codebook {cb!r}")
    return CODEBOOK_IDS[cb]


def check_width(k: float, cb: str) -> int:
    """Validate width K against codebook rules (FORMAT.md) and return k2 = 2*K."""
    if cb not in CODEBOOK_IDS:
        raise ValueError(f"unknown codebook {cb!r}")
    top = 6.0 if cb.endswith("-f16") else 5.0
    step = 0.5 if is_pair_codebook(cb) else 1.0
    if not (step <= k <= top and float(k / step).is_integer()):
        raise ValueError(f"codebook {cb!r} has no width K{k}")
    return int(round(2.0 * k))


def width_key(k: float) -> str:
    """Format width for Campfire/piece keys: 2 -> '2', 4.5 -> '4.5'."""
    return str(int(k)) if float(k).is_integer() else str(k)


def tile_perm() -> np.ndarray:
    """perm[j] = row * 16 + col of stream position j (FORMAT.md 'Decode')."""
    perm = np.empty(256, dtype=np.int64)
    idx = 0
    for t in range(32):
        r0, c0 = 2 * (t & 3), t >> 2
        for r, c in (
            (r0, c0),
            (r0 + 1, c0),
            (r0 + 8, c0),
            (r0 + 9, c0),
            (r0, c0 + 8),
            (r0 + 1, c0 + 8),
            (r0 + 8, c0 + 8),
            (r0 + 9, c0 + 8),
        ):
            perm[idx] = 16 * r + c
            idx += 1
    return perm


_TILE_PERM = tile_perm()
_HAD128: np.ndarray | None = None


def hadamard_matrix(n: int = 128) -> np.ndarray:
    """Sylvester Hadamard matrix of order n scaled by 1/sqrt(n), float32."""
    global _HAD128
    if n == 128 and _HAD128 is not None:
        return _HAD128
    h = np.ones((1, 1), dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    out = (h / math.sqrt(n)).astype(np.float32)
    if n == 128:
        _HAD128 = out
    return out


def hadamard_128(x: np.ndarray, pre: np.ndarray | None = None, post: np.ndarray | None = None) -> np.ndarray:
    """Apply 128-point Sylvester Hadamard along the last dimension in float32."""
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim < 1 or arr.shape[-1] <= 0 or arr.shape[-1] % 128 != 0:
        raise ValueError(f"last dimension must be a positive multiple of 128, got {arr.shape}")
    cols = arr.shape[-1]
    if pre is not None:
        pre_arr = np.asarray(pre, dtype=np.float32)
        if pre_arr.ndim != 1 or pre_arr.shape != (cols,):
            raise ValueError(f"pre scale must have shape ({cols},), got {pre_arr.shape}")
        arr = arr * pre_arr
    had = hadamard_matrix(128)
    orig_shape = arr.shape
    out = (arr.reshape(-1, 128) @ had).reshape(orig_shape)
    if post is not None:
        post_arr = np.asarray(post, dtype=np.float32)
        if post_arr.ndim != 1 or post_arr.shape != (cols,):
            raise ValueError(f"post scale must have shape ({cols},), got {post_arr.shape}")
        out = out * post_arr
    return out


def reconstruct(t_grid: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """W (in, out) = diag(suh) * Hb * T * Hb * diag(svh) in float32 (FORMAT.md)."""
    t = np.asarray(t_grid, dtype=np.float32)
    k_in, n_out = t.shape
    had = hadamard_matrix(128)
    x = np.matmul(had, t.reshape(-1, 128, n_out)).reshape(k_in, n_out) * np.asarray(suh, dtype=np.float32)[:, None]
    return np.matmul(x.reshape(k_in, -1, 128), had).reshape(k_in, n_out) * np.asarray(svh, dtype=np.float32)[None, :]


def f32_to_e4m3fn_bytes(values: np.ndarray) -> np.ndarray:
    """Vectorized exact OCP FP8 E4M3FN conversion (round-to-nearest-even, saturating +-448)."""
    arr = np.ascontiguousarray(values, dtype=np.float32)
    x = arr.view(np.uint32)
    sign = ((x >> 24) & 0x80).astype(np.uint8)
    abs_x = x & 0x7FFFFFFF

    out = sign.copy()

    # Normal E4M3 range: abs_x in [2^-6, 448) -> [0x3C800000, 0x43E00000).
    norm_mask = (abs_x >= 0x3C800000) & (abs_x < 0x43E00000)
    if np.any(norm_mask):
        ax = abs_x[norm_mask]
        e4 = ((ax >> 23).astype(np.int32) - 120).astype(np.uint32)
        m3 = (ax >> 20) & 0x7
        rem = ax & 0xFFFFF
        inc = (rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) != 0))
        m3 = m3 + inc.astype(np.uint32)
        carry = m3 == 8
        m3 = np.where(carry, 0, m3)
        e4 = e4 + carry.astype(np.uint32)
        sat = (e4 > 15) | ((e4 == 15) & (m3 == 7))
        code = np.where(sat, 0x7E, (e4 << 3) | m3).astype(np.uint8)
        out[norm_mask] = sign[norm_mask] | code

    # Subnormal E4M3 range: abs_x in (2^-10, 2^-6) -> (0x3A800000, 0x3C800000).
    sub_mask = (abs_x > 0x3A800000) & (abs_x < 0x3C800000)
    if np.any(sub_mask):
        ax = abs_x[sub_mask]
        exp = (ax >> 23).astype(np.int32) - 127
        sig = (ax & 0x7FFFFF) | 0x800000
        shift = (14 - exp).astype(np.uint32)
        half_bit = np.uint32(1) << (shift - np.uint32(1))
        rem = sig & ((np.uint32(1) << shift) - np.uint32(1))
        mant = sig >> shift
        inc = (rem > half_bit) | ((rem == half_bit) & ((mant & 1) != 0))
        mant = mant + inc.astype(np.uint32)
        code = np.where(mant >= 8, 0x08, mant).astype(np.uint8)
        out[sub_mask] = sign[sub_mask] | code

    # Saturate finite >= 448.0 (including +inf/-inf) to +-448.0 (0x7E).
    sat_mask = (abs_x >= 0x43E00000) & (abs_x <= 0x7F800000)
    if np.any(sat_mask):
        out[sat_mask] = sign[sat_mask] | np.uint8(0x7E)

    # NaN -> 0x7F | sign.
    nan_mask = abs_x > 0x7F800000
    if np.any(nan_mask):
        out[nan_mask] = sign[nan_mask] | np.uint8(0x7F)

    return out


def e4m3fn_bytes_to_f32(q: np.ndarray) -> np.ndarray:
    """Convert OCP FP8 E4M3FN uint8 codes back to float32."""
    qb = np.asarray(q, dtype=np.uint8)
    sign = (qb.astype(np.uint32) & 0x80) << 24
    exp = (qb.astype(np.uint32) >> 3) & 0xF
    mant = qb.astype(np.uint32) & 0x7

    out = np.zeros(qb.shape, dtype=np.float32)

    norm = (exp > 0) & ~((exp == 15) & (mant == 7))
    if np.any(norm):
        bits = sign[norm] | ((exp[norm] + 120) << 23) | (mant[norm] << 20)
        out[norm] = bits.view(np.float32)

    sub = (exp == 0) & (mant > 0)
    if np.any(sub):
        mag = mant[sub].astype(np.float32) * (1.0 / 512.0)
        out[sub] = np.where(sign[sub] != 0, -mag, mag)

    zero = (exp == 0) & (mant == 0)
    if np.any(zero):
        out[zero] = sign[zero].view(np.float32)

    nan = (exp == 15) & (mant == 7)
    if np.any(nan):
        out[nan] = (sign[nan] | 0x7FC00000).view(np.float32)

    return out


def round_e4m3fn(values: np.ndarray) -> np.ndarray:
    """Round float32 values to OCP E4M3FN (nearest-even, clamp +-448) and return float32."""
    return e4m3fn_bytes_to_f32(f32_to_e4m3fn_bytes(values))


def _u16_to_f16(v: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(v, dtype=np.uint16).view(np.float16)


def _mcg_mask(x: np.ndarray) -> np.ndarray:
    return (x & np.uint64(0x8FFF8FFF)) ^ np.uint64(0x3B603B60)


def mul1_byte_sum(states: np.ndarray) -> np.ndarray:
    s = np.asarray(states, dtype=np.uint64) & np.uint64(0xFFFF)
    x = (s * np.uint64(MUL1_MULT)) & np.uint64(0xFFFFFFFF)
    return (
        ((x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF))
        .astype(np.int32)
    )


def pmul1x_byte_sums(states: np.ndarray) -> np.ndarray:
    w = np.asarray(states, dtype=np.uint64) & np.uint64(0xFFFFF)
    x1 = (w * np.uint64(PMUL1X_1)) & np.uint64(0xFFFFFFFF)
    x2 = (w * np.uint64(PMUL1X_2)) & np.uint64(0xFFFFFFFF)
    s0 = (x1 & 0xFF) + ((x1 >> 8) & 0xFF) + ((x2 >> 16) & 0xFF) + ((x2 >> 24) & 0xFF)
    s1 = ((x1 >> 16) & 0xFF) + ((x1 >> 24) & 0xFF) + (x2 & 0xFF) + ((x2 >> 8) & 0xFF)
    return np.stack([s0.astype(np.int32), s1.astype(np.int32)], axis=-1)


def codebook_f16(states: np.ndarray, cb: str = "mcg") -> np.ndarray:
    """Evaluate raw fp16 codebook values before E4M3 rounding (FORMAT.md)."""
    base = cb.removesuffix("-f16")
    s = np.asarray(states, dtype=np.uint64)
    if base == "mcg":
        x = _mcg_mask(((s & np.uint64(0xFFFF)) * np.uint64(MCG_MULT)) & np.uint64(0xFFFFFFFF))
        return (_u16_to_f16(x & 0xFFFF) + _u16_to_f16(x >> 16)).astype(np.float16)
    if base == "mul1":
        bs = mul1_byte_sum(s)
        return ((1024.0 + bs.astype(np.float64)) * C_MUL1 + D_MUL1).astype(np.float16)
    if base == "pmcgx":
        w = s & np.uint64(0xFFFFF)
        x1 = _mcg_mask((w * np.uint64(MCG_MULT)) & np.uint64(0xFFFFFFFF))
        x2 = _mcg_mask((w * np.uint64(MCG2_MULT)) & np.uint64(0xFFFFFFFF))
        v0 = (_u16_to_f16(x1 & 0xFFFF) + _u16_to_f16(x2 >> 16)).astype(np.float16)
        v1 = (_u16_to_f16(x1 >> 16) + _u16_to_f16(x2 & 0xFFFF)).astype(np.float16)
        return np.stack([v0, v1], axis=-1)
    if base == "pmul1x":
        bs = pmul1x_byte_sums(s)
        return ((1024.0 + bs.astype(np.float64)) * C_MUL1 + D_MUL1).astype(np.float16)
    raise ValueError(f"unknown codebook {cb!r}")


def codebook_values(states: np.ndarray, cb: str = "mcg") -> np.ndarray:
    """Evaluate decoded float32 codebook weights (with E4M3 rounding unless -f16)."""
    base = cb.removesuffix("-f16")
    if cb.endswith("-f16") and base in _BYTE_SUM_BASES:
        bs = mul1_byte_sum(states) if base == "mul1" else pmul1x_byte_sums(states)
        return (bs.astype(np.float32) - np.float32(510.0)) * np.float32(C_MUL1)
    v = codebook_f16(states, cb).astype(np.float32)
    if cb.endswith("-f16"):
        return v
    return round_e4m3fn(v)


def unpack_tile_bits(raw: np.ndarray, k: float) -> np.ndarray:
    """Packed tiles uint8 [n, 32*K] -> bit matrix uint8 [n, 256*K]."""
    arr = np.asarray(raw, dtype=np.uint8)
    n = arr.shape[0]
    nw16 = int(round(16 * k))
    b = arr.reshape(n, nw16, 2).astype(np.uint32)
    words16 = (b[..., 0] | (b[..., 1] << 8)).reshape(n, nw16 // 2, 2)[:, :, ::-1].reshape(n, nw16)
    shifts = np.arange(15, -1, -1, dtype=np.uint32)
    return ((words16[..., None] >> shifts) & 1).astype(np.uint8).reshape(n, 16 * nw16)


def pack_tile_states(states: np.ndarray, k: float, cb: str) -> np.ndarray:
    """Pack closed-ring trellis states into int16 [16*K] tile words (FORMAT.md)."""
    k2 = check_width(k, cb)
    pair = is_pair_codebook(cb)
    n_steps = 128 if pair else 256
    step_bits = k2 if pair else (k2 // 2)
    st = np.asarray(states, dtype=np.uint32).reshape(n_steps)
    mask = (1 << step_bits) - 1
    nw32 = 4 * k2
    words32 = np.zeros(nw32, dtype=np.uint32)
    bit_pos = 0
    for i in range(n_steps):
        emit = int(st[i]) & mask
        for b in range(step_bits - 1, -1, -1):
            bit = (emit >> b) & 1
            words32[bit_pos >> 5] |= np.uint32(bit << (31 - (bit_pos & 31)))
            bit_pos += 1
    out = np.empty(2 * nw32, dtype=np.uint16)
    out[0::2] = (words32 & 0xFFFF).astype(np.uint16)
    out[1::2] = ((words32 >> 16) & 0xFFFF).astype(np.uint16)
    return out.view(np.int16)


def decode_tiles(raw: np.ndarray, k: float, cb: str = "mcg") -> np.ndarray:
    """Decode packed tiles uint8 [n, 32*K] (or int16 [n, 16*K]) -> float32 [n, 16, 16]."""
    k2 = check_width(k, cb)
    arr = np.ascontiguousarray(raw)
    if arr.dtype == np.int16:
        if arr.ndim < 1 or arr.shape[-1] != 8 * k2:
            raise ValueError(f"int16 codes last dimension must be {8 * k2}, got shape {arr.shape}")
        arr = arr.view(np.uint8)
    elif arr.dtype == np.uint8:
        if arr.ndim < 1 or arr.shape[-1] != 16 * k2:
            raise ValueError(f"uint8 codes last dimension must be {16 * k2}, got shape {arr.shape}")
    else:
        raise ValueError(f"codes must have dtype uint8 or int16, got {arr.dtype}")
    arr = arr.reshape(-1, 16 * k2)
    n = arr.shape[0]
    bits = unpack_tile_bits(arr, k)
    total_bits = bits.shape[1]
    if is_pair_codebook(cb):
        ends = (np.arange(128, dtype=np.int64) + 1) * k2
        width = 20
        idx = (ends[:, None] - width + np.arange(width, dtype=np.int64)[None, :]) % total_bits
        shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
        states = (bits[:, idx].astype(np.uint64) << shifts).sum(axis=-1)
        vals = codebook_values(states, cb).reshape(n, 256)
    else:
        step = k2 // 2
        ends = (np.arange(256, dtype=np.int64) + 1) * step
        width = 16
        idx = (ends[:, None] - width + np.arange(width, dtype=np.int64)[None, :]) % total_bits
        shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
        states = (bits[:, idx].astype(np.uint64) << shifts).sum(axis=-1)
        vals = codebook_values(states, cb)
    out = np.empty((n, 256), dtype=np.float32)
    out[:, _TILE_PERM] = vals
    return out.reshape(n, 16, 16)
