"""CUDA kernels for exlr8 trellis-coded weights (FORMAT.md in kindlingai/exlr8).

A coded matrix W (in, out) is stored as 16 x 16 tiles, `codes` uint8 [in / 16, out / 16, 32 K], with the input
and output side vectors `suh` [in] and `svh` [out]:

    W = diag(suh) . Hb . T . Hb . diag(svh)        the HF weight is W.T

where T is the decoded tile grid and Hb the block-diagonal 128 x 128 Sylvester Hadamard scaled 1 / sqrt(128).
`expert_codes` turns the per-unit byte runs of an exlr8 expert file into this layout.
"""
from typing import Optional

import torch

from ._ops import ops

CODEBOOKS = {"mcg": 0, "mul1": 1, "pmcgx": 2, "pmul1x": 3}
PAIR = ("pmcgx", "pmul1x")
MATVEC_ROWS = 8     # linear() decodes on the fly up to this many rows of x, and dequantizes above it


def codebook_id(codebook: str) -> int:
    """The kernels' id for a codebook name: mcg, mul1, pmcgx, pmul1x, or any of them with -f16."""
    base = codebook.removesuffix("-f16")
    if base not in CODEBOOKS:
        raise ValueError(f"unknown codebook {codebook!r}")
    return CODEBOOKS[base] | (4 if codebook.endswith("-f16") else 0)


def _k2(K: float, codebook: str) -> int:
    """2K, after FORMAT.md "Widths": E4M3 codebooks stop at K5, -f16 at K6, and only pair codebooks take halves."""
    base = codebook.removesuffix("-f16")
    top = 6 if codebook.endswith("-f16") else 5
    step = 0.5 if base in PAIR else 1
    if not (step <= K <= top and float(K / step).is_integer()):
        raise ValueError(f"codebook {codebook} has no width K{K}")
    return int(round(2 * K))


def _codes(codes: torch.Tensor, K: float, codebook: str):
    k2 = _k2(K, codebook)
    if codes.dtype != torch.uint8 or codes.dim() != 3 or codes.shape[2] != 16 * k2:
        raise ValueError(f"codes must be uint8 [in / 16, out / 16, {16 * k2}] for K{K}, got "
                         f"{codes.dtype} {tuple(codes.shape)}")
    return codes.contiguous(), k2, codebook_id(codebook)


def decode(codes: torch.Tensor, K: float, codebook: str = "mcg") -> torch.Tensor:
    """The tile grid T, float32 (in, out), before the rotation and scales."""
    codes, k2, cb = _codes(codes, K, codebook)
    out = torch.empty(16 * codes.shape[0], 16 * codes.shape[1], dtype=torch.float32, device=codes.device)
    ops.decode(out, codes, k2, cb)
    return out


def decode_tiles(raw: torch.Tensor, K: float, codebook: str = "mcg") -> torch.Tensor:
    """Packed tiles, uint8 [n, 32 K] -> float32 [n, 16, 16], (input, output) within each tile."""
    return decode(raw.view(raw.shape[0], 1, -1), K, codebook).view(-1, 16, 16)


def hadamard_128(x: torch.Tensor, pre: Optional[torch.Tensor] = None,
                 post: Optional[torch.Tensor] = None) -> torch.Tensor:
    """H128(x * pre) * post on every 128-element block of the last dimension, in float32."""
    x = x.contiguous()
    out = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    ops.had128(out, x, None if pre is None else pre.float().contiguous(),
               None if post is None else post.float().contiguous())
    return out


def dequantize(codes: torch.Tensor, K: float, codebook: str, suh: torch.Tensor, svh: torch.Tensor,
               dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """W (in, out) = diag(suh) Hb T Hb diag(svh). The HF weight is the transpose."""
    T = decode(codes, K, codebook)
    rows = hadamard_128(T.t(), post=suh).t()            # Hb T, then the input-side scale per row
    return hadamard_128(rows, post=svh).to(dtype)       # then T Hb and the output-side scale per column


def linear(x: torch.Tensor, codes: torch.Tensor, K: float, codebook: str, suh: torch.Tensor,
           svh: torch.Tensor) -> torch.Tensor:
    """x @ W for x [..., in], without building W: y = H128(H128(x * suh) @ T) * svh.

    Up to MATVEC_ROWS rows decode the tiles inside the product. More rows decode T once and use a dense matmul.
    """
    codes, k2, cb = _codes(codes, K, codebook)
    n_in, n_out = 16 * codes.shape[0], 16 * codes.shape[1]
    if x.shape[-1] != n_in:
        raise ValueError(f"x has {x.shape[-1]} features, the codes take {n_in}")
    lead = x.shape[:-1]
    x2 = x.reshape(-1, n_in)
    xr = hadamard_128(x2, pre=suh)
    if x2.shape[0] <= MATVEC_ROWS:
        y = torch.empty(x2.shape[0], n_out, dtype=torch.float32, device=x.device)
        ops.matvec(y, xr, codes, k2, cb)
    else:
        T = torch.empty(n_in, n_out, dtype=torch.float32, device=x.device)
        ops.decode(T, codes, k2, cb)
        mm = x.dtype if x.dtype in (torch.float16, torch.bfloat16) else torch.float32
        y = (xr.to(mm) @ T.to(mm)).float()
    return hadamard_128(y, post=svh).to(x.dtype).reshape(*lead, n_out)


def expert_codes(units: torch.Tensor, proj: str, K: float) -> torch.Tensor:
    """One expert projection's units, uint8 [U, B] (B = H 16 K, FORMAT.md "Tiles"), as codes [in / 16, out / 16, 32 K].

    gate and up units hold tiles [k16][c = 0..7] for output columns 128u..128u+127. down units hold tiles
    [b][r = 0..7][c = 0..7] for input rows 128u..128u+127 and output column block b.
    """
    tile = int(32 * K)
    U = units.shape[0]
    t = units.reshape(U, -1, tile)
    if proj in ("gate", "up"):
        return t.view(U, -1, 8, tile).permute(1, 0, 2, 3).reshape(-1, 8 * U, tile).contiguous()
    if proj == "down":
        return t.view(U, -1, 8, 8, tile).permute(0, 2, 1, 3, 4).reshape(8 * U, -1, tile).contiguous()
    raise ValueError(f"unknown projection {proj!r}")


__all__ = ["CODEBOOKS", "codebook_id", "decode", "decode_tiles", "dequantize", "expert_codes", "hadamard_128",
           "linear"]
