"""Torch reference decoder for the kernel tests: a copy of kindlingai/exlr8 loader/exlr8.py's tile decode, kept
self-contained so these tests run from the kernel repo alone. Keep it in step with the loader.

Like the loader, this file follows exllamav3's operations and is under exllamav3's MIT license:
Copyright (c) 2025 Turboderp. The full text is in LICENSE-exllamav3 beside this file."""
import math

import torch

MCG = 0xCBAC1FED
MCG2 = 0xBCA14C51
MUL1 = 0x83DCD12D
PMUL1X = (0x13755EC1, 0xF8D9B559)
C_MUL1 = 0.00676727294921875    # fp16 0x1EEE
D_MUL1 = -10.3828125            # fp16 0xC931
BYTE_SUM = ("mul1", "pmul1x")

def tile_perm():
    """perm[j] = row * 16 + col of the tile element at stream position j (exllamav3's tensor-core order).
    Rows are the input side, columns the output side."""
    perm = []
    for t in range(32):
        r0, c0 = 2 * (t % 4), t // 4
        for r, c in ((r0, c0), (r0 + 1, c0), (r0 + 8, c0), (r0 + 9, c0),
                     (r0, c0 + 8), (r0 + 1, c0 + 8), (r0 + 8, c0 + 8), (r0 + 9, c0 + 8)):
            perm.append(16 * r + c)
    return torch.tensor(perm)


def is_pair(cb):
    """pmcgx, pmul1x and their -f16 forms: one 20-bit state per pair of weights, 2K new bits per state."""
    return cb.removesuffix("-f16") in ("pmcgx", "pmul1x")


def _fp16(v):
    """16-bit patterns in an int64 tensor -> float16"""
    return ((v ^ 0x8000) - 0x8000).to(torch.int16).view(torch.float16)


def _mask(x):
    """mcg's lop3: two fp16 halves in [0.125, 2) from a 32-bit product"""
    return (x & 0x8FFF8FFF) ^ 0x3B603B60


def mul1_byte_sum(states):
    """mul1's hash: the sum of the four bytes of state * 0x83DCD12D, 0 to 1020."""
    x = ((states & 0xFFFF) * MUL1) & 0xFFFFFFFF
    return sum((x >> shift) & 0xFF for shift in (0, 8, 16, 24))


def pmul1x_byte_sums(states):
    """pmul1x's hash: [..., 2], the byte sums of weights 2p and 2p + 1, each 0 to 1020. x1 = w * c1 and x2 = w * c2;
    weight 2p sums x1's two low bytes and x2's two high bytes, weight 2p + 1 the other four."""
    w = states & 0xFFFFF
    x1, x2 = (w * PMUL1X[0]) & 0xFFFFFFFF, (w * PMUL1X[1]) & 0xFFFFFFFF
    b1 = [(x1 >> shift) & 0xFF for shift in (0, 8, 16, 24)]
    b2 = [(x2 >> shift) & 0xFF for shift in (0, 8, 16, 24)]
    return torch.stack([b1[0] + b1[1] + b2[2] + b2[3], b1[2] + b1[3] + b2[0] + b2[1]], -1)


def byte_sum(states, cb):
    """The byte sum of a byte-sum codebook (mul1, pmul1x, either form): [...] for mul1, [..., 2] for pmul1x."""
    return mul1_byte_sum(states) if cb.removesuffix("-f16") == "mul1" else pmul1x_byte_sums(states)


def codebook_f16(states, cb="mcg"):
    """Trellis states -> the codebook's fp16 values, before any rounding. mcg and mul1 take 16-bit states and give one
    value each; pmcgx and pmul1x take 20-bit pair states and give [..., 2], the values of weights 2p and 2p + 1. The
    -f16 forms hash the same way; mul1-f16 and pmul1x-f16 then take a different value (see codebook)."""
    name = cb.removesuffix("-f16")
    if name == "mcg":
        x = _mask(((states & 0xFFFF) * MCG) & 0xFFFFFFFF)
        return _fp16(x & 0xFFFF) + _fp16(x >> 16)
    if name in BYTE_SUM:
        # fp16 0x6400 is 1024.0 and the binade's ulp is 1, so 1024 + byte_sum is exact. The kernel's fused
        # multiply-add rounds once: double here, then fp16, gives the same bits.
        return ((1024 + byte_sum(states, name)).double() * C_MUL1 + D_MUL1).half()
    if name == "pmcgx":
        w = states & 0xFFFFF
        x1, x2 = _mask((w * MCG) & 0xFFFFFFFF), _mask((w * MCG2) & 0xFFFFFFFF)
        # the halves cross: weight 2p is x1's low half plus x2's high half
        return torch.stack([_fp16(x1 & 0xFFFF) + _fp16(x2 >> 16), _fp16(x1 >> 16) + _fp16(x2 & 0xFFFF)], -1)
    raise ValueError(f"unknown codebook {cb!r}")


def codebook(states, cb="mcg"):
    """Trellis states -> fp32 weights: the codebook's fp16 values, then, for every codebook but the -f16 forms, E4M3
    rounding (round to nearest even, saturating). mul1-f16 and pmul1x-f16 are the exact (byte_sum - 510) * C_MUL1."""
    if cb.endswith("-f16") and cb.removesuffix("-f16") in BYTE_SUM:
        # Exact in fp32 (9 by 11 significant bits), and unlike mul1's fp16 multiply-add it lets an fp16 engine keep
        # the integer byte_sum - 510 and apply C_MUL1 with its scales.
        return (byte_sum(states, cb) - 510).float() * C_MUL1
    v = codebook_f16(states, cb).float()
    if cb.endswith("-f16"):
        return v
    # IMPORTANT: round to E4M3 here, even when the output is BF16 or FP32. The encoder rounded every codebook value
    # to E4M3 inside its Viterbi search, so the stored states are the best choice for the rounded values, not the
    # fp16 ones. Skipping the rounding decodes different weights (+2.3% error in the README's measurement).
    return v.clamp(-448, 448).to(torch.float8_e4m3fn).float()


def tile_bits(raw, K):
    """Packed tiles, uint8 [n, 32K] -> each tile's 256K stream bits, int64 [n, 256K]: int16 words, the two words of
    each pair swapped, bits MSB first."""
    n, nw = raw.shape[0], int(16 * K)
    b = raw.reshape(n, nw, 2).long()
    words = (b[..., 0] | (b[..., 1] << 8)).reshape(n, nw // 2, 2).flip(-1).reshape(n, nw)
    return ((words.unsqueeze(-1) >> torch.arange(15, -1, -1, device=raw.device)) & 1).reshape(n, 16 * nw)


def ring_states(bits, ends, width):
    """The width-bit states whose last bit is at stream bit ends - 1, reading the stream as a ring (tail-biting)."""
    idx = (ends.unsqueeze(1) - width + torch.arange(width, device=bits.device)) % bits.shape[1]
    return (bits[:, idx] << torch.arange(width - 1, -1, -1, device=bits.device)).sum(-1)


def decode_tiles(raw, K, cb="mcg"):
    """Packed tiles, uint8 [n, 32K] -> fp32 [n, 16, 16], (input, output) within each tile. K may be a half-integer
    for a pair codebook."""
    n, dev = raw.shape[0], raw.device
    bits = tile_bits(raw, K)
    if is_pair(cb):         # pair p: the 20 bits ending at bit 2K(p + 1)
        vals = codebook(ring_states(bits, (torch.arange(128, device=dev) + 1) * int(2 * K), 20), cb).reshape(n, 256)
    else:                   # value i: the 16 bits ending at bit K(i + 1)
        vals = codebook(ring_states(bits, (torch.arange(256, device=dev) + 1) * int(K), 16), cb)
    out = torch.empty(n, 256, device=dev)
    out[:, tile_perm().to(dev)] = vals
    return out.view(n, 16, 16)


def hadamard(n=128, device="cpu"):
    """Sylvester Hadamard matrix of order n, scaled by 1/sqrt(n)."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h * (1 / math.sqrt(n))).to(device)


def reconstruct(T, suh, svh):
    """W (in, out) = diag(suh) Hb T Hb diag(svh), Hb the block-diagonal 128-block Hadamard. The operations and
    their order are exllamav3's, so the result matches it value for value on the same device."""
    k, n = T.shape
    had = hadamard(128, T.device)
    x = (had @ T.view(-1, 128, n)).view(k, n) * suh.float().unsqueeze(1)
    return (x.view(k, -1, 128) @ had).view(k, n) * svh.float().unsqueeze(0)
