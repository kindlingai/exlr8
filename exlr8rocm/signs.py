"""Deterministic EXLR8 sign vector generators (PIECE.md 'Layer sign vectors').

Reproduces PyTorch's CPU MT19937 + normal_fill_16 Box-Muller draw bit for bit
without requiring PyTorch at runtime.
"""
from __future__ import annotations

import math

import numpy as np

_MT_N = 624
_MT_M = 397
_MATRIX_A = 0x9908B0DF
_UPPER_MASK = 0x80000000
_LOWER_MASK = 0x7FFFFFFF
_PROJ_SEED_OFFSET = {"gate": 1, "up": 2, "down": 3}


class PyTorchMT19937:
    """Exact replica of PyTorch ATen CPU MT19937 + normal_fill_16."""

    def __init__(self, seed: int) -> None:
        s = [0] * _MT_N
        s[0] = int(seed) & 0xFFFFFFFF
        for j in range(1, _MT_N):
            s[j] = (1812433253 * (s[j - 1] ^ (s[j - 1] >> 30)) + j) & 0xFFFFFFFF
        self._state = s
        self._left = 1
        self._next = 0

    def _twist(self) -> None:
        s = self._state
        for j in range(_MT_N - _MT_M):
            y = (s[j] & _UPPER_MASK) | (s[j + 1] & _LOWER_MASK)
            s[j] = s[j + _MT_M] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)
        for j in range(_MT_N - _MT_M, _MT_N - 1):
            y = (s[j] & _UPPER_MASK) | (s[j + 1] & _LOWER_MASK)
            s[j] = s[j + (_MT_M - _MT_N)] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)
        y = (s[_MT_N - 1] & _UPPER_MASK) | (s[0] & _LOWER_MASK)
        s[_MT_N - 1] = s[_MT_M - 1] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)
        self._left = _MT_N
        self._next = 0

    def next_u32(self) -> int:
        self._left -= 1
        if self._left == 0:
            self._twist()
        y = self._state[self._next]
        self._next += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF

    def normal_signs(self, count: int) -> np.ndarray:
        """Draw `count` standard normals via normal_fill_16 in float32 and map v < 0 ? -1 : +1 (int8)."""
        if count <= 0 or count % 16 != 0:
            raise ValueError(f"sign count must be a positive multiple of 16, got {count}")
        raw = np.fromiter((self.next_u32() & 0xFFFFFF for _ in range(count)), dtype=np.uint32, count=count)
        u = (raw.astype(np.float32) * np.float32(1.0 / (1 << 24))).reshape(-1, 16)
        u1 = np.float32(1.0) - u[:, :8]
        u2 = u[:, 8:]
        # Compute radius and theta in float32 so boundary u2 values (0.25, 0.5, 0.75)
        # match PyTorch CPU normal_fill_16<float> bit-for-bit.
        radius = np.sqrt(np.float32(-2.0) * np.log(u1))
        theta = np.float32(2.0 * math.pi) * u2
        v0 = radius * np.cos(theta)
        v1 = radius * np.sin(theta)
        out = np.empty((u.shape[0], 16), dtype=np.int8)
        out[:, :8] = np.where(v0 < np.float32(0.0), np.int8(-1), np.int8(1))
        out[:, 8:] = np.where(v1 < np.float32(0.0), np.int8(-1), np.int8(1))
        return out.reshape(count)


def layer_signs(layer: int, hidden_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Return deterministic (signs.in, signs.out) int8 [H] for decoder layer L (PIECE.md)."""
    if hidden_size <= 0 or hidden_size % 128 != 0:
        raise ValueError(f"hidden_size must be a positive multiple of 128, got {hidden_size}")
    rng = PyTorchMT19937(1234 + int(layer))
    signs_in = rng.normal_signs(hidden_size)
    signs_out = rng.normal_signs(hidden_size)
    return signs_in, signs_out


def intermediate_signs(layer: int, expert: int, projection: str, intermediate_size: int) -> np.ndarray:
    """Return deterministic per-expert intermediate signs int8 [I] folded into svh/suh (PIECE.md)."""
    if projection not in _PROJ_SEED_OFFSET:
        raise ValueError(f"unknown projection {projection!r}")
    if intermediate_size <= 0 or intermediate_size % 128 != 0:
        raise ValueError(f"intermediate_size must be a positive multiple of 128, got {intermediate_size}")
    seed = 100003 * int(layer) + 1009 * int(expert) + _PROJ_SEED_OFFSET[projection]
    return PyTorchMT19937(seed).normal_signs(intermediate_size)
