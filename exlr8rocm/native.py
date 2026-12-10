"""Native ROCm HIP / C++ CPU encoder bridge with pure-NumPy reference fallback.

Loads libexlr8_rocm_enc.so (compiled for ROCm 7.x / gfx1201 with hipBLAS +
hipSOLVER) or libexlr8_cpu_enc.so via ctypes. When neither shared library is
present (for example in a pure-Python test environment), seamlessly executes
the exact same algorithms in pure NumPy.
"""
from __future__ import annotations

import ctypes
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .codebook import (
    _TILE_PERM,
    check_width,
    codebook_id,
    codebook_values,
    decode_tiles as numpy_decode_tiles,
    hadamard_128 as numpy_hadamard_128,
    is_pair_codebook,
    pack_tile_states,
)
from .hessian import cholesky_ldlq_factor_numpy


class _CBackendInfo(ctypes.Structure):
    _fields_ = [
        ("backend", ctypes.c_char * 16),
        ("device", ctypes.c_char * 128),
        ("arch", ctypes.c_char * 32),
        ("warp_size", ctypes.c_int32),
        ("compute_units", ctypes.c_int32),
    ]


@dataclass(frozen=True)
class BackendInfo:
    backend: str      # "rocm", "cpu", or "numpy"
    device: str
    arch: str
    warp_size: int
    compute_units: int
    library_path: str | None = None


class NativeEncoderBackend:
    """Wrapper around the exlr8_rocm_enc.h C ABI shared library."""

    def __init__(self, lib_path: str | Path) -> None:
        self.lib_path = str(Path(lib_path).resolve())
        lib = ctypes.CDLL(self.lib_path)

        lib.exlr8_enc_backend_info.argtypes = [ctypes.POINTER(_CBackendInfo)]
        lib.exlr8_enc_backend_info.restype = ctypes.c_int32

        lib.exlr8_enc_decode_tiles.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.exlr8_enc_decode_tiles.restype = ctypes.c_int32

        lib.exlr8_enc_encode_tiles.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.exlr8_enc_encode_tiles.restype = ctypes.c_int32

        lib.exlr8_enc_hadamard_128.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.exlr8_enc_hadamard_128.restype = ctypes.c_int32

        lib.exlr8_enc_cholesky_ldlq_factor.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.exlr8_enc_cholesky_ldlq_factor.restype = ctypes.c_int32

        lib.exlr8_enc_ldlq_quantize.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        lib.exlr8_enc_ldlq_quantize.restype = ctypes.c_int32

        self._lib = lib
        raw_info = _CBackendInfo()
        rc = self._lib.exlr8_enc_backend_info(ctypes.byref(raw_info))
        if rc != 0:
            raise RuntimeError(f"{self.lib_path}: exlr8_enc_backend_info failed with rc={rc}")
        self.info = BackendInfo(
            backend=raw_info.backend.decode("utf-8", errors="replace"),
            device=raw_info.device.decode("utf-8", errors="replace"),
            arch=raw_info.arch.decode("utf-8", errors="replace"),
            warp_size=int(raw_info.warp_size),
            compute_units=int(raw_info.compute_units),
            library_path=self.lib_path,
        )

    def decode_tiles(self, raw: np.ndarray, k: float, codebook: str) -> np.ndarray:
        k2 = check_width(k, codebook)
        cb = codebook_id(codebook)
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
        arr = np.ascontiguousarray(arr.reshape(-1, 16 * k2), dtype=np.uint8)
        n_tiles = int(arr.shape[0])
        out = np.empty((n_tiles, 16, 16), dtype=np.float32)
        rc = self._lib.exlr8_enc_decode_tiles(arr.ctypes.data, n_tiles, k2, cb, out.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"exlr8_enc_decode_tiles failed with rc={rc}")
        return out

    def encode_tiles(
        self,
        tiles: np.ndarray,
        k: float,
        codebook: str,
        *,
        refine: Sequence[int] = (),
        beam_width: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k2 = check_width(k, codebook)
        cb = codebook_id(codebook)
        src_in = np.ascontiguousarray(tiles, dtype=np.float32)
        if src_in.ndim < 2 or src_in.shape[-2:] != (16, 16):
            raise ValueError(f"tiles must have trailing shape (16, 16), got {src_in.shape}")
        src = src_in.reshape(-1, 16, 16)
        n_tiles = int(src.shape[0])
        codes = np.empty((n_tiles, 8 * k2), dtype=np.int16)
        decoded = np.empty((n_tiles, 16, 16), dtype=np.float32)
        mse = np.empty((n_tiles,), dtype=np.float32)
        ref_arr = np.ascontiguousarray(list(refine), dtype=np.int32)
        if ref_arr.ndim != 1:
            raise ValueError(f"refine must be 1-D, got shape {ref_arr.shape}")
        ref_ptr = ref_arr.ctypes.data if ref_arr.size else None
        rc = self._lib.exlr8_enc_encode_tiles(
            src.ctypes.data,
            n_tiles,
            k2,
            cb,
            ref_ptr,
            int(ref_arr.size),
            int(beam_width),
            codes.ctypes.data,
            decoded.ctypes.data,
            mse.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"exlr8_enc_encode_tiles failed with rc={rc}")
        return codes, decoded, mse

    def hadamard_128(
        self, x: np.ndarray, pre: np.ndarray | None = None, post: np.ndarray | None = None
    ) -> np.ndarray:
        arr = np.ascontiguousarray(x, dtype=np.float32)
        if arr.ndim < 1:
            raise ValueError(f"hadamard_128 input must have at least 1 dimension, got shape {arr.shape}")
        orig_shape = arr.shape
        cols = int(orig_shape[-1])
        if cols <= 0 or cols % 128 != 0:
            raise ValueError(f"hadamard_128 last dimension must be a positive multiple of 128, got {cols}")
        rows = int(arr.size // cols)
        pre_arr = None if pre is None else np.ascontiguousarray(pre, dtype=np.float32)
        if pre_arr is not None and (pre_arr.ndim != 1 or pre_arr.shape != (cols,)):
            raise ValueError(f"hadamard_128 pre scale must have shape ({cols},), got {pre_arr.shape}")
        post_arr = None if post is None else np.ascontiguousarray(post, dtype=np.float32)
        if post_arr is not None and (post_arr.ndim != 1 or post_arr.shape != (cols,)):
            raise ValueError(f"hadamard_128 post scale must have shape ({cols},), got {post_arr.shape}")
        out = np.empty_like(arr)
        rc = self._lib.exlr8_enc_hadamard_128(
            arr.ctypes.data,
            rows,
            cols,
            None if pre_arr is None else pre_arr.ctypes.data,
            None if post_arr is None else post_arr.ctypes.data,
            out.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"exlr8_enc_hadamard_128 failed with rc={rc}")
        return out.reshape(orig_shape)

    def cholesky_ldlq_factor(self, h: np.ndarray, sigma_init: float = 0.025) -> tuple[np.ndarray, float]:
        mat = np.ascontiguousarray(h, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] <= 0 or mat.shape[0] % 16 != 0:
            raise ValueError(f"Hessian must be a non-empty square 2-D matrix with dim % 16 == 0, got {mat.shape}")
        dim = int(mat.shape[0])
        out = np.empty((dim, dim), dtype=np.float32)
        sigma_used = ctypes.c_float(0.0)
        rc = self._lib.exlr8_enc_cholesky_ldlq_factor(
            mat.ctypes.data, dim, ctypes.c_float(float(sigma_init)), out.ctypes.data, ctypes.byref(sigma_used)
        )
        if rc != 0:
            raise RuntimeError(f"exlr8_enc_cholesky_ldlq_factor failed with rc={rc}")
        return out, float(sigma_used.value)

    def ldlq_quantize(
        self,
        t_orig: np.ndarray,
        l_tilde: np.ndarray | None,
        k: float,
        codebook: str,
        *,
        refine: Sequence[int] = (),
        beam_width: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        k2 = check_width(k, codebook)
        cb = codebook_id(codebook)
        t = np.ascontiguousarray(t_orig, dtype=np.float32)
        if t.ndim != 2 or t.shape[0] <= 0 or t.shape[1] <= 0 or t.shape[0] % 16 != 0 or t.shape[1] % 16 != 0:
            raise ValueError(f"t_orig must be 2-D with positive dims divisible by 16, got {t.shape}")
        k_in, n_out = int(t.shape[0]), int(t.shape[1])
        l_arr = None if l_tilde is None else np.ascontiguousarray(l_tilde, dtype=np.float32)
        if l_arr is not None and (l_arr.ndim != 2 or l_arr.shape != (k_in, k_in)):
            raise ValueError(f"l_tilde must have exact shape ({k_in}, {k_in}), got {l_arr.shape}")
        ref_arr = np.ascontiguousarray(list(refine), dtype=np.int32)
        if ref_arr.ndim != 1:
            raise ValueError(f"refine must be 1-D, got shape {ref_arr.shape}")
        ref_ptr = ref_arr.ctypes.data if ref_arr.size else None
        codes = np.empty((k_in // 16, n_out // 16, 8 * k2), dtype=np.int16)
        t_hat = np.empty((k_in, n_out), dtype=np.float32)
        rc = self._lib.exlr8_enc_ldlq_quantize(
            t.ctypes.data,
            None if l_arr is None else l_arr.ctypes.data,
            k_in,
            n_out,
            k2,
            cb,
            ref_ptr,
            int(ref_arr.size),
            int(beam_width),
            codes.ctypes.data,
            t_hat.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"exlr8_enc_ldlq_quantize failed with rc={rc}")
        return codes, t_hat


class NumpyReferenceBackend:
    """Pure-NumPy reference Viterbi + Cholesky LDLQ fallback (zero compiled deps)."""

    def __init__(self) -> None:
        self.info = BackendInfo(
            backend="numpy",
            device="NumPy CPU reference",
            arch="host",
            warp_size=0,
            compute_units=1,
            library_path=None,
        )
        self._lut16_cache: dict[str, np.ndarray] = {}

    def _lut16(self, codebook: str) -> np.ndarray:
        lut = self._lut16_cache.get(codebook)
        if lut is None:
            lut = codebook_values(np.arange(65536, dtype=np.uint64), codebook).astype(np.float32)
            self._lut16_cache[codebook] = lut
        return lut

    def decode_tiles(self, raw: np.ndarray, k: float, codebook: str) -> np.ndarray:
        return numpy_decode_tiles(raw, k, codebook)

    def hadamard_128(
        self, x: np.ndarray, pre: np.ndarray | None = None, post: np.ndarray | None = None
    ) -> np.ndarray:
        return numpy_hadamard_128(x, pre=pre, post=post)

    def cholesky_ldlq_factor(self, h: np.ndarray, sigma_init: float = 0.025) -> tuple[np.ndarray, float]:
        return cholesky_ldlq_factor_numpy(h, sigma_init=sigma_init)

    def _single16_beam_pass(
        self, stream_target: np.ndarray, step_bits: int, lut: np.ndarray, pin_state: int, beam_width: int
    ) -> np.ndarray:
        n_emit = 1 << step_bits
        state_mask = 0xFFFF
        tail_steps = (16 + step_bits - 1) // step_bits
        emit_arr = np.arange(n_emit, dtype=np.uint32)
        if pin_state < 0:
            init_n = min(beam_width, 512)
            cur_states = ((np.arange(init_n, dtype=np.uint32) * np.uint32(40503)) & np.uint32(state_mask))
            cur_costs = np.zeros(init_n, dtype=np.float32)
        else:
            cur_states = np.array([pin_state & state_mask], dtype=np.uint32)
            cur_costs = np.zeros(1, dtype=np.float32)

        history_states: list[np.ndarray] = []
        history_prev: list[np.ndarray] = []
        for step in range(256):
            tgt = np.float32(stream_target[step])
            rem_after = 255 - step
            if pin_state >= 0 and rem_after < tail_steps:
                shift_from_end = rem_after * step_bits
                fixed_bits = min(step_bits, 16 - shift_from_end)
                free_bits = step_bits - fixed_bits
                fixed_val = (pin_state >> shift_from_end) & ((1 << fixed_bits) - 1)
                emits = (np.arange(1 << free_bits, dtype=np.uint32) << np.uint32(fixed_bits)) | np.uint32(fixed_val)
            else:
                emits = emit_arr
            cand_states = (((cur_states[:, None] << np.uint32(step_bits)) | emits[None, :]) & np.uint32(state_mask)).reshape(-1)
            cand_prev = np.repeat(np.arange(cur_states.size, dtype=np.int32), emits.size)
            diff = lut[cand_states] - tgt
            cand_costs = np.repeat(cur_costs, emits.size) + diff * diff

            order = np.lexsort((cand_costs, cand_states))
            s_sorted = cand_states[order]
            c_sorted = cand_costs[order]
            p_sorted = cand_prev[order]
            unique_mask = np.empty(s_sorted.size, dtype=bool)
            unique_mask[0] = True
            if s_sorted.size > 1:
                unique_mask[1:] = s_sorted[1:] != s_sorted[:-1]
            u_states = s_sorted[unique_mask]
            u_costs = c_sorted[unique_mask]
            u_prev = p_sorted[unique_mask]
            if u_costs.size > beam_width:
                top_idx = np.argpartition(u_costs, beam_width)[:beam_width]
                u_states, u_costs, u_prev = u_states[top_idx], u_costs[top_idx], u_prev[top_idx]
            cur_states, cur_costs = u_states, u_costs
            history_states.append(u_states)
            history_prev.append(u_prev)

        best_i = int(np.argmin(cur_costs))
        if pin_state < 0:
            return np.array([cur_states[best_i]], dtype=np.uint32)
        states = np.empty(256, dtype=np.uint32)
        idx = best_i
        for step in range(255, -1, -1):
            states[step] = history_states[step][idx]
            idx = int(history_prev[step][idx])
        return states

    def _encode_single16_tile(
        self, stream_target: np.ndarray, k: float, codebook: str, beam_width: int = 0
    ) -> tuple[np.ndarray, np.ndarray, float]:
        step_bits = int(round(k))
        n_preds = 1 << step_bits
        shift_hi = 16 - step_bits
        lut = self._lut16(codebook)
        if beam_width > 0:
            pin_state = int(self._single16_beam_pass(stream_target, step_bits, lut, -1, beam_width)[0])
            states = self._single16_beam_pass(stream_target, step_bits, lut, pin_state, beam_width)
        else:
            n_states = 65536
            s_all = np.arange(n_states, dtype=np.int32)
            base_prev = s_all >> step_bits
            preds = np.stack([base_prev | (p << shift_hi) for p in range(n_preds)], axis=0)

            cost = np.zeros(n_states, dtype=np.float32)
            for step in range(256):
                cand = cost[preds]
                best_prev = cand.min(axis=0)
                diff = lut - stream_target[step]
                cost = best_prev + diff * diff
            pin_state = int(np.argmin(cost))

            cost = np.full(n_states, np.float32(1e30), dtype=np.float32)
            cost[pin_state] = np.float32(0.0)
            backptr = np.empty((256, n_states), dtype=np.uint8)
            for step in range(256):
                cand = cost[preds]
                best_p = np.argmin(cand, axis=0).astype(np.uint8)
                best_prev = cand[best_p, s_all]
                diff = lut - stream_target[step]
                cost = best_prev + diff * diff
                backptr[step] = best_p

            states = np.empty(256, dtype=np.uint32)
            cur = pin_state
            for step in range(255, -1, -1):
                states[step] = cur
                p = int(backptr[step, cur])
                cur = (cur >> step_bits) | (p << shift_hi)

        codes = pack_tile_states(states, k, codebook)
        vals = lut[states]
        decoded = np.empty(256, dtype=np.float32)
        decoded[_TILE_PERM] = vals
        mse = float(np.sum((vals.astype(np.float64) - stream_target.astype(np.float64)) ** 2))
        return codes, decoded.reshape(16, 16), mse

    def _pair20_beam_pass(
        self,
        stream_target: np.ndarray,
        k2: int,
        codebook: str,
        start_step: int,
        pin_state: int,
        beam_width: int,
    ) -> tuple[np.ndarray, float]:
        step_bits = k2
        n_emit = 1 << step_bits
        state_mask = 0xFFFFF
        tail_steps = (20 + step_bits - 1) // step_bits
        emit_arr = np.arange(n_emit, dtype=np.uint32)

        if pin_state < 0:
            init_n = min(beam_width, 512)
            cur_states = ((np.arange(init_n, dtype=np.uint64) * np.uint64(2654435761)) & np.uint64(state_mask)).astype(
                np.uint32
            )
            cur_costs = np.zeros(init_n, dtype=np.float32)
        else:
            cur_states = np.array([pin_state & state_mask], dtype=np.uint32)
            cur_costs = np.zeros(1, dtype=np.float32)

        history_states: list[np.ndarray] = []
        history_prev: list[np.ndarray] = []

        for t in range(128):
            step = (start_step + t) & 127
            t0 = np.float32(stream_target[2 * step])
            t1 = np.float32(stream_target[2 * step + 1])
            rem_after = 127 - t
            if pin_state >= 0 and rem_after < tail_steps:
                shift_from_end = rem_after * step_bits
                fixed_bits = min(step_bits, 20 - shift_from_end)
                free_bits = step_bits - fixed_bits
                fixed_mask = (1 << fixed_bits) - 1
                fixed_val = (pin_state >> shift_from_end) & fixed_mask
                emits = ((np.arange(1 << free_bits, dtype=np.uint32) << np.uint32(fixed_bits)) | np.uint32(fixed_val))
            else:
                emits = emit_arr

            cand_states = (((cur_states[:, None] << np.uint32(step_bits)) | emits[None, :]) & np.uint32(state_mask)).reshape(-1)
            cand_prev = np.repeat(np.arange(cur_states.size, dtype=np.int32), emits.size)
            vals = codebook_values(cand_states, codebook).astype(np.float32)
            emit_cost = (vals[:, 0] - t0) ** 2 + (vals[:, 1] - t1) ** 2
            cand_costs = np.repeat(cur_costs, emits.size) + emit_cost

            # Sort by (state, cost) to deduplicate keeping lowest cost per state.
            order = np.lexsort((cand_costs, cand_states))
            s_sorted = cand_states[order]
            c_sorted = cand_costs[order]
            p_sorted = cand_prev[order]
            unique_mask = np.empty(s_sorted.size, dtype=bool)
            unique_mask[0] = True
            if s_sorted.size > 1:
                unique_mask[1:] = s_sorted[1:] != s_sorted[:-1]
            u_states = s_sorted[unique_mask]
            u_costs = c_sorted[unique_mask]
            u_prev = p_sorted[unique_mask]

            if u_costs.size > beam_width:
                top_idx = np.argpartition(u_costs, beam_width)[:beam_width]
                u_states = u_states[top_idx]
                u_costs = u_costs[top_idx]
                u_prev = u_prev[top_idx]

            cur_states = u_states
            cur_costs = u_costs
            history_states.append(u_states)
            history_prev.append(u_prev)

        best_i = int(np.argmin(cur_costs))
        best_cost = float(cur_costs[best_i])
        if pin_state < 0:
            return np.array([cur_states[best_i]], dtype=np.uint32), best_cost

        states = np.empty(128, dtype=np.uint32)
        idx = best_i
        for t in range(127, -1, -1):
            step = (start_step + t) & 127
            states[step] = history_states[t][idx]
            idx = int(history_prev[t][idx])
        return states, best_cost

    def _encode_pair20_tile(
        self,
        stream_target: np.ndarray,
        k: float,
        codebook: str,
        refine: Sequence[int],
        beam_width: int,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        k2 = check_width(k, codebook)
        bw = beam_width if beam_width > 0 else 256
        pin_vec, _ = self._pair20_beam_pass(stream_target, k2, codebook, 0, -1, bw)
        pin_state = int(pin_vec[0])
        best_states, best_cost = self._pair20_beam_pass(stream_target, k2, codebook, 0, pin_state, bw)
        for r in refine:
            if 0 < r < 128:
                cut_pin = int(best_states[(r + 127) & 127])
                cand_states, cand_cost = self._pair20_beam_pass(stream_target, k2, codebook, r, cut_pin, bw)
                if cand_cost < best_cost:
                    best_states, best_cost = cand_states, cand_cost

        codes = pack_tile_states(best_states, k, codebook)
        vals = codebook_values(best_states, codebook).astype(np.float32).reshape(256)
        decoded = np.empty(256, dtype=np.float32)
        decoded[_TILE_PERM] = vals
        mse = float(np.sum((vals.astype(np.float64) - stream_target.astype(np.float64)) ** 2))
        return codes, decoded.reshape(16, 16), mse

    def encode_tiles(
        self,
        tiles: np.ndarray,
        k: float,
        codebook: str,
        *,
        refine: Sequence[int] = (),
        beam_width: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k2 = check_width(k, codebook)
        src_in = np.ascontiguousarray(tiles, dtype=np.float32)
        if src_in.ndim < 2 or src_in.shape[-2:] != (16, 16):
            raise ValueError(f"tiles must have trailing shape (16, 16), got {src_in.shape}")
        src = src_in.reshape(-1, 16, 16)
        n_tiles = int(src.shape[0])
        codes = np.empty((n_tiles, 8 * k2), dtype=np.int16)
        decoded = np.empty((n_tiles, 16, 16), dtype=np.float32)
        mse = np.empty((n_tiles,), dtype=np.float32)
        pair = is_pair_codebook(codebook)
        for idx in range(n_tiles):
            stream_target = src[idx].reshape(256)[_TILE_PERM]
            if pair:
                c, d, e = self._encode_pair20_tile(stream_target, k, codebook, refine, beam_width)
            else:
                c, d, e = self._encode_single16_tile(stream_target, k, codebook, beam_width=beam_width)
            codes[idx] = c
            decoded[idx] = d
            mse[idx] = e
        return codes, decoded, mse

    def ldlq_quantize(
        self,
        t_orig: np.ndarray,
        l_tilde: np.ndarray | None,
        k: float,
        codebook: str,
        *,
        refine: Sequence[int] = (),
        beam_width: int = 0,
    ) -> tuple[np.ndarray, np.ndarray]:
        k2 = check_width(k, codebook)
        t = np.ascontiguousarray(t_orig, dtype=np.float32)
        if t.ndim != 2 or t.shape[0] <= 0 or t.shape[1] <= 0 or t.shape[0] % 16 != 0 or t.shape[1] % 16 != 0:
            raise ValueError(f"t_orig must be 2-D with positive dims divisible by 16, got {t.shape}")
        k_in, n_out = int(t.shape[0]), int(t.shape[1])
        if l_tilde is not None:
            l_arr = np.ascontiguousarray(l_tilde, dtype=np.float32)
            if l_arr.ndim != 2 or l_arr.shape != (k_in, k_in):
                raise ValueError(f"l_tilde must have exact shape ({k_in}, {k_in}), got {l_arr.shape}")
            l_tilde = l_arr
        n_row_blocks = k_in // 16
        n_col_blocks = n_out // 16
        t_eff = t.copy()
        codes = np.empty((n_row_blocks, n_col_blocks, 8 * k2), dtype=np.int16)
        t_hat = np.empty((k_in, n_out), dtype=np.float32)
        for blk in range(n_row_blocks - 1, -1, -1):
            r0, r1 = 16 * blk, 16 * (blk + 1)
            block_tiles = t_eff[r0:r1].reshape(16, n_col_blocks, 16).transpose(1, 0, 2)
            c, dec, _ = self.encode_tiles(block_tiles, k, codebook, refine=refine, beam_width=beam_width)
            codes[blk] = c
            hat_blk = dec.transpose(1, 0, 2).reshape(16, n_out)
            t_hat[r0:r1] = hat_blk
            if l_tilde is not None and r0 > 0:
                delta_blk = t[r0:r1] - hat_blk
                t_eff[:r0] += l_tilde[r0:r1, :r0].T @ delta_blk
        return codes, t_hat


def _candidate_library_paths(name: str) -> list[Path]:
    paths: list[Path] = []
    env_dir = os.environ.get("EXLR8_ROCM_LIB_DIR")
    if env_dir:
        paths.append(Path(env_dir) / name)
    repo_root = Path(__file__).resolve().parent.parent
    for rel in (
        Path("kernels/exlr8_hip/build"),
        Path("build/exlr8_hip"),
        Path("exlr8rocm"),
        Path("/usr/local/lib"),
    ):
        base = rel if rel.is_absolute() else (repo_root / rel)
        paths.append(base / name)
    return paths


def load_backend(
    preferred: str = "auto",
    *,
    library_path: str | Path | None = None,
) -> NativeEncoderBackend | NumpyReferenceBackend:
    """Load the requested encoder backend ('auto', 'rocm', 'cpu', or 'numpy')."""
    if library_path is not None:
        return NativeEncoderBackend(library_path)

    env_lib = os.environ.get("EXLR8_ROCM_ENC_LIB")
    if env_lib and preferred in ("auto", "rocm", "cpu"):
        return NativeEncoderBackend(env_lib)

    if preferred == "numpy":
        return NumpyReferenceBackend()

    if preferred in ("auto", "rocm"):
        for cand in _candidate_library_paths("libexlr8_rocm_enc.so"):
            if cand.is_file():
                try:
                    return NativeEncoderBackend(cand)
                except (OSError, RuntimeError):
                    if preferred == "rocm":
                        raise
        if preferred == "rocm":
            raise RuntimeError(
                "ROCm encoder library libexlr8_rocm_enc.so not found or no ROCm GPU available; "
                "build kernels/exlr8_hip with -DEXLR8_ROCM=ON or pass --backend cpu"
            )

    if preferred in ("auto", "cpu"):
        for cand in _candidate_library_paths("libexlr8_cpu_enc.so"):
            if cand.is_file():
                return NativeEncoderBackend(cand)
        return NumpyReferenceBackend()

    raise ValueError(f"unknown backend {preferred!r}; expected 'auto', 'rocm', 'cpu', or 'numpy'")
