"""End-to-end EXLR8 expert slot quantization encoder (rotation, GSS, LDLQ, Viterbi).

Follows README.md, FORMAT.md, HESSIAN.md, and PIECE.md so every encoded slot
reconstructs accurately through loader/exlr8.py and passes Campfire/feeder C5/C6 checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Mapping, Sequence

import numpy as np

from .codebook import check_width, hadamard_128, is_pair_codebook, reconstruct, width_key
from .hessian import ExpertHessian, RegularizedHessians, SharedHessian, regularize_hessians
from .native import NativeEncoderBackend, NumpyReferenceBackend, load_backend
from .signs import intermediate_signs, layer_signs

_F16_MIN_POS = np.float32(1e-4)
_F16_MAX_POS = np.float32(60000.0)
_PHI_INV = (math.sqrt(5.0) - 1.0) / 2.0


@dataclass(frozen=True)
class EncodeConfig:
    """Resolved per-slot encode settings matching Campfire claim.encode."""

    layer: int
    expert: int
    shared: bool
    hidden_size: int
    intermediate_size: int
    routed_experts: int
    widths: tuple[float, ...]
    shared_widths: tuple[float, ...]
    codebooks: Mapping[str, str]          # e.g. {"k2": "mul1", "k3": "mul1", "k4": "mul1"}
    hessian_id: str
    damping: float = 0.025
    refine: tuple[int, ...] = ()
    shrink: float = 8000.0
    shrink_min_erank: float = 200.0
    shrink_skip_layers: str = "3-6"
    hess_min: int = 500
    hess_full: int = 2000
    gss_width: int = 3
    gated: bool = True
    beam_width: int = 0                   # 0 = full-state on GPU / default on CPU
    gss_iters: int = 8                    # golden-section iterations per (width, proj)
    weights_id: str | None = None
    weights_name: str = "unknown"
    swiglu_limit: str = "0"
    encode_args: str = ""
    encoder_commit: str = "0000000"
    encoding: str = "2"

    @property
    def active_widths(self) -> tuple[float, ...]:
        return self.shared_widths if self.shared else self.widths

    @property
    def projections(self) -> tuple[str, ...]:
        return ("gate", "up", "down") if self.gated else ("up", "down")

    def codebook_for_width(self, k: float) -> str:
        wk = f"k{width_key(k)}"
        if wk in self.codebooks:
            return self.codebooks[wk]
        alt = wk.replace(".", "p")
        if alt in self.codebooks:
            return self.codebooks[alt]
        raise KeyError(f"no codebook configured for width {wk!r} in {dict(self.codebooks)}")


@dataclass(frozen=True)
class EncodedProjection:
    """Quantized output for one (width, projection) pair."""

    tiles: np.ndarray               # I16 [in/16, out/16, 16*K]
    intermediate_scale: np.ndarray  # F16 [I] (gate/up svh, down suh)
    hidden_block_scale: np.ndarray  # F16 [H/128] (gate/up su_block, down sv_block)
    gscale: float
    herr: float                     # tr(dW^T H dW) / tr(W^T H W), or NaN in identity mode
    plain_err: float                # ||dW||_F^2 / ||W||_F^2
    sigma_used: float = 0.0         # effective Cholesky retry sigma used (0.0 in identity mode)


@dataclass(frozen=True)
class EncodedSlot:
    """Complete encoded result for one Campfire slot ready for exlr8-v2-job serialization."""

    config: EncodeConfig
    signs_in: np.ndarray            # I8 [H]
    signs_out: np.ndarray           # I8 [H]
    hessians: RegularizedHessians
    backend_device: str
    results: dict[float, dict[str, EncodedProjection]] = field(default_factory=dict)


def _safe_positive_f16(vals: np.ndarray) -> np.ndarray:
    """Clamp scale magnitudes to finite positive F16 values (never zero, NaN, or Inf)."""
    arr = np.asarray(vals, dtype=np.float32)
    arr = np.where(np.isfinite(arr), np.abs(arr), _F16_MIN_POS)
    arr = np.clip(arr, _F16_MIN_POS, _F16_MAX_POS)
    out = arr.astype(np.float16)
    return np.where(out == np.float16(0.0), np.float16(_F16_MIN_POS), out).astype(np.float16)


def _safe_signed_f16(signs: np.ndarray, mags: np.ndarray) -> np.ndarray:
    """Combine ±1 int8 signs with positive magnitudes into finite nonzero F16."""
    pos = _safe_positive_f16(mags)
    return (np.asarray(signs, dtype=np.float32) * pos.astype(np.float32)).astype(np.float16)


def _compute_base_scales(
    w_in_out: np.ndarray,
    proj: str,
    signs_in: np.ndarray,
    signs_out: np.ndarray,
    signs_inter: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute unscaled (in_mag_unit, out_mag_unit) before folding global scale g.

    Returns:
      - For gate/up: (su_block_mag [H/128], svh_f16 [I])
      - For down:    (su_mag [I], sv_block_f16 [H/128])
    """
    w = np.asarray(w_in_out, dtype=np.float32)
    k_in, n_out = w.shape
    if proj in ("gate", "up"):
        n_blocks = k_in // 128
        su_block_mag = np.sqrt(np.mean(w.reshape(n_blocks, 128, n_out) ** 2, axis=(1, 2))).astype(np.float32)
        su_block_mag = np.clip(np.where(np.isfinite(su_block_mag), su_block_mag, _F16_MIN_POS), _F16_MIN_POS, _F16_MAX_POS)
        suh_tmp = signs_in.astype(np.float32) * np.repeat(su_block_mag, 128)
        w1 = w / suh_tmp[:, None]
        sv_mag = np.sqrt(np.mean(w1 ** 2, axis=0)).astype(np.float32)
        svh_f16 = _safe_signed_f16(signs_inter, sv_mag)
        return su_block_mag, svh_f16

    # down projection: (I, H)
    su_mag = np.sqrt(np.mean(w ** 2, axis=1)).astype(np.float32)
    su_mag = np.clip(np.where(np.isfinite(su_mag), su_mag, _F16_MIN_POS), _F16_MIN_POS, _F16_MAX_POS)
    suh_tmp = signs_inter.astype(np.float32) * su_mag
    w1 = w / suh_tmp[:, None]
    n_blocks = n_out // 128
    sv_block_mag = np.sqrt(np.mean(w1.reshape(k_in, n_blocks, 128) ** 2, axis=(0, 2))).astype(np.float32)
    sv_block_f16 = _safe_positive_f16(sv_block_mag)
    return su_mag, sv_block_f16


def _sample_gss_tiles(t_base: np.ndarray, gss_width: int) -> np.ndarray:
    """Extract wrapped diagonal 16x16 tiles for global scale search (PIECE.md `gss_width`)."""
    k16, n16 = t_base.shape[0] // 16, t_base.shape[1] // 16
    w = max(1, min(int(gss_width), n16))
    tiles = []
    for r in range(max(k16, n16)):
        rr = r % k16
        for d in range(w):
            cc = (r + d) % n16
            tiles.append(t_base[16 * rr : 16 * (rr + 1), 16 * cc : 16 * (cc + 1)])
    return np.ascontiguousarray(np.stack(tiles, axis=0), dtype=np.float32)


def _golden_section_scale(
    t_base: np.ndarray,
    k: float,
    codebook: str,
    *,
    gss_width: int,
    gss_iters: int,
    refine: Sequence[int],
    beam_width: int,
    backend: NativeEncoderBackend | NumpyReferenceBackend,
) -> float:
    """Minimize tile reconstruction error over global scale g via golden-section search."""
    sample = _sample_gss_tiles(t_base, gss_width)
    # Use a fast beam during GSS for 20-bit pair codebooks on CPU so GSS stays snappy.
    gss_beam = beam_width if (beam_width > 0 or not is_pair_codebook(codebook)) else (
        0 if backend.info.backend == "rocm" else 64
    )
    gss_ref = () if backend.info.backend != "rocm" else refine

    def eval_scale(g: float) -> float:
        scaled = sample / np.float32(g)
        _, _, mse = backend.encode_tiles(scaled, k, codebook, refine=gss_ref, beam_width=gss_beam)
        # Error in original T units is g^2 * ||T/g - T_hat||^2.
        return float(g * g * float(np.sum(mse, dtype=np.float64)))

    lo, hi = 0.55, 1.85
    c = hi - _PHI_INV * (hi - lo)
    d = lo + _PHI_INV * (hi - lo)
    fc = eval_scale(c)
    fd = eval_scale(d)
    for _ in range(max(1, gss_iters)):
        if fc < fd:
            hi = d
            d = c
            fd = fc
            c = hi - _PHI_INV * (hi - lo)
            fc = eval_scale(c)
        else:
            lo = c
            c = d
            fc = fd
            d = lo + _PHI_INV * (hi - lo)
            fd = eval_scale(d)
    return float(c if fc <= fd else d)


def _rotate_hessian(
    h: np.ndarray,
    suh: np.ndarray,
    backend: NativeEncoderBackend | NumpyReferenceBackend,
) -> np.ndarray:
    """Compute H' = Hb @ diag(suh) @ H @ diag(suh) @ Hb in float32."""
    s = np.asarray(suh, dtype=np.float32)
    hs = h * (s[:, None] * s[None, :])
    # Apply Hb on right (last axis), then transpose, apply Hb on right, transpose back.
    tmp = backend.hadamard_128(hs)
    rot = backend.hadamard_128(np.ascontiguousarray(tmp.T)).T
    return np.ascontiguousarray(0.5 * (rot + rot.T), dtype=np.float32)


def _proxy_error(w_ref: np.ndarray, w_hat: np.ndarray, h: np.ndarray | None) -> tuple[float, float]:
    """Compute (proxy_err, plain_err) per PIECE.md 'Feeder error metrics (C5 / C6)'."""
    dw = (w_hat.astype(np.float64) - w_ref.astype(np.float64))
    w64 = w_ref.astype(np.float64)
    w_norm2 = float(np.sum(w64 * w64))
    plain = float(np.sum(dw * dw)) / w_norm2 if w_norm2 > 0.0 else 0.0
    if h is None:
        return float("nan"), plain
    h64 = h.astype(np.float64)
    # tr(A^T H A) = sum(A * (H @ A))
    num = float(np.sum(dw * (h64 @ dw)))
    den = float(np.sum(w64 * (h64 @ w64)))
    proxy = num / den if den > 0.0 else float("nan")
    return proxy, plain


def encode_projection(
    w_hf: np.ndarray,
    proj: str,
    k: float,
    codebook: str,
    *,
    signs_in: np.ndarray,
    signs_out: np.ndarray,
    signs_inter: np.ndarray,
    h_mat: np.ndarray | None,
    sigma: float,
    gss_width: int,
    gss_iters: int,
    refine: Sequence[int],
    beam_width: int,
    backend: NativeEncoderBackend | NumpyReferenceBackend,
) -> EncodedProjection:
    """Encode a single HF weight matrix (out, in) at width K using codebook."""
    check_width(k, codebook)
    if beam_width <= 0 and is_pair_codebook(codebook) and backend.info.backend != "rocm":
        raise RuntimeError(
            f"exact 20-bit pair codebook {codebook!r} requires a ROCm GPU backend; "
            "refusing silent beam-128 CPU degradation (pass explicit --backend cpu with --beam-width > 0 for testing)"
        )
    # Internal EXLR8 orientation is W (in, out) = W_hf^T.
    w_ref = np.ascontiguousarray(np.asarray(w_hf, dtype=np.float32).T)

    # 1. Base side scales (before folding global scale g into input side).
    in_mag_base, out_f16 = _compute_base_scales(w_ref, proj, signs_in, signs_out, signs_inter)
    if proj in ("gate", "up"):
        suh_base = signs_in.astype(np.float32) * np.repeat(in_mag_base, 128)
        svh_f32 = out_f16.astype(np.float32)
    else:
        suh_base = signs_inter.astype(np.float32) * in_mag_base
        svh_f32 = signs_out.astype(np.float32) * np.repeat(out_f16.astype(np.float32), 128)

    # 2. Rotate normalized matrix into T domain for global scale search:
    #    T_base = Hb @ (W / (suh_base[:, None] * svh_f32[None, :])) @ Hb
    w_norm = w_ref / (suh_base[:, None] * svh_f32[None, :])
    t_base = backend.hadamard_128(np.ascontiguousarray(backend.hadamard_128(w_norm).T)).T

    # 3. Golden-section global scale search (GSS).
    g = _golden_section_scale(
        t_base,
        k,
        codebook,
        gss_width=gss_width,
        gss_iters=gss_iters,
        refine=refine,
        beam_width=beam_width,
        backend=backend,
    )

    # 4. Fold g into F16 stored input scale (gate/up su_block, down suh) and rebuild
    #    exact F32 suh from the quantized F16 tensor so decode has zero scale drift.
    if proj in ("gate", "up"):
        hidden_block_f16 = _safe_positive_f16(in_mag_base * np.float32(g))
        inter_scale_f16 = out_f16
        suh_exact = signs_in.astype(np.float32) * np.repeat(hidden_block_f16.astype(np.float32), 128)
        svh_exact = inter_scale_f16.astype(np.float32)
    else:
        inter_scale_f16 = _safe_signed_f16(signs_inter, in_mag_base * np.float32(g))
        hidden_block_f16 = out_f16
        suh_exact = inter_scale_f16.astype(np.float32)
        svh_exact = signs_out.astype(np.float32) * np.repeat(hidden_block_f16.astype(np.float32), 128)

    w_scaled = w_ref / (suh_exact[:, None] * svh_exact[None, :])
    t_target = np.ascontiguousarray(
        backend.hadamard_128(np.ascontiguousarray(backend.hadamard_128(w_scaled).T)).T,
        dtype=np.float32,
    )

    # 5. Rotate Hessian into T's domain and factorize block-16 LDLQ L_tilde.
    l_tilde: np.ndarray | None = None
    sigma_used = 0.0
    if h_mat is not None:
        h_rot = _rotate_hessian(h_mat, suh_exact, backend)
        l_tilde, sigma_used = backend.cholesky_ldlq_factor(h_rot, sigma_init=sigma)

    # 6. Run block-16 LDLQ + tail-biting Viterbi search.
    eff_beam = beam_width
    eff_refine = refine if is_pair_codebook(codebook) else ()
    codes, t_hat = backend.ldlq_quantize(
        t_target, l_tilde, k, codebook, refine=eff_refine, beam_width=eff_beam
    )

    # 7. Reconstruct W_hat and compute Hessian proxy error.
    w_hat = reconstruct(t_hat, suh_exact, svh_exact)
    herr, plain_err = _proxy_error(w_ref, w_hat, h_mat)
    return EncodedProjection(
        tiles=codes,
        intermediate_scale=inter_scale_f16,
        hidden_block_scale=hidden_block_f16,
        gscale=float(g),
        herr=float(herr),
        plain_err=float(plain_err),
        sigma_used=float(sigma_used),
    )


def encode_slot(
    weights_hf: Mapping[str, np.ndarray],
    config: EncodeConfig,
    *,
    expert_hess: ExpertHessian | None,
    shared_hess: SharedHessian,
    backend: NativeEncoderBackend | NumpyReferenceBackend | None = None,
) -> EncodedSlot:
    """Quantize every required projection and width for one Campfire slot."""
    be = backend if backend is not None else load_backend("auto")
    s_in, s_out = layer_signs(config.layer, config.hidden_size)
    reg = regularize_hessians(
        layer=config.layer,
        shared=config.shared,
        expert_hess=expert_hess,
        shared_hess=shared_hess,
        damping=config.damping,
        shrink=config.shrink,
        shrink_min_erank=config.shrink_min_erank,
        shrink_skip_layers=config.shrink_skip_layers,
        hess_min=config.hess_min,
        hess_full=config.hess_full,
    )

    # Shared expert uses slot index `routed_experts` for intermediate sign seed (PIECE.md).
    seed_expert = config.routed_experts if config.shared else config.expert
    inter_signs = {
        proj: intermediate_signs(config.layer, seed_expert, proj, config.intermediate_size)
        for proj in config.projections
    }

    results: dict[float, dict[str, EncodedProjection]] = {}
    eff_sigma = reg.sigma
    for k in config.active_widths:
        cb = config.codebook_for_width(k)
        proj_map: dict[str, EncodedProjection] = {}
        for proj in config.projections:
            if proj not in weights_hf:
                raise KeyError(f"missing source weight for projection {proj!r}")
            w_hf = weights_hf[proj]
            expected_shape = (
                (config.hidden_size, config.intermediate_size)
                if proj == "down"
                else (config.intermediate_size, config.hidden_size)
            )
            if w_hf.shape != expected_shape:
                raise ValueError(f"projection {proj!r} shape {w_hf.shape} != expected {expected_shape}")
            h_mat = reg.h_down if proj == "down" else reg.h_gu
            proj_res = encode_projection(
                w_hf,
                proj,
                k,
                cb,
                signs_in=s_in,
                signs_out=s_out,
                signs_inter=inter_signs[proj],
                h_mat=h_mat,
                sigma=reg.sigma,
                gss_width=config.gss_width,
                gss_iters=config.gss_iters,
                refine=config.refine,
                beam_width=config.beam_width,
                backend=be,
            )
            if h_mat is not None and proj_res.sigma_used > eff_sigma:
                eff_sigma = proj_res.sigma_used
            proj_map[proj] = proj_res
        results[k] = proj_map

    final_hess = replace(reg, sigma=float(eff_sigma))
    return EncodedSlot(
        config=config,
        signs_in=s_in,
        signs_out=s_out,
        hessians=final_hess,
        backend_device=f"{be.info.device} ({be.info.arch})" if be.info.backend == "rocm" else be.info.device,
        results=results,
    )
