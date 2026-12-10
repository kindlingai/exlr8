"""Calibration Hessian loading, upper-triangle unpacking, shrinkage, and Cholesky LDLQ.

Implements HESSIAN.md and PIECE.md regularization rules with FP32/FP64 accumulation.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .safetensors_io import load_safetensors_bytes

HESS_MODE_FULL = 0
HESS_MODE_DAMPED = 1
HESS_MODE_IDENTITY = 2
HESS_MODE_SHRUNK = 3

_LAYER_RE = re.compile(r"^[0-9]+$")
_WEIGHTS_ID_RE = re.compile(r"^[0-9a-f]{64}$")
_EXPERTS_RE = re.compile(r"^([0-9]+)-([0-9]+)$")


@dataclass(frozen=True)
class ExpertHessian:
    """Unpacked routed expert Hessian from hess-LLL-eEEE-EEE.safetensors."""

    h_gu_sum: np.ndarray    # F32 [H, H]
    h_down_sum: np.ndarray  # F32 [I, I]
    count: int
    metadata: Mapping[str, str]


@dataclass(frozen=True)
class SharedHessian:
    """Layer shared Hessian from hess-LLL-shared.safetensors."""

    mlp_in_sum: np.ndarray              # F32 [H, H]
    count_mlp_in: int
    shared_down_in_sum: np.ndarray | None  # F32 [I, I] when shared claim
    count_shared_down_in: int | None
    metadata: Mapping[str, str]


@dataclass(frozen=True)
class RegularizedHessians:
    """Regularized empirical Hessians and provenance diagnostics for one slot."""

    h_gu: np.ndarray | None     # F32 [H, H], None means identity
    h_down: np.ndarray | None   # F32 [I, I], None means identity
    calib_tokens: int
    hess_mode: int              # 0=full, 1=damped, 2=identity, 3=shrunk
    sigma: float                # effective damping (0.0 in identity mode)
    erank_gu: float             # NaN if identity or calib_tokens == 0
    erank_down: float           # NaN if identity or calib_tokens == 0
    shrink_applied: bool


def unpack_triu(vec: np.ndarray) -> np.ndarray:
    """Unpack row-major upper-triangle vector of length T(d)=d(d+1)/2 to symmetric F32 [d, d]."""
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    m = int(v.shape[0])
    disc = 8 * m + 1
    root = math.isqrt(disc)
    if root * root != disc:
        raise ValueError(f"invalid triangular length {m}: 8m+1={disc} is not a square")
    d = (root - 1) // 2
    if d * (d + 1) // 2 != m:
        raise ValueError(f"invalid triangular length {m} for recovered dim {d}")
    mat = np.empty((d, d), dtype=np.float32)
    rows, cols = np.triu_indices(d)
    mat[rows, cols] = v
    mat[cols, rows] = v
    return mat


def pack_triu(mat: np.ndarray) -> np.ndarray:
    """Pack symmetric [d, d] matrix into row-major upper-triangle F32 [T(d)] (HESSIAN.md)."""
    a = np.asarray(mat, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"expected square matrix, got {a.shape}")
    rows, cols = np.triu_indices(a.shape[0])
    return np.ascontiguousarray(a[rows, cols], dtype=np.float32)


def _check_common_hess_meta(
    meta: Mapping[str, str],
    *,
    expected_layer: int | None,
    expected_hessian_id: str | None,
    expected_weights_id: str | None,
) -> None:
    layer_val = meta.get("layer")
    if not layer_val or not _LAYER_RE.fullmatch(layer_val):
        raise ValueError(f"Hessian missing or invalid required layer metadata: {layer_val!r}")
    if expected_layer is not None and int(layer_val) != expected_layer:
        raise ValueError(f"Hessian layer metadata {layer_val!r} != expected {expected_layer}")

    hess_id = meta.get("hessian_id")
    if not hess_id:
        raise ValueError("Hessian missing required hessian_id metadata")
    if expected_hessian_id is not None and hess_id != expected_hessian_id:
        raise ValueError(f"Hessian hessian_id {hess_id!r} != expected {expected_hessian_id!r}")

    weights_id = meta.get("weights_id")
    if not weights_id or not _WEIGHTS_ID_RE.fullmatch(weights_id):
        raise ValueError(f"Hessian missing or invalid required weights_id metadata: {weights_id!r}")
    if expected_weights_id is not None and weights_id != expected_weights_id:
        raise ValueError(f"Hessian weights_id {weights_id!r} != expected {expected_weights_id!r}")


def load_expert_hessian(
    data: bytes | memoryview,
    *,
    hidden_size: int,
    intermediate_size: int,
    expected_layer: int | None = None,
    expected_expert: int | None = None,
    expected_hessian_id: str | None = None,
    expected_weights_id: str | None = None,
) -> ExpertHessian:
    """Parse and validate a single-expert hess-LLL-eEEE-EEE.safetensors payload."""
    tensors, meta = load_safetensors_bytes(data)
    if meta.get("layout") != "upper triangle, row-major, fp32":
        raise ValueError(f"unexpected expert Hessian layout {meta.get('layout')!r}")
    _check_common_hess_meta(
        meta,
        expected_layer=expected_layer,
        expected_hessian_id=expected_hessian_id,
        expected_weights_id=expected_weights_id,
    )
    exp_range = meta.get("experts")
    if not exp_range:
        raise ValueError("expert Hessian missing required experts metadata")
    m_exp = _EXPERTS_RE.fullmatch(exp_range)
    if not m_exp or int(m_exp.group(1)) != int(m_exp.group(2)):
        raise ValueError(f"expert Hessian invalid single-expert range {exp_range!r}")
    if expected_expert is not None and int(m_exp.group(1)) != expected_expert:
        raise ValueError(f"expert Hessian experts={exp_range!r} != expected '{expected_expert}-{expected_expert}'")

    for req in ("gu", "down", "count"):
        if req not in tensors:
            raise ValueError(f"expert Hessian missing required tensor {req!r}")

    gu = tensors["gu"]
    down = tensors["down"]
    count = tensors["count"]
    th = hidden_size * (hidden_size + 1) // 2
    ti = intermediate_size * (intermediate_size + 1) // 2
    if gu.dtype != np.float32 or gu.shape != (1, th):
        raise ValueError(f"expert Hessian gu shape/dtype {gu.shape}/{gu.dtype}, expected (1, {th})/float32")
    if down.dtype != np.float32 or down.shape != (1, ti):
        raise ValueError(f"expert Hessian down shape/dtype {down.shape}/{down.dtype}, expected (1, {ti})/float32")
    if count.dtype != np.int64 or count.shape != (1,):
        raise ValueError(f"expert Hessian count shape/dtype {count.shape}/{count.dtype}, expected (1,)/int64")
    if not np.isfinite(gu).all():
        raise ValueError("expert Hessian gu contains non-finite values")
    if not np.isfinite(down).all():
        raise ValueError("expert Hessian down contains non-finite values")
    c = int(count[0])
    if c < 0:
        raise ValueError(f"expert Hessian count must be >= 0, got {c}")
    return ExpertHessian(
        h_gu_sum=unpack_triu(gu[0]),
        h_down_sum=unpack_triu(down[0]),
        count=c,
        metadata=meta,
    )


def load_shared_hessian(
    data: bytes | memoryview,
    *,
    hidden_size: int,
    intermediate_size: int,
    require_shared_down: bool = False,
    expected_layer: int | None = None,
    expected_hessian_id: str | None = None,
    expected_weights_id: str | None = None,
) -> SharedHessian:
    """Parse and validate a calibration hess-LLL-shared.safetensors or hess-LLL-dense.safetensors payload."""
    tensors, meta = load_safetensors_bytes(data)
    if meta.get("layout") != "full, fp32":
        raise ValueError(f"unexpected shared Hessian layout {meta.get('layout')!r}")
    if meta.get("sequences") != "calibration":
        raise ValueError(f"shared Hessian requires sequences='calibration', got {meta.get('sequences')!r}")
    _check_common_hess_meta(
        meta,
        expected_layer=expected_layer,
        expected_hessian_id=expected_hessian_id,
        expected_weights_id=expected_weights_id,
    )
    if "mlp_in" not in tensors or "count_mlp_in" not in tensors:
        raise ValueError("shared Hessian missing mlp_in or count_mlp_in")

    mlp_in = tensors["mlp_in"]
    c_mlp = tensors["count_mlp_in"]
    if mlp_in.dtype != np.float32 or mlp_in.shape != (hidden_size, hidden_size):
        raise ValueError(f"mlp_in shape/dtype {mlp_in.shape}/{mlp_in.dtype}, expected ({hidden_size}, {hidden_size})/float32")
    if c_mlp.dtype != np.int64 or c_mlp.shape != (1,):
        raise ValueError(f"count_mlp_in shape/dtype {c_mlp.shape}/{c_mlp.dtype}, expected (1,)/int64")
    if not np.isfinite(mlp_in).all():
        raise ValueError("shared Hessian mlp_in contains non-finite values")
    c_mlp_val = int(c_mlp[0])
    if c_mlp_val < 0:
        raise ValueError(f"count_mlp_in must be >= 0, got {c_mlp_val}")

    shared_down: np.ndarray | None = None
    c_down: int | None = None
    if "shared_down_in" in tensors:
        sd = tensors["shared_down_in"]
        if sd.dtype != np.float32 or sd.shape != (intermediate_size, intermediate_size):
            raise ValueError(
                f"shared_down_in shape/dtype {sd.shape}/{sd.dtype}, expected ({intermediate_size}, {intermediate_size})/float32"
            )
        if not np.isfinite(sd).all():
            raise ValueError("shared Hessian shared_down_in contains non-finite values")
        shared_down = sd
        if "count_shared_down_in" in tensors:
            cd = tensors["count_shared_down_in"]
            if cd.dtype != np.int64 or cd.shape != (1,):
                raise ValueError(f"count_shared_down_in shape/dtype {cd.shape}/{cd.dtype}")
            c_down = int(cd[0])
            if c_down < 0:
                raise ValueError(f"count_shared_down_in must be >= 0, got {c_down}")
        else:
            # HESSIAN.md: local encoders may fall back to count_mlp_in if count_shared_down_in is absent.
            c_down = c_mlp_val
    elif require_shared_down:
        raise ValueError("shared expert slot requires shared_down_in in hess-LLL-shared.safetensors")

    return SharedHessian(
        mlp_in_sum=mlp_in,
        count_mlp_in=c_mlp_val,
        shared_down_in_sum=shared_down,
        count_shared_down_in=c_down,
        metadata=meta,
    )


def parse_layer_ranges(spec: str) -> set[int]:
    """Parse comma-separated layer range specs such as '3-6' or '0,3-6,12'."""
    out: set[int] = set()
    text = (spec or "").strip()
    if not text or text.lower() == "none":
        return out
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if hi < lo:
                raise ValueError(f"invalid layer range {part!r}")
            out.update(range(lo, hi + 1))
        else:
            out.add(int(part))
    return out


def entropy_rank(h: np.ndarray, sigma: float = 0.0) -> float:
    """Compute spectral entropy rank exp(-sum p_i log p_i) of symmetric Hessian H."""
    a = np.asarray(h, dtype=np.float64)
    a = 0.5 * (a + a.T)
    diag_mean = float(np.trace(a)) / a.shape[0]
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        return float("nan")
    if sigma > 0.0:
        a = a + (sigma * diag_mean) * np.eye(a.shape[0], dtype=np.float64)
    eigvals = np.linalg.eigvalsh(a)
    pos = eigvals[eigvals > 0.0]
    if pos.size == 0:
        return float("nan")
    p = pos / np.sum(pos)
    ent = -float(np.sum(p * np.log(p)))
    return float(math.exp(ent))


def regularize_hessians(
    *,
    layer: int,
    shared: bool,
    expert_hess: ExpertHessian | None,
    shared_hess: SharedHessian,
    damping: float = 0.025,
    shrink: float = 8000.0,
    shrink_min_erank: float = 200.0,
    shrink_skip_layers: str = "3-6",
    hess_min: int = 500,
    hess_full: int = 2000,
) -> RegularizedHessians:
    """Normalize, shrink, and select damping mode for a slot's calibration Hessians."""
    if shared_hess.count_mlp_in <= 0:
        return RegularizedHessians(
            h_gu=None,
            h_down=None,
            calib_tokens=0,
            hess_mode=HESS_MODE_IDENTITY,
            sigma=0.0,
            erank_gu=float("nan"),
            erank_down=float("nan"),
            shrink_applied=False,
        )

    prior_gu = (shared_hess.mlp_in_sum.astype(np.float64) / float(shared_hess.count_mlp_in)).astype(np.float32)

    if shared:
        c = int(shared_hess.count_mlp_in)
        h_gu = prior_gu
        if shared_hess.shared_down_in_sum is not None and (shared_hess.count_shared_down_in or 0) > 0:
            h_down = (
                shared_hess.shared_down_in_sum.astype(np.float64) / float(shared_hess.count_shared_down_in)
            ).astype(np.float32)
        else:
            h_down = None
        if c < hess_min:
            return RegularizedHessians(
                h_gu=None,
                h_down=None,
                calib_tokens=c,
                hess_mode=HESS_MODE_IDENTITY,
                sigma=0.0,
                erank_gu=float("nan"),
                erank_down=float("nan"),
                shrink_applied=False,
            )
        sigma = float(damping)
        mode = HESS_MODE_DAMPED if c < hess_full else HESS_MODE_FULL
        return RegularizedHessians(
            h_gu=h_gu,
            h_down=h_down,
            calib_tokens=c,
            hess_mode=mode,
            sigma=sigma,
            erank_gu=entropy_rank(h_gu, sigma),
            erank_down=entropy_rank(h_down, sigma) if h_down is not None else float("nan"),
            shrink_applied=False,
        )

    if expert_hess is None:
        raise ValueError("routed slot requires ExpertHessian")

    c = int(expert_hess.count)
    skip_layers = parse_layer_ranges(shrink_skip_layers)

    if c == 0:
        erank_prior = entropy_rank(prior_gu, float(damping))
        can_shrink = (
            shrink > 0.0
            and layer not in skip_layers
            and math.isfinite(erank_prior)
            and erank_prior >= shrink_min_erank
        )
        if can_shrink:
            return RegularizedHessians(
                h_gu=prior_gu,
                h_down=None,
                calib_tokens=0,
                hess_mode=HESS_MODE_SHRUNK,
                sigma=float(damping),
                erank_gu=float("nan"),
                erank_down=float("nan"),
                shrink_applied=True,
            )
        return RegularizedHessians(
            h_gu=None,
            h_down=None,
            calib_tokens=0,
            hess_mode=HESS_MODE_IDENTITY,
            sigma=0.0,
            erank_gu=float("nan"),
            erank_down=float("nan"),
            shrink_applied=False,
        )

    h_gu_emp = (expert_hess.h_gu_sum.astype(np.float64) / float(c)).astype(np.float32)
    h_down_emp = (expert_hess.h_down_sum.astype(np.float64) / float(c)).astype(np.float32)
    erank = entropy_rank(h_gu_emp, float(damping))
    can_shrink = (
        shrink > 0.0
        and layer not in skip_layers
        and math.isfinite(erank)
        and erank >= shrink_min_erank
    )

    if can_shrink:
        w_emp = float(c) / (float(c) + float(shrink))
        w_prior = float(shrink) / (float(c) + float(shrink))
        h_gu_shrunk = (w_emp * h_gu_emp.astype(np.float64) + w_prior * prior_gu.astype(np.float64)).astype(np.float32)
        h_down_out = h_down_emp if c >= hess_min else None
        erank_gu = entropy_rank(h_gu_shrunk, float(damping))
        erank_down = entropy_rank(h_down_out, float(damping)) if h_down_out is not None else float("nan")
        return RegularizedHessians(
            h_gu=h_gu_shrunk,
            h_down=h_down_out,
            calib_tokens=c,
            hess_mode=HESS_MODE_SHRUNK,
            sigma=float(damping),
            erank_gu=erank_gu,
            erank_down=erank_down,
            shrink_applied=True,
        )

    if c < hess_min:
        return RegularizedHessians(
            h_gu=None,
            h_down=None,
            calib_tokens=c,
            hess_mode=HESS_MODE_IDENTITY,
            sigma=0.0,
            erank_gu=float("nan"),
            erank_down=float("nan"),
            shrink_applied=False,
        )

    sigma = float(damping)
    mode = HESS_MODE_DAMPED if c < hess_full else HESS_MODE_FULL

    return RegularizedHessians(
        h_gu=h_gu_emp,
        h_down=h_down_emp,
        calib_tokens=c,
        hess_mode=mode,
        sigma=sigma,
        erank_gu=erank,
        erank_down=entropy_rank(h_down_emp, sigma),
        shrink_applied=False,
    )


def cholesky_ldlq_factor_numpy(h: np.ndarray, sigma_init: float = 0.025) -> tuple[np.ndarray, float]:
    """Reference NumPy FP32/FP64 Cholesky block-16 unit-lower LDLQ factor L_tilde."""
    a = np.asarray(h, dtype=np.float32)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] <= 0 or a.shape[0] % 16 != 0:
        raise ValueError(f"Hessian must be square with positive dim % 16 == 0, got {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("Hessian contains non-finite values")
    dim = a.shape[0]
    a64 = 0.5 * (a.astype(np.float64) + a.astype(np.float64).T)
    diag_mean = float(np.trace(a64)) / float(dim)
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        raise ValueError(f"Hessian diagonal mean must be positive finite, got {diag_mean}")

    sigma = max(0.0, float(sigma_init))
    chol: np.ndarray | None = None
    for _ in range(8):
        try:
            damped = a64 + (sigma * diag_mean) * np.eye(dim, dtype=np.float64)
            chol = np.linalg.cholesky(damped)
            break
        except np.linalg.LinAlgError:
            sigma = 1e-4 if sigma <= 0.0 else sigma * 2.0
    if chol is None:
        raise np.linalg.LinAlgError(f"Cholesky factorization failed after 8 damping retries (last sigma={sigma})")

    l_tilde = np.zeros((dim, dim), dtype=np.float64)
    n_blocks = dim // 16
    for k in range(n_blocks):
        c0 = 16 * k
        c1 = c0 + 16
        l_tilde[c0:c1, c0:c1] = np.eye(16, dtype=np.float64)
        if c1 < dim:
            l_kk = chol[c0:c1, c0:c1]
            l_below = chol[c1:dim, c0:c1]
            # Solve X @ L_kk = L_below  <=>  L_kk.T @ X.T = L_below.T
            l_tilde[c1:dim, c0:c1] = np.linalg.solve(l_kk.T, l_below.T).T
    return l_tilde.astype(np.float32), float(sigma)
