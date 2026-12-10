"""exlr8-v2-job piece serialization, strict PIECE.md validation, and decoding.

Conforms to PIECE.md and schemas/piece-header.schema.json so every piece built by
the ROCm worker passes Campfire upload validation and job feeder C5/C6 checks.
"""
from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from .codebook import CODEBOOK_METADATA, CODEBOOK_PREFIXES, decode_tiles, reconstruct, width_key
from .encoder import EncodeConfig, EncodedSlot
from .hessian import RegularizedHessians
from .safetensors_io import load_safetensors_bytes, parse_safetensors_header, serialize_safetensors_canonical
from .signs import layer_signs

MAX_PIECE_TENSORS = 64
MAX_PIECE_OVERHEAD_BYTES = 16 << 20  # 16 MiB (PIECE.md maxPieceBytes formula)
DEFAULT_DAMPING = 0.025
ENCODER_ID_RE = re.compile(r"^[0-9a-f]{7,40}(-unchecked)?$")
ENCODING_RE = re.compile(r"^[1-9][0-9]{0,8}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

PINNED_ARGS = (
    "--codebook",
    "--hess-id",
    "--widths",
    "--shared-widths",
    "--shrink",
    "--shrink-min-erank",
    "--shrink-skip-layers",
    "--hess-min",
    "--hess-full",
    "--gss-width",
    "--refine",
    "--damping",
)


def parse_encode_args(encode_args: str) -> dict[str, str]:
    """Parse space-separated encode_args using Campfire's exact flag extraction rule (PIECE.md)."""
    toks = encode_args.split(" ")
    out: dict[str, str] = {}
    i = 0
    while i < len(toks) - 1:
        if toks[i].startswith("--") and toks[i + 1] and not toks[i + 1].startswith("--"):
            out[toks[i]] = toks[i + 1]
            i += 2
        else:
            i += 1
    return out


def format_encode_args(config: EncodeConfig, claim_args: Sequence[str] | None = None) -> str:
    """Format canonical encode_args string from claim.encode.args or EncodeConfig (PIECE.md)."""
    slot_prefix = f"{config.layer} none --shared" if config.shared else f"{config.layer} {config.expert}"
    if claim_args is not None:
        # Passing claim.encode.args verbatim guarantees exact pinned-flag agreement (PIECE.md).
        parts = [slot_prefix]
        if "--inputs" not in claim_args:
            parts.append("--inputs none")
        parts.extend(str(tok) for tok in claim_args)
        return " ".join(parts)

    widths_s = ",".join(width_key(k) for k in config.widths)
    shared_s = ",".join(width_key(k) for k in config.shared_widths)
    all_ws = sorted(set(config.widths) | set(config.shared_widths))
    cbs = [config.codebook_for_width(k) for k in all_ws]
    if len(set(cbs)) == 1:
        cb_flag = cbs[0]
    else:
        cb_flag = ",".join(f"k{width_key(k)}={config.codebook_for_width(k)}" for k in all_ws)

    def _num(v: float) -> str:
        return str(int(v)) if float(v).is_integer() else str(v)

    toks = [
        slot_prefix,
        "--hess-id",
        config.hessian_id,
        "--inputs",
        "none",
        "--widths",
        widths_s,
        "--shared-widths",
        shared_s,
        "--shrink",
        _num(config.shrink),
        "--shrink-min-erank",
        _num(config.shrink_min_erank),
        "--shrink-skip-layers",
        config.shrink_skip_layers,
        "--hess-min",
        str(config.hess_min),
        "--hess-full",
        str(config.hess_full),
        "--gss-width",
        str(config.gss_width),
        "--codebook",
        cb_flag,
    ]
    if not math.isclose(config.damping, DEFAULT_DAMPING, rel_tol=0.0, abs_tol=1e-12):
        toks.extend(["--damping", str(config.damping)])
    if any(cb == "pmcgx" for cb in cbs):
        refine_val = ",".join(str(r) for r in config.refine) if config.refine else "none"
        toks.extend(["--refine", refine_val])
    return " ".join(toks)


def _format_codebook_meta(config: EncodeConfig) -> dict[str, str]:
    active = config.active_widths
    per_w = [(k, config.codebook_for_width(k)) for k in active]
    unique_cbs = {cb for _, cb in per_w}
    meta: dict[str, str] = {}
    if len(unique_cbs) == 1:
        cb = next(iter(unique_cbs))
        meta["codebook"] = CODEBOOK_METADATA[cb]
    else:
        summary_parts = [f"k{width_key(k)} {CODEBOOK_PREFIXES[cb]}" for k, cb in per_w]
        meta["codebook"] = (
            "per width: "
            + "; ".join(summary_parts)
            + ", every value rounded to E4M3 inside the search (round to nearest even, saturating finite)"
        )
        for k, cb in per_w:
            meta[f"codebook_k{width_key(k)}"] = CODEBOOK_METADATA[cb]
    return meta


def build_piece(slot: EncodedSlot, *, claim_args: Sequence[str] | None = None) -> bytes:
    """Serialize an EncodedSlot into canonical exlr8-v2-job safetensors bytes (PIECE.md)."""
    cfg = slot.config
    if not ENCODER_ID_RE.fullmatch(cfg.encoder_commit):
        raise ValueError(f"invalid encoder_commit {cfg.encoder_commit!r} (must match ^[0-9a-f]{{7,40}}(-unchecked)?$)")
    if not ENCODING_RE.fullmatch(cfg.encoding):
        raise ValueError(f"invalid encoding {cfg.encoding!r} (must be positive decimal integer)")
    if cfg.weights_id is not None and not SHA256_RE.fullmatch(cfg.weights_id):
        raise ValueError(f"invalid weights_id {cfg.weights_id!r}")

    pre = "shared." if cfg.shared else ""
    active = cfg.active_widths
    tensors: list[tuple[str, np.ndarray]] = [
        ("signs.in", np.ascontiguousarray(slot.signs_in, dtype=np.int8)),
        ("signs.out", np.ascontiguousarray(slot.signs_out, dtype=np.int8)),
    ]

    nw = len(active)
    herr = np.full((1, nw, 3), np.nan, dtype=np.float32)
    gscale = np.zeros((1, nw, 3), dtype=np.float32)
    proj_index = {"gate": 0, "up": 1, "down": 2}

    for wi, k in enumerate(active):
        wk = f"k{width_key(k)}"
        proj_map = slot.results[k]
        for proj in cfg.projections:
            res = proj_map[proj]
            tensors.append((f"{pre}{wk}.{proj}.trellis", np.ascontiguousarray(res.tiles[None, ...], dtype=np.int16)))
        for proj in cfg.projections:
            res = proj_map[proj]
            inter_name = "suh" if proj == "down" else "svh"
            tensors.append(
                (f"{pre}{wk}.{proj}.{inter_name}", np.ascontiguousarray(res.intermediate_scale[None, ...], dtype=np.float16))
            )
        for proj in cfg.projections:
            res = proj_map[proj]
            block_name = "sv_block" if proj == "down" else "su_block"
            tensors.append(
                (f"{pre}{wk}.{proj}.{block_name}", np.ascontiguousarray(res.hidden_block_scale[None, ...], dtype=np.float16))
            )
        for proj in cfg.projections:
            res = proj_map[proj]
            pi = proj_index[proj]
            herr[0, wi, pi] = np.float32(res.herr)
            gscale[0, wi, pi] = np.float32(res.gscale)

    # Diagnostic tensors matching exlr8enc (PIECE.md 'Diagnostic tensors written by exlr8enc').
    if not cfg.shared:
        tensors.append(("experts", np.array([cfg.expert], dtype=np.int32)))
    tensors.extend(
        [
            (f"{pre}herr", herr),
            (f"{pre}gscale", gscale),
            (f"{pre}heldout_tokens", np.array([0], dtype=np.int32)),
            (f"{pre}calib_tokens", np.array([slot.hessians.calib_tokens], dtype=np.int64)),
            (f"{pre}hess_mode", np.array([slot.hessians.hess_mode], dtype=np.int8)),
            (f"{pre}sigma", np.array([slot.hessians.sigma], dtype=np.float32)),
            (f"{pre}err_source", np.array([3], dtype=np.int8)),
            (f"{pre}erank_gu", np.array([slot.hessians.erank_gu], dtype=np.float32)),
            (f"{pre}erank_down", np.array([slot.hessians.erank_down], dtype=np.float32)),
            (f"{pre}shrink_applied", np.array([1 if slot.hessians.shrink_applied else 0], dtype=np.uint8)),
        ]
    )

    encode_args_str = cfg.encode_args or format_encode_args(cfg, claim_args=claim_args)
    meta: dict[str, str] = {
        "format": "exlr8-v2-job",
        "scheme": "exlr8-e4m3-v2",
        "layer": str(cfg.layer),
        "experts": "none" if cfg.shared else str(cfg.expert),
        "shared": "true" if cfg.shared else "false",
        "routed_experts": str(cfg.routed_experts),
        "widths": ",".join(width_key(k) for k in cfg.widths),
        "shared_widths": ",".join(width_key(k) for k in cfg.shared_widths),
        "hessian": cfg.hessian_id,
        "encode_args": encode_args_str,
        "encoder_commit": cfg.encoder_commit,
        "encoding": cfg.encoding,
        "encoder": "exlr8-rocm-worker 0.1.0",
        "exllamav3_version": "none",
        "torch_version": "none",
        "gpu": slot.backend_device,
        "shrink": str(int(cfg.shrink) if float(cfg.shrink).is_integer() else cfg.shrink),
        "shrink_min_erank": str(int(cfg.shrink_min_erank) if float(cfg.shrink_min_erank).is_integer() else cfg.shrink_min_erank),
        "shrink_skip_layers": cfg.shrink_skip_layers,
        "hess_min": str(cfg.hess_min),
        "hess_full": str(cfg.hess_full),
        "gss_width": str(cfg.gss_width),
        "hessian_rule": (
            f"shrink {cfg.shrink:g} tokens (min erank {cfg.shrink_min_erank:g}, skip {cfg.shrink_skip_layers}); "
            f"damping {cfg.damping:g}"
        ),
        "sign_seed": (
            f"layer: 1234 + layer (MT19937 normal_fill); intermediate: 100003 * layer + 1009 * expert + "
            f"{{gate 1, up 2, down 3}}; shared expert = {cfg.routed_experts}"
        ),
        "rotation": "had 128 both sides; shared hidden-side signs + 128-block scales; per-channel intermediate scales",
        "tile_layout": "exllamav3 pack_trellis: int16 [k/16, n/16, 16K] per matrix, w as (in, out), tensor-core order",
        "error_reference": "bf16 (proxy Hessian error)",
        "error_inputs": "none: no error tables",
        "max_heldout": "32768",
        "min_heldout": "64",
        "swiglu_limit": cfg.swiglu_limit,
        "weights": cfg.weights_name,
    }
    meta.update(_format_codebook_meta(cfg))
    if not math.isclose(cfg.damping, DEFAULT_DAMPING, rel_tol=0.0, abs_tol=1e-12):
        meta["damping"] = str(cfg.damping)
    if cfg.weights_id is not None:
        meta["weights_id"] = cfg.weights_id
    if any(cfg.codebook_for_width(k) == "pmcgx" for k in active):
        if cfg.refine:
            meta["tail_biting"] = "two passes, then pass 2 again at steps " + ",".join(str(r) for r in cfg.refine)
        else:
            meta["tail_biting"] = "two passes"

    return serialize_safetensors_canonical(tensors, meta)


def verify_piece_bytes(
    data: bytes | memoryview,
    *,
    expected_layer: int | None = None,
    expected_expert: int | None = None,
    expected_shared: bool | None = None,
    expected_widths: Sequence[float] | None = None,
    expected_shared_widths: Sequence[float] | None = None,
    expected_codebooks: Mapping[str, str] | None = None,
    expected_hessian_id: str | None = None,
    expected_weights_id: str | None = None,
    expected_damping: float | None = None,
    expected_refine: Sequence[int] | None = None,
    expected_claim_args: Sequence[str] | None = None,
    hidden_size: int | None = None,
    intermediate_size: int | None = None,
    gated: bool = True,
    check_signs: bool = True,
    weights_hf: Mapping[str, np.ndarray] | None = None,
    hessians: RegularizedHessians | None = None,
    h_gu: np.ndarray | None = None,
    h_down: np.ndarray | None = None,
    max_plain_err: float = 0.5,
    herr_rtol: float = 1e-3,
    herr_atol: float = 1e-4,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Strictly verify exlr8-v2-job piece framing, metadata, tensors, side vectors, signs, and decoded parity."""
    header, meta, _ = parse_safetensors_header(data, max_tensors=MAX_PIECE_TENSORS)
    tensors, _ = load_safetensors_bytes(data)

    if meta.get("format") != "exlr8-v2-job":
        raise ValueError(f"piece format {meta.get('format')!r} != 'exlr8-v2-job'")

    for req_key in ("layer", "experts", "hessian", "encoder_commit", "encode_args"):
        if not meta.get(req_key):
            raise ValueError(f"piece metadata missing required key {req_key!r}")

    commit = meta["encoder_commit"]
    if not ENCODER_ID_RE.fullmatch(commit):
        raise ValueError(f"invalid encoder_commit {commit!r}")
    if "encoding" in meta and not ENCODING_RE.fullmatch(meta["encoding"]):
        raise ValueError(f"invalid encoding {meta['encoding']!r}")

    layer = int(meta["layer"])
    if expected_layer is not None and layer != expected_layer:
        raise ValueError(f"piece layer {layer} != expected {expected_layer}")

    is_shared = meta["experts"] == "none"
    if expected_shared is not None and is_shared != expected_shared:
        raise ValueError(f"piece shared={is_shared} != expected {expected_shared}")
    if is_shared:
        if meta.get("shared") != "true":
            raise ValueError(f"shared piece must set shared='true', got {meta.get('shared')!r}")
    else:
        if meta.get("shared") != "false":
            raise ValueError(f"routed piece must set shared='false', got {meta.get('shared')!r}")
        slot_e = int(meta["experts"])
        if expected_expert is not None and slot_e != expected_expert:
            raise ValueError(f"piece expert {slot_e} != expected {expected_expert}")

    if expected_hessian_id is not None and meta.get("hessian") != expected_hessian_id:
        raise ValueError(f"piece hessian {meta.get('hessian')!r} != expected {expected_hessian_id!r}")
    if expected_weights_id is not None and meta.get("weights_id") != expected_weights_id:
        raise ValueError(f"piece weights_id {meta.get('weights_id')!r} != expected {expected_weights_id!r}")
    if expected_damping is not None:
        got_damping = float(meta.get("damping", str(DEFAULT_DAMPING)))
        if not math.isclose(got_damping, expected_damping, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"piece damping {got_damping} != expected {expected_damping}")

    if expected_widths is not None and not is_shared:
        want_w = ",".join(width_key(k) for k in expected_widths)
        if meta.get("widths") != want_w:
            raise ValueError(f"piece widths {meta.get('widths')!r} != expected {want_w!r}")
    if expected_shared_widths is not None and is_shared:
        want_sw = ",".join(width_key(k) for k in expected_shared_widths)
        if meta.get("shared_widths") != want_sw:
            raise ValueError(f"piece shared_widths {meta.get('shared_widths')!r} != expected {want_sw!r}")

    # Validate encode_args pinned flags against claim.encode.args when provided.
    if expected_claim_args is not None:
        want_flags = parse_encode_args(" ".join(expected_claim_args))
        got_flags = parse_encode_args(meta["encode_args"])
        for flag in PINNED_ARGS:
            if flag in want_flags:
                if got_flags.get(flag) != want_flags[flag]:
                    raise ValueError(
                        f"encode_args pinned flag {flag} is {got_flags.get(flag)!r}, expected {want_flags[flag]!r}"
                    )
            elif flag in got_flags:
                raise ValueError(f"encode_args includes unexpected pinned flag {flag}={got_flags[flag]!r}")

    # Validate signs.in and signs.out
    required_tensor_bytes = 0
    for sname in ("signs.in", "signs.out"):
        if sname not in tensors:
            raise ValueError(f"piece missing {sname!r}")
        sv = tensors[sname]
        if sv.dtype != np.int8 or sv.ndim != 1 or sv.shape[0] % 128 != 0:
            raise ValueError(f"{sname} invalid dtype/shape {sv.dtype}/{sv.shape}")
        if not np.isin(sv, (-1, 1)).all():
            raise ValueError(f"{sname} contains values outside {{-1, +1}}")
        required_tensor_bytes += int(sv.nbytes)

    h_dim = int(tensors["signs.in"].shape[0])
    if int(tensors["signs.out"].shape[0]) != h_dim:
        raise ValueError("signs.in and signs.out length mismatch")
    if hidden_size is not None and h_dim != hidden_size:
        raise ValueError(f"signs.in length {h_dim} != expected hidden_size {hidden_size}")
    if check_signs:
        want_in, want_out = layer_signs(layer, h_dim)
        if not np.array_equal(tensors["signs.in"], want_in) or not np.array_equal(tensors["signs.out"], want_out):
            raise ValueError(f"piece signs.in/signs.out do not match deterministic MT19937(1234 + {layer})")

    # Validate required per-width tensors, codebook prefixes, and finite/nonzero invariants.
    active_s = meta["shared_widths"] if is_shared else meta["widths"]
    active_widths = [float(w) if "." in w else int(w) for w in active_s.split(",") if w]
    if not active_widths:
        raise ValueError("piece specifies no active widths")
    pre = "shared." if is_shared else ""
    projs = ("gate", "up", "down") if gated else ("up", "down")

    uses_pmcgx = False
    for k in active_widths:
        wk = f"k{width_key(k)}"
        cb_text = meta.get(f"codebook_{wk}") or meta.get("codebook", "")
        if expected_codebooks is not None:
            want_cb = expected_codebooks.get(wk) or expected_codebooks.get(wk.replace(".", "p"))
            if want_cb is None:
                raise ValueError(f"expected_codebooks missing {wk!r}")
            prefix = CODEBOOK_PREFIXES.get(want_cb, want_cb)
            if not cb_text.startswith(prefix):
                raise ValueError(f"codebook metadata {cb_text!r} does not start with {prefix!r}")
            if want_cb == "pmcgx":
                uses_pmcgx = True
        elif cb_text.startswith("pmcgx "):
            uses_pmcgx = True

        k_words = int(round(16 * k))
        for proj in projs:
            tname = f"{pre}{wk}.{proj}.trellis"
            if tname not in tensors:
                raise ValueError(f"piece missing required tensor {tname!r}")
            tr = tensors[tname]
            if tr.dtype != np.int16 or tr.ndim != 4 or tr.shape[0] != 1 or tr.shape[3] != k_words:
                raise ValueError(f"{tname} invalid dtype/shape {tr.dtype}/{tr.shape}")
            if intermediate_size is not None:
                want_shape = (
                    (1, intermediate_size // 16, h_dim // 16, k_words)
                    if proj == "down"
                    else (1, h_dim // 16, intermediate_size // 16, k_words)
                )
                if tr.shape != want_shape:
                    raise ValueError(f"{tname} shape {tr.shape} != expected {want_shape}")
            if not np.any(tr):
                raise ValueError(f"{tname} is all-zero")
            required_tensor_bytes += int(tr.nbytes)

            inter_name = f"{pre}{wk}.{proj}.{'suh' if proj == 'down' else 'svh'}"
            block_name = f"{pre}{wk}.{proj}.{'sv_block' if proj == 'down' else 'su_block'}"
            for sname in (inter_name, block_name):
                if sname not in tensors:
                    raise ValueError(f"piece missing required side vector {sname!r}")
                sv = tensors[sname]
                if sv.dtype != np.float16 or sv.ndim != 2 or sv.shape[0] != 1:
                    raise ValueError(f"{sname} invalid dtype/shape {sv.dtype}/{sv.shape}")
                if not np.isfinite(sv).all() or not np.any(sv):
                    raise ValueError(f"{sname} must be finite and not all-zero")
                required_tensor_bytes += int(sv.nbytes)
            if intermediate_size is not None and tensors[inter_name].shape != (1, intermediate_size):
                raise ValueError(f"{inter_name} shape {tensors[inter_name].shape} != (1, {intermediate_size})")
            if tensors[block_name].shape != (1, h_dim // 128):
                raise ValueError(f"{block_name} shape {tensors[block_name].shape} != (1, {h_dim // 128})")

    # Enforce PIECE.md maxPieceBytes = 2 * sum(required_tensor_bytes) + 16 MiB.
    max_piece_bytes = 2 * required_tensor_bytes + MAX_PIECE_OVERHEAD_BYTES
    if len(data) > max_piece_bytes:
        raise ValueError(f"piece size {len(data)} exceeds maxPieceBytes cap {max_piece_bytes}")

    if expected_refine and uses_pmcgx:
        want_suffix = "pass 2 again at steps " + ",".join(str(r) for r in expected_refine)
        if not meta.get("tail_biting", "").endswith(want_suffix):
            raise ValueError(f"tail_biting {meta.get('tail_biting')!r} must end with {want_suffix!r}")

    # Pre-upload decode & reconstruction parity check against source weights_hf (PIECE.md C5).
    if weights_hf is not None:
        decoded = decode_piece_bytes(data)
        proj_index = {"gate": 0, "up": 1, "down": 2}
        herr_tensor = tensors.get(f"{pre}herr")
        has_hess_spec = hessians is not None
        eff_h_gu = hessians.h_gu if hessians is not None else h_gu
        eff_h_down = hessians.h_down if hessians is not None else h_down

        for proj in projs:
            if proj not in weights_hf:
                raise ValueError(f"weights_hf missing projection {proj!r} for pre-upload verification")
            w_ref_hf = np.asarray(weights_hf[proj], dtype=np.float32)
            w_ref = w_ref_hf.T.astype(np.float64)
            w_norm2 = float(np.sum(w_ref * w_ref))
            h_mat = eff_h_down if proj == "down" else eff_h_gu
            plain_by_k: list[tuple[float, float]] = []

            for wi, k in enumerate(active_widths):
                if (k, proj) not in decoded:
                    raise ValueError(f"decode_piece_bytes missing ({k}, {proj})")
                w_dec_hf = decoded[(k, proj)]
                if w_dec_hf.shape != w_ref_hf.shape:
                    raise ValueError(
                        f"decoded shape {w_dec_hf.shape} != reference shape {w_ref_hf.shape} for (K={k}, {proj})"
                    )
                if not np.isfinite(w_dec_hf).all():
                    raise ValueError(f"decoded weight for (K={k}, {proj}) contains non-finite values")
                w_dec = w_dec_hf.T.astype(np.float64)
                dw = w_dec - w_ref
                plain_err = float(np.sum(dw * dw)) / w_norm2 if w_norm2 > 0.0 else float(np.sum(dw * dw))
                if not math.isfinite(plain_err) or plain_err > max_plain_err:
                    raise ValueError(
                        f"decoded plain_err={plain_err:.6g} for (K={k}, {proj}) is non-finite or exceeds {max_plain_err}"
                    )
                plain_by_k.append((float(k), plain_err))

                if herr_tensor is not None:
                    pi = proj_index[proj]
                    if herr_tensor.ndim != 3 or herr_tensor.shape[0] != 1 or wi >= herr_tensor.shape[1] or pi >= herr_tensor.shape[2]:
                        raise ValueError(f"{pre}herr has unexpected shape {herr_tensor.shape}")
                    stored_herr = float(herr_tensor[0, wi, pi])
                    if h_mat is not None:
                        h64 = np.asarray(h_mat, dtype=np.float64)
                        den = float(np.sum(w_ref * (h64 @ w_ref)))
                        recomputed_herr = float(np.sum(dw * (h64 @ dw))) / den if den > 0.0 else float("nan")
                        if math.isnan(recomputed_herr):
                            if not math.isnan(stored_herr):
                                raise ValueError(
                                    f"stored herr={stored_herr} != NaN expected for zero Hessian denom on (K={k}, {proj})"
                                )
                        elif not math.isfinite(stored_herr) or not math.isclose(
                            recomputed_herr, stored_herr, rel_tol=herr_rtol, abs_tol=herr_atol
                        ):
                            raise ValueError(
                                f"recomputed herr={recomputed_herr:.6g} disagrees with stored herr={stored_herr:.6g} "
                                f"for (K={k}, {proj})"
                            )
                    elif has_hess_spec:
                        if not math.isnan(stored_herr):
                            raise ValueError(
                                f"identity Hessian piece must report NaN herr for (K={k}, {proj}), got {stored_herr}"
                            )

            plain_by_k.sort(key=lambda item: item[0])
            for (k_prev, err_prev), (k_next, err_next) in zip(plain_by_k, plain_by_k[1:]):
                if k_next > k_prev and ((w_norm2 > 0.0 and err_next >= err_prev) or err_next > err_prev):
                    raise ValueError(
                        f"decoded plain_err is non-monotonic across widths for {proj}: "
                        f"K={k_prev} ({err_prev:.6g}) -> K={k_next} ({err_next:.6g})"
                    )

    return header, meta


def decode_piece_bytes(data: bytes | memoryview) -> dict[tuple[float, str], np.ndarray]:
    """Decode every (width, projection) in an exlr8-v2-job piece to HF (out, in) float32 weights (PIECE.md)."""
    tensors, meta = load_safetensors_bytes(data)
    is_shared = meta["experts"] == "none"
    pre = "shared." if is_shared else ""
    active_s = meta["shared_widths"] if is_shared else meta["widths"]
    active_widths = [float(w) if "." in w else int(w) for w in active_s.split(",") if w]
    signs_in = tensors["signs.in"].astype(np.float32)
    signs_out = tensors["signs.out"].astype(np.float32)

    out: dict[tuple[float, str], np.ndarray] = {}
    for k in active_widths:
        wk = f"k{width_key(k)}"
        cb_text = meta.get(f"codebook_{wk}") or meta["codebook"]
        cb = cb_text.replace(",", " ").split()[0]
        for proj in ("gate", "up", "down"):
            tname = f"{pre}{wk}.{proj}.trellis"
            if tname not in tensors:
                continue
            tr = tensors[tname][0]  # I16 [in/16, out/16, 16*K]
            k16, n16 = tr.shape[0], tr.shape[1]
            tiles = decode_tiles(tr.reshape(-1, tr.shape[2]), k, cb)
            t_grid = tiles.reshape(k16, n16, 16, 16).transpose(0, 2, 1, 3).reshape(16 * k16, 16 * n16)
            if proj == "down":
                suh = tensors[f"{pre}{wk}.down.suh"][0].astype(np.float32)
                svh = signs_out * np.repeat(tensors[f"{pre}{wk}.down.sv_block"][0].astype(np.float32), 128)
            else:
                suh = signs_in * np.repeat(tensors[f"{pre}{wk}.{proj}.su_block"][0].astype(np.float32), 128)
                svh = tensors[f"{pre}{wk}.{proj}.svh"][0].astype(np.float32)
            w_in_out = reconstruct(t_grid, suh, svh)
            out[(k, proj)] = np.ascontiguousarray(w_in_out.T, dtype=np.float32)
    return out
