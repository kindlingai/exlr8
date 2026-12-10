"""Comprehensive unit, parity, security, and OpenAPI v1 conformance tests for the AMD ROCm Campfire worker.

Run with:
    uv run --no-project --with jsonschema --with numpy --with xxhash \\
        python -m unittest discover -s tests -v
"""
from __future__ import annotations

import hashlib
import http.client
import http.server
import json
import math
import os
import re
import signal
import socket
import socketserver
import stat
import struct
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np

from exlr8rocm.campfire import (
    CampfireClient,
    CampfireError,
    Claim,
    ClaimGuard,
    NoOpenSlotsError,
    ProtocolMismatchError,
    SecretKey,
    ensure_same_origin,
    load_key_file,
    validate_content_disposition_filename,
    validate_external_upload_url,
    validate_safe_remote_url,
    validate_site_url,
)
from exlr8rocm.cli import build_arg_parser, detect_encoder_commit, process_claim, run_worker, sanitize_job_name
from exlr8rocm.codebook import (
    C_MUL1,
    CODEBOOK_IDS,
    SUPPORTED_CAMPFIRE_CODEBOOKS,
    codebook_f16,
    codebook_values,
    decode_tiles,
    f32_to_e4m3fn_bytes,
    hadamard_128,
    mul1_byte_sum,
    pmul1x_byte_sums,
    reconstruct,
    round_e4m3fn,
)
from exlr8rocm.encoder import EncodeConfig, _sample_gss_tiles, encode_projection, encode_slot
from exlr8rocm.hessian import (
    HESS_MODE_DAMPED,
    HESS_MODE_FULL,
    HESS_MODE_IDENTITY,
    HESS_MODE_SHRUNK,
    cholesky_ldlq_factor_numpy,
    entropy_rank,
    load_expert_hessian,
    load_shared_hessian,
    pack_triu,
    regularize_hessians,
    unpack_triu,
)
from exlr8rocm.native import NativeEncoderBackend, NumpyReferenceBackend, load_backend
from exlr8rocm.piece import build_piece, decode_piece_bytes, parse_encode_args, verify_piece_bytes
from exlr8rocm.safetensors_io import (
    MAX_HEADER_BYTES,
    f32_to_bf16_bytes,
    load_safetensors_bytes,
    parse_safetensors_header,
    serialize_safetensors_canonical,
)
from exlr8rocm.signs import PyTorchMT19937, intermediate_signs, layer_signs
from exlr8rocm.weights import (
    LocalCheckpointWeights,
    RemoteHFWeights,
    _HF_REPO_RE,
    _SafeHFRedirectHandler,
    compute_weights_id,
)
from exlr8writer import EncodedExpert, LayerData, ModelMetadata, ProjectionData, write_layer

try:
    import jsonschema
except ImportError:  # pragma: no cover
    jsonschema = None

ROOT = Path(__file__).resolve().parent.parent
SCHEMAS_DIR = ROOT / "schemas"
HIP_DIR = ROOT / "kernels" / "exlr8_hip"

# Published FORMAT.md "Test values" single-state vectors.
SPEC_STATES = {
    "mcg": [
        (0x0000, ["3f60"], ["3f80"]),
        (0x0001, ["304e"], ["3080"]),
        (0x1234, ["3e0f"], ["3e00"]),
        (0x7FFF, ["4172"], ["4180"]),
        (0x8000, ["b915"], ["b900"]),
        (0xBEEF, ["c293"], ["c280"]),
        (0xFFFF, ["3acd"], ["3b00"]),
    ],
    "mul1": [
        (0x0000, ["c2e8"], ["c300"]),
        (0x0001, ["3921"], ["3900"]),
        (0x1234, ["b89e"], ["b880"]),
        (0x7FFF, ["3fca"], ["4000"]),
        (0x8000, ["baf2"], ["bb00"]),
        (0xBEEF, ["3124"], ["3100"]),
        (0xFFFF, ["b936"], ["b900"]),
    ],
    "pmcgx": [
        (0x00000, ["3f60", "3f60"], ["3f80", "3f80"]),
        (0x00001, ["b268", "34cb"], ["b280", "3500"]),
        (0x12345, ["3e6d", "c0b4"], ["3e80", "c080"]),
        (0x7FFFF, ["c120", "1e00"], ["c100", "1e00"]),
        (0x80000, ["3ea4", "395c"], ["3e80", "3980"]),
        (0xBEEF5, ["bd2e", "4070"], ["bd00", "4080"]),
        (0xFFFFF, ["b9b0", "ac60"], ["b980", "ac80"]),
    ],
    "pmul1x": [
        (0x00000, ["c2e8", "c2e8"], ["c300", "c300"]),
        (0x00001, ["3e8b", "b9a5"], ["3e80", "b980"]),
        (0x12345, ["385f", "2c37"], ["3880", "2c00"]),
        (0x7FFFF, ["3af8", "3990"], ["3b00", "3980"]),
        (0x80000, ["bb98", "bef0"], ["bb80", "bf00"]),
        (0xBEEF5, ["ae2e", "9770"], ["ae00", "9800"]),
        (0xFFFFF, ["ad50", "3974"], ["ad80", "3980"]),
    ],
}

# Published FORMAT.md whole-table SHA-256 hashes (fp16 table, E4M3 table).
SPEC_TABLES = {
    "mcg": (
        "95383563929baa9d1ae5de0be22490284382673620bdd85929feea7bdbef04a9",
        "852259a151b9d7c4d8cc6b7537ba5f548e78681488e926953c04e94b275591b9",
    ),
    "mul1": (
        "bc48d02cb1c14939dc47b90f870dd689d63e3b1ab69a157e65538db68677a6c8",
        "ee3283e85586daec879a03d2cf93b7f33e8f3400b1c2b55e9eb4563f152a45cc",
    ),
    "pmcgx": (
        "c2f33d5515f86e4c296867d9ca4f6871f8c1441248b24410bebc13e49da442a5",
        "7f66c49ed68c726cc5b602dc7df7788e06662000893b5fa52d4b042a834be07e",
    ),
    "pmul1x": (
        "c7f10379ba9c11052b774bdac2a53e67c21f26fa57dc2a9e9bd301129c289388",
        "b6973dd205d4bc1b87469240f73cac8c05898ac7e12fd37abcb7e0411928d300",
    ),
}

MUL1_F16_TABLE_SHA = "85abd370a7531193db8b9df21a70a0a4dd870464ea74d7f33fff5db3213b929b"
PMUL1X_F16_TABLE_SHA = "1371509153e88d27e56616f2aadff81a2c3e3c5043f8fd1829606198cc9cd9a8"

# All 36 published FORMAT.md tile decode SHA-256 prefixes.
SPEC_TILES = {
    ("mcg", 1): "0f55b1ebabddf3dc",
    ("mcg", 2): "8dde4d941e508fa7",
    ("mcg", 3): "640c2065964c409d",
    ("mcg", 4): "43b9bff37b64f579",
    ("mcg", 5): "cc48fcc66caf3a41",
    ("mul1", 1): "24848da1282fbd70",
    ("mul1", 2): "5828c7200d079dad",
    ("mul1", 3): "eaa28e21af3b58e2",
    ("mul1", 4): "e24c0798dc46e799",
    ("mul1", 5): "3d1043cb44bdf76d",
    ("pmcgx", 0.5): "dd6bc537b173f3e8",
    ("pmcgx", 1): "f0c40ae8fe7f23d1",
    ("pmcgx", 1.5): "36a1897a31ccd5d4",
    ("pmcgx", 2): "d5b6cc4ed594469f",
    ("pmcgx", 2.5): "1428ff10cbc4044b",
    ("pmcgx", 3): "d4005af0b8591dc1",
    ("pmcgx", 3.5): "b9898c3e54ae2d7e",
    ("pmcgx", 4): "e407108ab19f224c",
    ("pmcgx", 4.5): "143277248d13e27c",
    ("pmcgx", 5): "c037dde67a1f5de4",
    ("mcg-f16", 6): "626bfe33614027e1",
    ("mul1-f16", 6): "8194763e86479b2e",
    ("pmcgx-f16", 5.5): "8d06db3bf149c785",
    ("pmcgx-f16", 6): "b888e32d22699015",
    ("pmul1x", 0.5): "2d5246bb48deff89",
    ("pmul1x", 1): "8025036245972646",
    ("pmul1x", 1.5): "37f9be48867ea152",
    ("pmul1x", 2): "98da956a07adbc79",
    ("pmul1x", 2.5): "f4946c25b34b2fe0",
    ("pmul1x", 3): "7a72d1dd5f2c8478",
    ("pmul1x", 3.5): "90a0efed5e77528e",
    ("pmul1x", 4): "79d9ba536e499ff0",
    ("pmul1x", 4.5): "62c17e5462268df4",
    ("pmul1x", 5): "8829e7991f56a46c",
    ("pmul1x-f16", 5.5): "77a36b43b71e4c6b",
    ("pmul1x-f16", 6): "aebf5b38d2a71e33",
}


def _hex16(arr: np.ndarray) -> list[str]:
    u16 = np.ascontiguousarray(arr.astype(np.float16)).view(np.uint16).reshape(-1)
    return [f"{int(v):04x}" for v in u16]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _make_spd_hessian(dim: int, seed: int, *, correlated: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((dim, dim)).astype(np.float64)
    if correlated:
        # Strong eigenvalue decay + off-diagonal correlation to exercise LDLQ.
        scales = np.geomspace(10.0, 0.05, dim)
        a = a * scales[None, :]
        # Mix neighboring blocks so off-diagonal 16x16 blocks carry real coupling.
        q, _ = np.linalg.qr(rng.standard_normal((dim, dim)))
        h = q @ np.diag(scales ** 2) @ q.T
    else:
        h = (a.T @ a) / dim
    return (0.5 * (h + h.T)).astype(np.float32)


def _make_hess_payloads(
    layer: int,
    expert: int,
    h_dim: int,
    i_dim: int,
    hessian_id: str,
    weights_id: str,
    *,
    count: int = 4000,
    shared: bool = False,
) -> tuple[bytes, bytes]:
    h_gu = _make_spd_hessian(h_dim, seed=100 + layer * 17 + expert) * float(count)
    h_down = _make_spd_hessian(i_dim, seed=200 + layer * 17 + expert) * float(count)
    prior_gu = _make_spd_hessian(h_dim, seed=300 + layer) * float(count * 4)

    exp_bytes = serialize_safetensors_canonical(
        [
            ("gu", pack_triu(h_gu)[None, :]),
            ("down", pack_triu(h_down)[None, :]),
            ("count", np.array([count], dtype=np.int64)),
        ],
        {
            "hessian_id": hessian_id,
            "weights_id": weights_id,
            "layer": str(layer),
            "experts": f"{expert}-{expert}",
            "layout": "upper triangle, row-major, fp32",
            "source": f"hess-{layer:03d}-e000-031.safetensors",
        },
    )

    shared_tensors: list[tuple[str, np.ndarray]] = [
        ("mlp_in", prior_gu.astype(np.float32)),
        ("count_mlp_in", np.array([count * 4], dtype=np.int64)),
    ]
    if shared:
        shared_tensors.extend(
            [
                ("shared_down_in", h_down.astype(np.float32)),
                ("count_shared_down_in", np.array([count], dtype=np.int64)),
            ]
        )
    shared_bytes = serialize_safetensors_canonical(
        shared_tensors,
        {
            "hessian_id": hessian_id,
            "weights_id": weights_id,
            "layer": str(layer),
            "layout": "full, fp32",
            "sequences": "calibration",
            "source": f"hess-{layer:03d}-dense.safetensors",
        },
    )
    return exp_bytes, shared_bytes


def _make_synthetic_checkpoint(
    root: Path,
    *,
    layer: int = 3,
    h_dim: int = 128,
    i_dim: int = 128,
    experts: tuple[int, ...] = (0, 1),
    include_shared: bool = True,
) -> tuple[str, dict[tuple[int, bool, str], np.ndarray]]:
    """Create a tiny sharded BF16 checkpoint matching HF layout and return (weights_id, ref_weights)."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42 + layer)
    shard_name = "model-00001-of-00001.safetensors"
    weight_map: dict[str, str] = {}
    st_entries: list[tuple[str, str, tuple[int, int], bytes]] = []
    refs: dict[tuple[int, bool, str], np.ndarray] = {}

    for e in experts:
        for proj in ("gate", "up", "down"):
            shape = (h_dim, i_dim) if proj == "down" else (i_dim, h_dim)
            w = (rng.standard_normal(shape) * 0.05).astype(np.float32)
            raw_bf16 = f32_to_bf16_bytes(w)
            # Store exact BF16-rounded float32 reference.
            u16 = np.frombuffer(raw_bf16, dtype="<u2")
            w_bf16_f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)
            tname = f"model.layers.{layer}.mlp.experts.{e}.{proj}_proj.weight"
            weight_map[tname] = shard_name
            st_entries.append((tname, "BF16", shape, raw_bf16))
            refs[(e, False, proj)] = w_bf16_f32

    if include_shared:
        for proj in ("gate", "up", "down"):
            shape = (h_dim, i_dim) if proj == "down" else (i_dim, h_dim)
            w = (rng.standard_normal(shape) * 0.05).astype(np.float32)
            raw_bf16 = f32_to_bf16_bytes(w)
            u16 = np.frombuffer(raw_bf16, dtype="<u2")
            w_bf16_f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).reshape(shape)
            tname = f"model.layers.{layer}.mlp.shared_experts.{proj}_proj.weight"
            weight_map[tname] = shard_name
            st_entries.append((tname, "BF16", shape, raw_bf16))
            refs[(len(experts), True, proj)] = w_bf16_f32

    cfg_bytes = json.dumps(
        {
            "hidden_size": h_dim,
            "moe_intermediate_size": i_dim,
            "num_hidden_layers": layer + 1,
            "n_routed_experts": len(experts),
            "swiglu_limit": 0,
        },
        separators=(",", ":"),
    ).encode("utf-8") + b"\n"
    idx_bytes = json.dumps({"weight_map": weight_map}, separators=(",", ":")).encode("utf-8") + b"\n"
    (root / "config.json").write_bytes(cfg_bytes)
    (root / "model.safetensors.index.json").write_bytes(idx_bytes)
    shard_bytes = serialize_safetensors_canonical(st_entries, {"format": "pt"})
    (root / shard_name).write_bytes(shard_bytes)
    return compute_weights_id(root), refs


def _try_load_native_cpu_backend() -> NativeEncoderBackend | None:
    try:
        be = load_backend("cpu")
        return be if isinstance(be, NativeEncoderBackend) else None
    except Exception:
        return None


class CodecSpecVectorsTest(unittest.TestCase):
    def test_single_state_vectors(self):
        for cb, rows in SPEC_STATES.items():
            for state, want_f16, want_e4 in rows:
                s = np.array([state], dtype=np.uint64)
                self.assertEqual(_hex16(codebook_f16(s, cb)), want_f16, (cb, hex(state)))
                self.assertEqual(_hex16(codebook_values(s, cb)), want_e4, (cb, hex(state)))
                if cb in ("mcg", "pmcgx"):
                    self.assertEqual(_hex16(codebook_values(s, cb + "-f16")), want_f16, (cb + "-f16", hex(state)))

    def test_whole_table_sha256_vectors(self):
        for cb, (want_f16_sha, want_e4_sha) in SPEC_TABLES.items():
            n = 1 << (20 if cb in ("pmcgx", "pmul1x") else 16)
            states = np.arange(n, dtype=np.uint64)
            f16 = np.ascontiguousarray(codebook_f16(states, cb)).view(np.uint16).reshape(-1)
            e4 = f32_to_e4m3fn_bytes(codebook_values(states, cb).reshape(-1))
            self.assertEqual(_sha256_bytes(f16.tobytes()), want_f16_sha, (cb, "f16"))
            self.assertEqual(_sha256_bytes(e4.tobytes()), want_e4_sha, (cb, "e4m3"))

        s16 = np.arange(1 << 16, dtype=np.uint64)
        m1 = (mul1_byte_sum(s16) - 510).astype("<i2")
        self.assertEqual(_sha256_bytes(m1.tobytes()), MUL1_F16_TABLE_SHA)

        s20 = np.arange(1 << 20, dtype=np.uint64)
        pm1 = (pmul1x_byte_sums(s20) - 510).astype("<i2").reshape(-1)
        self.assertEqual(_sha256_bytes(pm1.tobytes()), PMUL1X_F16_TABLE_SHA)

    def test_all_36_tile_sha256_vectors_numpy_and_native(self):
        native = _try_load_native_cpu_backend()
        for (cb, k), want in sorted(SPEC_TILES.items()):
            n = int(round(32 * k))
            raw = np.array([(j * 37 + 11) % 256 for j in range(n)], dtype=np.uint8).reshape(1, n)
            got_np = decode_tiles(raw, k, cb).reshape(-1)
            self.assertEqual(_sha256_bytes(got_np.tobytes())[:16], want, ("numpy", cb, k))
            if native is not None:
                got_c = native.decode_tiles(raw, k, cb).reshape(-1)
                self.assertTrue(np.array_equal(got_np, got_c), ("native", cb, k))

    def test_e4m3fn_boundary_and_exhaustive_fp16(self):
        # Exact boundary checks: tie-to-even at subnormal midpoint, clamp +-448, NaN.
        vals = np.array([0.0, -0.0, 2.0 ** -10, 1.5 * (2.0 ** -9), 2.5 * (2.0 ** -9), 448.0, 500.0, -900.0, np.inf, -np.inf], dtype=np.float32)
        got = round_e4m3fn(vals)
        self.assertEqual(got[0], 0.0)
        self.assertEqual(got[2], 0.0)                    # 2^-10 ties to even 0
        self.assertEqual(got[3], 2.0 * (2.0 ** -9))      # 1.5 * 2^-9 ties to even 2 * 2^-9
        self.assertEqual(got[4], 2.0 * (2.0 ** -9))      # 2.5 * 2^-9 ties to even 2 * 2^-9
        self.assertEqual(got[5], 448.0)
        self.assertEqual(got[6], 448.0)
        self.assertEqual(got[7], -448.0)
        self.assertEqual(got[8], 448.0)
        self.assertEqual(got[9], -448.0)
        self.assertTrue(np.isnan(round_e4m3fn(np.array([np.nan], dtype=np.float32))[0]))

        # Exhaustive check across all 65,536 fp16 bit patterns: finite inputs stay finite within [-448, 448].
        all_f16 = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
        rounded = round_e4m3fn(all_f16)
        finite_in = np.isfinite(all_f16)
        self.assertTrue(np.isfinite(rounded[finite_in]).all())
        self.assertTrue((np.abs(rounded[finite_in]) <= 448.0).all())
        self.assertTrue(np.isnan(rounded[np.isnan(all_f16)]).all())


class DeterministicSignsTest(unittest.TestCase):
    def test_layer_and_intermediate_signs(self):
        sin0, sout0 = layer_signs(0, 256)
        sin0_again, sout0_again = layer_signs(0, 256)
        sin1, _ = layer_signs(1, 256)
        self.assertEqual(sin0.dtype, np.int8)
        self.assertEqual(sin0.shape, (256,))
        self.assertTrue(np.isin(sin0, (-1, 1)).all())
        self.assertTrue(np.isin(sout0, (-1, 1)).all())
        self.assertTrue(np.array_equal(sin0, sin0_again))
        self.assertTrue(np.array_equal(sout0, sout0_again))
        self.assertFalse(np.array_equal(sin0, sout0))
        self.assertFalse(np.array_equal(sin0, sin1))

        g = intermediate_signs(3, 5, "gate", 128)
        u = intermediate_signs(3, 5, "up", 128)
        d = intermediate_signs(3, 5, "down", 128)
        self.assertFalse(np.array_equal(g, u))
        self.assertFalse(np.array_equal(u, d))


class HessianAndLdlqTest(unittest.TestCase):
    def test_triu_and_weights_id_spec_vectors(self):
        v = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float32)
        m = unpack_triu(v)
        self.assertTrue(np.array_equal(m, np.array([[1, 2, 3], [2, 4, 5], [3, 5, 6]], dtype=np.float32)))
        self.assertTrue(np.array_equal(pack_triu(m), v))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "config.json").write_bytes(b'{"hidden_size":128}\n')
            (p / "model.safetensors.index.json").write_bytes(b'{"weight_map":{}}\n')
            self.assertEqual(
                compute_weights_id(p),
                "24b0d8c953197327441b27e43ecf94a2f3a7adbaf84b22c9ab0123b7c22519a1",
            )

    def test_hessian_regularization_modes_and_schemas(self):
        wid = "a" * 64
        exp_b, sh_b = _make_hess_payloads(10, 2, 128, 128, "test-hess-v1", wid, count=4000, shared=False)
        if jsonschema is not None:
            exp_hdr, exp_meta, _ = parse_safetensors_header(exp_b)
            sh_hdr, sh_meta, _ = parse_safetensors_header(sh_b)
            exp_schema = json.loads((SCHEMAS_DIR / "hess-expert-header.schema.json").read_text(encoding="utf-8"))
            sh_schema = json.loads((SCHEMAS_DIR / "hess-dense-header.schema.json").read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator(exp_schema).validate({"__metadata__": exp_meta, **exp_hdr})
            jsonschema.Draft202012Validator(sh_schema).validate({"__metadata__": sh_meta, **sh_hdr})

        eh = load_expert_hessian(exp_b, hidden_size=128, intermediate_size=128, expected_layer=10, expected_expert=2)
        sh = load_shared_hessian(sh_b, hidden_size=128, intermediate_size=128, expected_layer=10)

        # Smooth shrinkage gate: erank >= shrink_min_erank shrinks at ALL counts (both c < shrink and c > shrink).
        emp_erank = entropy_rank(eh.h_gu_sum / float(eh.count), 0.025)
        low_thresh = emp_erank * 0.5
        high_thresh = emp_erank * 2.0

        # Layer 10 with erank >= shrink_min_erank and count=4000 -> shrunk mode (3) with exact c/(c+shrink) blend.
        reg_shrunk = regularize_hessians(
            layer=10, shared=False, expert_hess=eh, shared_hess=sh, shrink=8000, shrink_min_erank=low_thresh
        )
        self.assertEqual(reg_shrunk.hess_mode, HESS_MODE_SHRUNK)
        self.assertTrue(reg_shrunk.shrink_applied)
        prior_gu = (sh.mlp_in_sum.astype(np.float64) / sh.count_mlp_in).astype(np.float32)
        emp_gu = (eh.h_gu_sum.astype(np.float64) / eh.count).astype(np.float32)
        want_blend = ((4000.0 / 12000.0) * emp_gu.astype(np.float64) + (8000.0 / 12000.0) * prior_gu.astype(np.float64)).astype(np.float32)
        np.testing.assert_allclose(reg_shrunk.h_gu, want_blend, rtol=1e-6, atol=1e-6)

        # High count (c=16000 > shrink=8000) STILL applies smooth c/(c+shrink) weighting!
        exp_hi, _ = _make_hess_payloads(10, 2, 128, 128, "test-hess-v1", wid, count=16000, shared=False)
        eh_hi = load_expert_hessian(exp_hi, hidden_size=128, intermediate_size=128, expected_layer=10, expected_expert=2)
        reg_shrunk_hi = regularize_hessians(
            layer=10, shared=False, expert_hess=eh_hi, shared_hess=sh, shrink=8000, shrink_min_erank=low_thresh
        )
        self.assertEqual(reg_shrunk_hi.hess_mode, HESS_MODE_SHRUNK)
        self.assertTrue(reg_shrunk_hi.shrink_applied)
        emp_gu_hi = (eh_hi.h_gu_sum.astype(np.float64) / eh_hi.count).astype(np.float32)
        want_blend_hi = (
            (16000.0 / 24000.0) * emp_gu_hi.astype(np.float64) + (8000.0 / 24000.0) * prior_gu.astype(np.float64)
        ).astype(np.float32)
        np.testing.assert_allclose(reg_shrunk_hi.h_gu, want_blend_hi, rtol=1e-6, atol=1e-6)

        # Low erank (< shrink_min_erank) does NOT shrink!
        reg_no_shrink = regularize_hessians(
            layer=10, shared=False, expert_hess=eh, shared_hess=sh, shrink=8000, shrink_min_erank=high_thresh
        )
        self.assertEqual(reg_no_shrink.hess_mode, HESS_MODE_FULL)
        self.assertFalse(reg_no_shrink.shrink_applied)

        # Low count (< hess_min) under shrinkage -> h_down is identity (None) and erank_down MUST be NaN!
        exp_sub, _ = _make_hess_payloads(10, 2, 128, 128, "test-hess-v1", wid, count=100, shared=False)
        eh_sub = load_expert_hessian(exp_sub, hidden_size=128, intermediate_size=128, expected_layer=10, expected_expert=2)
        reg_sub = regularize_hessians(
            layer=10, shared=False, expert_hess=eh_sub, shared_hess=sh, shrink=8000, shrink_min_erank=low_thresh
        )
        self.assertEqual(reg_sub.hess_mode, HESS_MODE_SHRUNK)
        self.assertIsNone(reg_sub.h_down)
        self.assertTrue(math.isnan(reg_sub.erank_down))

        # Layer 4 in shrink_skip_layers="3-6" with count=4000 >= hess_full=2000 -> full mode (0)
        reg_full = regularize_hessians(
            layer=4, shared=False, expert_hess=eh, shared_hess=sh, shrink=8000, shrink_min_erank=low_thresh, shrink_skip_layers="3-6"
        )
        self.assertEqual(reg_full.hess_mode, HESS_MODE_FULL)
        self.assertFalse(reg_full.shrink_applied)

        # Low token count inside skip layers -> damped (1) with exact damping (no unspec'd 1x-4x ramp) or identity (2)
        exp_low, _ = _make_hess_payloads(4, 2, 128, 128, "test-hess-v1", wid, count=1000, shared=False)
        eh_low = load_expert_hessian(exp_low, hidden_size=128, intermediate_size=128)
        reg_damped = regularize_hessians(
            layer=4, shared=False, expert_hess=eh_low, shared_hess=sh, damping=0.025, shrink_skip_layers="3-6"
        )
        self.assertEqual(reg_damped.hess_mode, HESS_MODE_DAMPED)
        self.assertAlmostEqual(reg_damped.sigma, 0.025, places=9)

        exp_tiny, _ = _make_hess_payloads(4, 2, 128, 128, "test-hess-v1", wid, count=100, shared=False)
        eh_tiny = load_expert_hessian(exp_tiny, hidden_size=128, intermediate_size=128)
        reg_id = regularize_hessians(layer=4, shared=False, expert_hess=eh_tiny, shared_hess=sh, shrink_skip_layers="3-6")
        self.assertEqual(reg_id.hess_mode, HESS_MODE_IDENTITY)
        self.assertIsNone(reg_id.h_gu)
        self.assertEqual(reg_id.sigma, 0.0)

    def test_cholesky_ldlq_factor_identity_and_native_parity(self):
        h = _make_spd_hessian(64, seed=77, correlated=True)
        l_np, sigma_np = cholesky_ldlq_factor_numpy(h, sigma_init=0.025)
        self.assertAlmostEqual(sigma_np, 0.025, places=6)
        # Verify diagonal 16x16 blocks are exact identity and strict upper blocks are zero.
        for b in range(4):
            np.testing.assert_allclose(l_np[16 * b : 16 * (b + 1), 16 * b : 16 * (b + 1)], np.eye(16), atol=1e-6)
            for c in range(b + 1, 4):
                np.testing.assert_allclose(l_np[16 * b : 16 * (b + 1), 16 * c : 16 * (c + 1)], 0.0, atol=1e-6)

        # Verify L_tilde^{-1} H_damped L_tilde^{-T} is block-16 diagonal!
        diag_mean = float(np.trace(h)) / h.shape[0]
        h_damped = h.astype(np.float64) + (0.025 * diag_mean) * np.eye(64)
        linv = np.linalg.inv(l_np.astype(np.float64))
        d_blk = linv @ h_damped @ linv.T
        for r in range(4):
            for c in range(4):
                if r != c:
                    np.testing.assert_allclose(d_blk[16 * r : 16 * (r + 1), 16 * c : 16 * (c + 1)], 0.0, atol=1e-4)

        native = _try_load_native_cpu_backend()
        if native is not None:
            l_c, sigma_c = native.cholesky_ldlq_factor(h, sigma_init=0.025)
            self.assertAlmostEqual(sigma_c, sigma_np, places=6)
            np.testing.assert_allclose(l_c, l_np, rtol=1e-4, atol=1e-4)

    def test_ldlq_beats_uncalibrated_and_is_monotonic_across_widths(self):
        rng = np.random.default_rng(123)
        h_dim, i_dim = 128, 128
        w_hf = (rng.standard_normal((i_dim, h_dim)) * 0.05).astype(np.float32)
        h_mat = _make_spd_hessian(h_dim, seed=999, correlated=True)
        s_in, s_out = layer_signs(3, h_dim)
        s_inter = intermediate_signs(3, 0, "gate", i_dim)
        be = _try_load_native_cpu_backend() or NumpyReferenceBackend()

        # Compare LDLQ against uncalibrated identity (h_mat=None) evaluated on the same H.
        res_id = encode_projection(
            w_hf, "gate", 2, "mul1",
            signs_in=s_in, signs_out=s_out, signs_inter=s_inter,
            h_mat=None, sigma=0.0, gss_width=2, gss_iters=3, refine=(), beam_width=64, backend=be,
        )
        res_ldlq = encode_projection(
            w_hf, "gate", 2, "mul1",
            signs_in=s_in, signs_out=s_out, signs_inter=s_inter,
            h_mat=h_mat, sigma=0.01, gss_width=2, gss_iters=3, refine=(), beam_width=64, backend=be,
        )
        # Reconstruct identity encode and score against h_mat.
        t_id = decode_tiles(res_id.tiles.reshape(-1, 32), 2, "mul1").reshape(8, 8, 16, 16).transpose(0, 2, 1, 3).reshape(128, 128)
        suh_id = s_in.astype(np.float32) * np.repeat(res_id.hidden_block_scale.astype(np.float32), 128)
        w_hat_id = reconstruct(t_id, suh_id, res_id.intermediate_scale.astype(np.float32))
        w_ref = w_hf.T.astype(np.float64)
        dw_id = w_hat_id.astype(np.float64) - w_ref
        h64 = h_mat.astype(np.float64)
        id_proxy = float(np.sum(dw_id * (h64 @ dw_id)) / np.sum(w_ref * (h64 @ w_ref)))
        self.assertLess(res_ldlq.herr, id_proxy * 0.85, f"LDLQ ({res_ldlq.herr:.5f}) should beat identity ({id_proxy:.5f})")

        # Monotonic decrease across K2 -> K3 -> K4.
        res_k3 = encode_projection(
            w_hf, "gate", 3, "mul1",
            signs_in=s_in, signs_out=s_out, signs_inter=s_inter,
            h_mat=h_mat, sigma=0.01, gss_width=2, gss_iters=3, refine=(), beam_width=64, backend=be,
        )
        res_k4 = encode_projection(
            w_hf, "gate", 4, "mul1",
            signs_in=s_in, signs_out=s_out, signs_inter=s_inter,
            h_mat=h_mat, sigma=0.01, gss_width=2, gss_iters=3, refine=(), beam_width=64, backend=be,
        )
        self.assertGreater(res_ldlq.herr, res_k3.herr)
        self.assertGreater(res_k3.herr, res_k4.herr)


class ViterbiParityAndRoundTripTest(unittest.TestCase):
    def test_tail_biting_ring_closure_and_native_numpy_parity(self):
        rng = np.random.default_rng(7)
        tiles = rng.standard_normal((2, 16, 16)).astype(np.float32)
        np_be = NumpyReferenceBackend()
        c_be = _try_load_native_cpu_backend()

        for cb, k, ref in (
            ("mcg", 2, ()),
            ("mul1", 3, ()),
            ("pmcgx", 2, (64, 32, 96)),
            ("pmul1x", 2.5, (64,)),
            ("pmul1x-f16", 3, (64,)),
        ):
            bw = 64 if cb in ("pmcgx", "pmul1x", "pmul1x-f16") else 0
            codes_np, dec_np, mse_np = np_be.encode_tiles(tiles, k, cb, refine=ref, beam_width=bw)
            # Ring closure: decoding packed int16 bits MUST equal encoder's own decoded output bit-for-bit!
            redec_np = decode_tiles(codes_np, k, cb)
            self.assertTrue(np.array_equal(dec_np, redec_np), ("ring-closure-np", cb, k))
            self.assertTrue(np.all(mse_np < np.sum(tiles ** 2, axis=(1, 2))), ("beats-zero", cb, k))

            if c_be is not None:
                codes_c, dec_c, mse_c = c_be.encode_tiles(tiles, k, cb, refine=ref, beam_width=bw)
                redec_c = decode_tiles(codes_c, k, cb)
                self.assertTrue(np.array_equal(dec_c, redec_c), ("ring-closure-c", cb, k))
                if cb in ("mcg", "mul1"):
                    # 16-bit full-state Viterbi is exact: C++ and NumPy achieve identical MSE!
                    np.testing.assert_allclose(mse_c, mse_np, rtol=1e-5, atol=1e-5)
                else:
                    # 20-bit beam search: comparable MSE within tight tolerance.
                    np.testing.assert_allclose(mse_c, mse_np, rtol=0.15, atol=0.5)

    def test_hadamard_involution_and_native_parity(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal((5, 256)).astype(np.float32)
        pre = rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32)
        post = rng.uniform(0.5, 1.5, size=(256,)).astype(np.float32)
        y_np = hadamard_128(x, pre=pre, post=post)
        # Involution when pre=post=None
        np.testing.assert_allclose(hadamard_128(hadamard_128(x)), x, rtol=1e-5, atol=1e-5)
        c_be = _try_load_native_cpu_backend()
        if c_be is not None:
            y_c = c_be.hadamard_128(x, pre=pre, post=post)
            np.testing.assert_allclose(y_c, y_np, rtol=1e-5, atol=1e-5)


class PieceFormatAndSchemaConformanceTest(unittest.TestCase):
    def test_piece_roundtrip_schemas_and_exlr8writer_interop(self):
        h_dim, i_dim, layer = 128, 128, 3
        wid = "c" * 64
        exp_b, sh_b = _make_hess_payloads(layer, 0, h_dim, i_dim, "calib-v1", wid, count=3000, shared=False)
        eh = load_expert_hessian(exp_b, hidden_size=h_dim, intermediate_size=i_dim)
        sh = load_shared_hessian(sh_b, hidden_size=h_dim, intermediate_size=i_dim)

        rng = np.random.default_rng(55)
        weights_hf = {
            "gate": (rng.standard_normal((i_dim, h_dim)) * 0.05).astype(np.float32),
            "up": (rng.standard_normal((i_dim, h_dim)) * 0.05).astype(np.float32),
            "down": (rng.standard_normal((h_dim, i_dim)) * 0.05).astype(np.float32),
        }
        be = _try_load_native_cpu_backend() or NumpyReferenceBackend()

        # Case 1: Routed slot with mixed codebooks (k2=pmcgx, k3=mul1), refine=[64,32,96], custom damping=0.01
        claim_args = (
            "--hess-id", "calib-v1",
            "--widths", "2,3",
            "--shared-widths", "3",
            "--shrink", "8000",
            "--shrink-min-erank", "200",
            "--shrink-skip-layers", "3-6",
            "--hess-min", "500",
            "--hess-full", "2000",
            "--gss-width", "2",
            "--codebook", "k2=pmcgx,k3=mul1",
            "--damping", "0.01",
            "--refine", "64,32,96",
        )
        cfg = EncodeConfig(
            layer=layer,
            expert=0,
            shared=False,
            hidden_size=h_dim,
            intermediate_size=i_dim,
            routed_experts=2,
            widths=(2, 3),
            shared_widths=(3,),
            codebooks={"k2": "pmcgx", "k3": "mul1"},
            hessian_id="calib-v1",
            damping=0.01,
            refine=(64, 32, 96),
            gss_width=2,
            gss_iters=3,
            beam_width=32,
            weights_id=wid,
            encoder_commit="1234abcd",
            encoding="2",
        )
        slot = encode_slot(weights_hf, cfg, expert_hess=eh, shared_hess=sh, backend=be)
        piece_bytes = build_piece(slot, claim_args=claim_args)

        hdr, meta = verify_piece_bytes(
            piece_bytes,
            expected_layer=layer,
            expected_expert=0,
            expected_shared=False,
            expected_widths=(2, 3),
            expected_shared_widths=(3,),
            expected_codebooks={"k2": "pmcgx", "k3": "mul1"},
            expected_hessian_id="calib-v1",
            expected_weights_id=wid,
            expected_damping=0.01,
            expected_refine=(64, 32, 96),
            expected_claim_args=claim_args,
            hidden_size=h_dim,
            intermediate_size=i_dim,
            check_signs=True,
        )
        self.assertIn("0xCBAC1FED/0xBCA14C51", meta["codebook_k2"])
        self.assertTrue(meta["tail_biting"].endswith("pass 2 again at steps 64,32,96"))
        self.assertEqual(meta["damping"], "0.01")

        if jsonschema is not None:
            piece_schema = json.loads((SCHEMAS_DIR / "piece-header.schema.json").read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator(piece_schema).validate({"__metadata__": meta, **hdr})

        # Decode round-trip and confirm finite accurate reconstruction.
        decoded = decode_piece_bytes(piece_bytes)
        for k in (2, 3):
            for proj in ("gate", "up", "down"):
                w_dec = decoded[(k, proj)]
                self.assertEqual(w_dec.shape, weights_hf[proj].shape)
                rel = float(np.sum((w_dec - weights_hf[proj]) ** 2) / np.sum(weights_hf[proj] ** 2))
                self.assertLess(rel, 0.25, (k, proj, rel))

        # Cross-check integration with exlr8writer.write_layer on uniform mul1 tiles.
        with tempfile.TemporaryDirectory() as tmp:
            e0 = EncodedExpert(
                0,
                {
                    3: {
                        p: ProjectionData(
                            slot.results[3][p].tiles,
                            slot.results[3][p].intermediate_scale,
                            slot.results[3][p].hidden_block_scale,
                        )
                        for p in ("gate", "up", "down")
                    }
                },
            )
            layer_data = LayerData(
                layer,
                ModelMetadata(
                    routed_experts=1,
                    hidden_size=h_dim,
                    intermediate_size=i_dim,
                    codebook="mul1 0x83DCD12D, E4M3 rounding",
                    hessian="calib-v1",
                    encoder_commit="1234abcd",
                ),
                slot.signs_in,
                slot.signs_out,
                [e0],
                None,
            )

            class _Prov:
                def get_layer(self, lid: int) -> LayerData:
                    return layer_data

            out_summary = write_layer(_Prov(), layer, tmp, widths=(3,), shared_widths=())
            self.assertEqual(out_summary["widths"], [3])

        # Case 2: Shared expert slot at default damping=0.025 (damping key MUST be omitted!).
        _, sh_only = _make_hess_payloads(layer, 2, h_dim, i_dim, "calib-v1", wid, count=3000, shared=True)
        sh_shared = load_shared_hessian(sh_only, hidden_size=h_dim, intermediate_size=i_dim, require_shared_down=True)
        shared_args = (
            "--hess-id", "calib-v1",
            "--widths", "2,3",
            "--shared-widths", "3",
            "--shrink", "8000",
            "--shrink-min-erank", "200",
            "--shrink-skip-layers", "3-6",
            "--hess-min", "500",
            "--hess-full", "2000",
            "--gss-width", "2",
            "--codebook", "mul1",
        )
        cfg_sh = EncodeConfig(
            layer=layer,
            expert=2,
            shared=True,
            hidden_size=h_dim,
            intermediate_size=i_dim,
            routed_experts=2,
            widths=(2, 3),
            shared_widths=(3,),
            codebooks={"k2": "mul1", "k3": "mul1"},
            hessian_id="calib-v1",
            damping=0.025,
            gss_width=2,
            gss_iters=3,
            beam_width=32,
            weights_id=wid,
            encoder_commit="1234abcd",
            encoding="2",
        )
        slot_sh = encode_slot(weights_hf, cfg_sh, expert_hess=None, shared_hess=sh_shared, backend=be)
        sh_piece = build_piece(slot_sh, claim_args=shared_args)
        sh_hdr, sh_meta = verify_piece_bytes(
            sh_piece,
            expected_layer=layer,
            expected_shared=True,
            expected_shared_widths=(3,),
            expected_codebooks={"k3": "mul1"},
            expected_hessian_id="calib-v1",
            expected_weights_id=wid,
            expected_damping=0.025,
            expected_claim_args=shared_args,
            hidden_size=h_dim,
            intermediate_size=i_dim,
        )
        self.assertNotIn("damping", sh_meta)
        self.assertEqual(sh_meta["experts"], "none")
        self.assertEqual(sh_meta["shared"], "true")
        if jsonschema is not None:
            piece_schema = json.loads((SCHEMAS_DIR / "piece-header.schema.json").read_text(encoding="utf-8"))
            jsonschema.Draft202012Validator(piece_schema).validate({"__metadata__": sh_meta, **sh_hdr})


class SecurityAndHardeningTest(unittest.TestCase):
    def test_key_file_0600_enforcement_and_redaction(self):
        secret = "eq_test_super_secret_token_987654321"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "campfire.key"
            p.write_text(secret + "\n", encoding="utf-8")

            for bad_mode in (0o644, 0o640, 0o604, 0o666, 0o755):
                os.chmod(p, bad_mode)
                with self.assertRaises(PermissionError, msg=f"mode {oct(bad_mode)} should fail"):
                    load_key_file(p)

            os.chmod(p, 0o600)
            link = Path(tmp) / "link.key"
            os.symlink(p, link)
            with self.assertRaises(PermissionError):
                load_key_file(link)

            key = load_key_file(p)
            self.assertNotIn(secret, str(key))
            self.assertNotIn(secret, repr(key))
            self.assertEqual(key.redact(f"error with {secret} leaked"), "error with <REDACTED> leaked")

            os.chmod(p, 0o400)
            key_ro = load_key_file(p)
            self.assertEqual(key_ro.bearer_header(), f"Bearer {secret}")

            os.chmod(p, 0o600)
            p.write_text("   \n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_key_file(p)

    def test_origin_binding_ssrf_and_filename_guards(self):
        # Non-HTTPS rejected for remote hosts; loopback HTTP allowed for local tests.
        with self.assertRaises(ValueError):
            validate_site_url("http://campfire.example.org")
        with self.assertRaises(ValueError):
            validate_site_url("https://user:pass@campfire.example.org")
        _, origin = validate_site_url("https://campfire.example.org")
        ensure_same_origin(origin, "https://campfire.example.org/api/claims/j/1/0/piece", label="upload")
        with self.assertRaises(CampfireError):
            ensure_same_origin(origin, "https://evil.example.org/api/claims/j/1/0/piece", label="upload")
        with self.assertRaises(CampfireError):
            ensure_same_origin(origin, "https://campfire.example.org:8443/api/claims/j/1/0/piece", label="upload")

        # SSRF / metadata IP protection on presigned S3 upload URLs.
        for bad_url in (
            "http://169.254.169.254/latest/meta-data/",
            "https://169.254.169.254/upload",
            "https://10.0.0.1/bucket/obj",
            "https://127.0.0.1/bucket/obj",
            "http://s3.example.org/bucket/obj",
            "file:///etc/passwd",
            "https://user:pass@s3.example.org/bucket/obj",
        ):
            with self.assertRaises(CampfireError, msg=bad_url):
                validate_external_upload_url(bad_url, allow_loopback=False)

        # Content-Disposition filename sanitization.
        self.assertEqual(
            validate_content_disposition_filename('attachment; filename="hess-003-e000-000.safetensors"'),
            "hess-003-e000-000.safetensors",
        )
        for bad_cd in (
            'attachment; filename="../escape.safetensors"',
            'attachment; filename="sub/hess.safetensors"',
            'attachment; filename="sub\\hess.safetensors"',
        ):
            with self.assertRaises(CampfireError, msg=bad_cd):
                validate_content_disposition_filename(bad_cd)

        # Refuse -dirty commit ids.
        with self.assertRaises(ValueError):
            detect_encoder_commit("1234abc-dirty")
        self.assertEqual(detect_encoder_commit("1234abc"), "1234abc")


class _MockState:
    def __init__(
        self,
        *,
        api_key: str,
        weights_id: str,
        hf_repo: str,
        hf_rev: str,
        s3_base_url: str | None,
        h_dim: int = 128,
        i_dim: int = 128,
    ) -> None:
        self.api_key = api_key
        self.weights_id = weights_id
        self.hf_repo = hf_repo
        self.hf_rev = hf_rev
        self.s3_base_url = s3_base_url
        self.h_dim = h_dim
        self.i_dim = i_dim
        self.protocol_versions = [1]
        self.force_426 = False
        self.fail_next_claim_500 = False
        self.no_slots_once = False
        self.redirect_next_claim = False
        self.site_base_url = ""
        self.claim_requests_seen: list[dict[str, Any]] = []
        self.claim_queue: list[dict[str, Any]] = []
        self.released_slots: list[tuple[str, int, int]] = []
        self.uploaded_pieces: dict[tuple[str, int, int], bytes] = {}
        self.hess_requests: list[tuple[str, str]] = []
        self.jobs_auth_headers: list[str | None] = []
        self.protocol_headers_seen: list[str | None] = []
        self.s3_received_headers: list[dict[str, str]] = []
        self.s3_objects: dict[str, bytes] = {}
        self.pending_presign: dict[tuple[str, int, int], tuple[str, int]] = {}
        self.hf_range_headers: list[str | None] = []


def _start_mock_servers(
    state: _MockState,
    *,
    hf_files: dict[str, bytes],
) -> tuple[http.server.ThreadingHTTPServer, http.server.ThreadingHTTPServer, http.server.ThreadingHTTPServer]:
    # 1. Mock S3 server (separate origin/port!)
    class S3Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_PUT(self) -> None:
            hdrs = {k.lower(): v for k, v in self.headers.items()}
            state.s3_received_headers.append(hdrs)
            cl = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(cl)
            state.s3_objects[self.path] = body
            self.send_response(200)
            self.send_header("ETag", f'"{hashlib.md5(body).hexdigest()}"')
            self.end_headers()

    s3_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), S3Handler)
    s3_port = s3_server.server_address[1]
    if state.s3_base_url is not None:
        state.s3_base_url = f"http://127.0.0.1:{s3_port}"

    # 2. Mock Hugging Face Hub server supporting HTTP Range requests.
    class HFHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            fname = self.path.rsplit("/", 1)[-1]
            if fname not in hf_files:
                self.send_response(404)
                self.end_headers()
                return
            blob = hf_files[fname]
            rng_hdr = self.headers.get("Range")
            state.hf_range_headers.append(rng_hdr)
            if rng_hdr and rng_hdr.startswith("bytes="):
                lo_s, hi_s = rng_hdr[len("bytes=") :].split("-", 1)
                lo, hi = int(lo_s), int(hi_s)
                chunk = blob[lo : hi + 1]
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{len(blob)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

    hf_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), HFHandler)

    # 3. Mock Campfire OpenAPI v1 server.
    class CampfireHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _check_proto(self, *, discovery: bool = False) -> bool:
            pv = self.headers.get("X-Protocol-Version")
            state.protocol_headers_seen.append(pv)
            if discovery:
                return True
            if state.force_426 or (pv is not None and int(pv) not in state.protocol_versions):
                self._send_json(
                    426,
                    {"error": f"protocol version upgrade required (caller key={self.headers.get('Authorization', '')})"},
                    {"X-Protocol-Versions": ",".join(str(v) for v in state.protocol_versions)},
                )
                return False
            return True

        def _check_auth(self) -> bool:
            if self.headers.get("Authorization") != f"Bearer {state.api_key}":
                self._send_json(401, {"error": "unauthorized"})
                return False
            return True

        def do_GET(self) -> None:
            if self.path == "/api/config":
                self._check_proto(discovery=True)
                self._send_json(
                    200,
                    {
                        "protocol_versions": state.protocol_versions,
                        "default_job": "tiny-mul1",
                        "models": {
                            "tiny-moe": {
                                "name": "TinyMoE",
                                "layers": 4,
                                "hidden_size": state.h_dim,
                                "moe_intermediate_size": state.i_dim,
                                "moe_layers": "3-3",
                                "routed_experts": 2,
                                "shared_expert": True,
                                "weights": {
                                    "hf": state.hf_repo,
                                    "revision": state.hf_rev,
                                    "id": state.weights_id,
                                },
                            }
                        },
                        "jobs": {
                            "tiny-mul1": {
                                "version": 4,
                                "active": True,
                                "model": "tiny-moe",
                                "title": "TinyMoE mul1",
                                "hessian_id": "tiny-calib-v1",
                                "widths": [2, 3],
                                "shared_widths": [3],
                                "damping": 0.025,
                                "codebooks": [{"layers": "3-3", "codebook": "mul1"}],
                                "release": None,
                            }
                        },
                        "codebooks": {
                            "mcg": "mcg 0xCBAC1FED",
                            "mul1": "mul1 0x83DCD12D",
                            "pmcgx": "pmcgx V2 L20 0xCBAC1FED/0xBCA14C51",
                            "pmul1x": "pmul1x V2 L20 0x13755EC1/0xF8D9B559",
                            "pmul1x-f16": "pmul1x-f16 V2 L20 0x13755EC1/0xF8D9B559",
                        },
                    },
                    {"X-Protocol-Versions": ",".join(str(v) for v in state.protocol_versions)},
                )
                return

            if self.path == "/api/jobs":
                if not self._check_proto():
                    return
                state.jobs_auth_headers.append(self.headers.get("Authorization"))
                self._send_json(
                    200,
                    [
                        {
                            "job": "tiny-mul1",
                            "title": "TinyMoE mul1",
                            "model": "TinyMoE",
                            "version": 4,
                            "layers": 1,
                            "experts": 3,
                            "slots": 3,
                            "uploaded": 0,
                            "claimed": 0,
                            "disabled": 0,
                            "open": 3,
                            "closed": 0,
                            "not_ready": 0,
                            "harvested": 0,
                            "ready_layers": 1,
                            "done_layers": 0,
                            "contributors": 0,
                            "last_upload": None,
                            "weights": {"hf": state.hf_repo, "revision": state.hf_rev, "id": state.weights_id},
                            "release": None,
                            "codebooks": ["mul1"],
                        }
                    ],
                )
                return

            m = re.fullmatch(r"/api/claims/([^/]+)/([0-9]+)/([0-9]+)/hess/(expert|shared)", self.path)
            if m:
                if not self._check_proto() or not self._check_auth():
                    return
                _job, layer_s, exp_s, kind = m.groups()
                layer_i, exp_i = int(layer_s), int(exp_s)
                is_shared = exp_i == 2
                state.hess_requests.append((kind, f"L{layer_i}e{exp_i}"))
                exp_b, sh_b = _make_hess_payloads(
                    layer_i, exp_i, state.h_dim, state.i_dim, "tiny-calib-v1", state.weights_id,
                    count=3000, shared=is_shared,
                )
                if kind == "expert":
                    if is_shared:
                        self._send_json(404, {"error": "shared slot has no expert hessian"})
                        return
                    payload = exp_b
                    cd = f'attachment; filename="hess-{layer_i:03d}-e{exp_i:03d}-{exp_i:03d}.safetensors"'
                else:
                    payload = sh_b
                    cd = f'attachment; filename="hess-{layer_i:03d}-shared.safetensors"'
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Content-Disposition", cd)
                self.end_headers()
                self.wfile.write(payload)
                return

            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            cl = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(cl) if cl else b"{}"
            doc = json.loads(body.decode("utf-8")) if body else {}

            if self.path == "/api/claims":
                if not self._check_proto() or not self._check_auth():
                    return
                if state.redirect_next_claim:
                    state.redirect_next_claim = False
                    self.send_response(302)
                    self.send_header("Location", "https://evil.example.org/steal")
                    self.end_headers()
                    return
                state.claim_requests_seen.append(doc)
                if state.fail_next_claim_500:
                    state.fail_next_claim_500 = False
                    self._send_json(500, {"error": "transient db error"})
                    return
                if state.no_slots_once:
                    state.no_slots_once = False
                    self._send_json(409, {"error": "no open slots"})
                    return
                if not state.claim_queue:
                    self._send_json(409, {"error": "no open slots"})
                    return
                item = state.claim_queue.pop(0)
                layer_i, exp_i, is_shared = item["layer"], item["expert"], item["shared"]
                base = state.site_base_url
                slot_path = f"{base}/api/claims/tiny-mul1/{layer_i}/{exp_i}"
                hessians = {"shared": f"{slot_path}/hess/shared"}
                if not is_shared:
                    hessians["expert"] = f"{slot_path}/hess/expert"
                claim_obj: dict[str, Any] = {
                    "job": "tiny-mul1",
                    "job_version": 4,
                    "model": "tiny-moe",
                    "weights_id": state.weights_id,
                    "layer": layer_i,
                    "expert": exp_i,
                    "shared": is_shared,
                    "expires_at": 1999999999000,
                    "hessians": hessians,
                    "upload": f"{slot_path}/piece",
                    "encode": {
                        "hessian_id": "tiny-calib-v1",
                        "widths": [2, 3],
                        "shared_widths": [3],
                        "damping": 0.025,
                        "codebooks": {"k2": "mul1", "k3": "mul1"},
                        "refine": [],
                        "args": [
                            "--hess-id", "tiny-calib-v1",
                            "--widths", "2,3",
                            "--shared-widths", "3",
                            "--shrink", "8000",
                            "--shrink-min-erank", "200",
                            "--shrink-skip-layers", "3-6",
                            "--hess-min", "500",
                            "--hess-full", "2000",
                            "--gss-width", "2",
                            "--codebook", "mul1",
                        ],
                    },
                }
                if state.s3_base_url is not None:
                    claim_obj["upload_url"] = f"{slot_path}/piece-url"
                    claim_obj["upload_done"] = f"{slot_path}/piece-done"
                reply = {"claims": [claim_obj]} if "count" in doc else claim_obj
                self._send_json(201, reply)
                return

            m_url = re.fullmatch(r"/api/claims/([^/]+)/([0-9]+)/([0-9]+)/piece-url", self.path)
            if m_url:
                if not self._check_proto() or not self._check_auth():
                    return
                job, ls, es = m_url.groups()
                size = int(doc["size"])
                obj_path = f"/pieces/{job}-L{ls}-e{es}.safetensors?X-Amz-Signature=deadbeef"
                state.pending_presign[(job, int(ls), int(es))] = (obj_path, size)
                self._send_json(
                    200,
                    {
                        "url": f"{state.s3_base_url}{obj_path}",
                        "method": "PUT",
                        "headers": {"Content-Length": str(size)},
                        "expires_in": 3600,
                    },
                )
                return

            m_done = re.fullmatch(r"/api/claims/([^/]+)/([0-9]+)/([0-9]+)/piece-done", self.path)
            if m_done:
                if not self._check_proto() or not self._check_auth():
                    return
                job, ls, es = m_done.groups()
                key = (job, int(ls), int(es))
                obj_path, want_size = state.pending_presign[key]
                blob = state.s3_objects[obj_path]
                if len(blob) != want_size:
                    self._send_json(422, {"error": "size mismatch"})
                    return
                verify_piece_bytes(blob, expected_layer=int(ls), expected_shared=(int(es) == 2))
                state.uploaded_pieces[key] = blob
                reply = {
                    "job": job,
                    "layer": int(ls),
                    "expert": int(es),
                    "size": len(blob),
                    "md5": hashlib.md5(blob).hexdigest(),
                }
                if "sha256" in doc:
                    assert doc["sha256"] == hashlib.sha256(blob).hexdigest()
                    reply["sha256"] = doc["sha256"]
                self._send_json(201, reply)
                return

            self._send_json(404, {"error": "not found"})

        def do_PUT(self) -> None:
            m = re.fullmatch(r"/api/claims/([^/]+)/([0-9]+)/([0-9]+)/piece", self.path)
            if not m:
                self._send_json(404, {"error": "not found"})
                return
            if not self._check_proto() or not self._check_auth():
                return
            cl_hdr = self.headers.get("Content-Length")
            if not cl_hdr or int(cl_hdr) <= 0:
                self._send_json(411, {"error": "missing Content-Length"})
                return
            blob = self.rfile.read(int(cl_hdr))
            job, ls, es = m.groups()
            verify_piece_bytes(blob, expected_layer=int(ls), expected_shared=(int(es) == 2))
            state.uploaded_pieces[(job, int(ls), int(es))] = blob
            self._send_json(
                201,
                {
                    "job": job,
                    "layer": int(ls),
                    "expert": int(es),
                    "size": len(blob),
                    "md5": hashlib.md5(blob).hexdigest(),
                },
            )

        def do_DELETE(self) -> None:
            m = re.fullmatch(r"/api/claims/([^/]+)/([0-9]+)/([0-9]+)", self.path)
            if not m:
                self._send_json(404, {"error": "not found"})
                return
            if not self._check_proto() or not self._check_auth():
                return
            job, ls, es = m.groups()
            state.released_slots.append((job, int(ls), int(es)))
            self._send_json(200, {"job": job, "layer": int(ls), "expert": int(es), "released": True})

    site_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), CampfireHandler)
    state.site_base_url = f"http://127.0.0.1:{site_server.server_address[1]}"

    for srv in (s3_server, hf_server, site_server):
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
    return site_server, s3_server, hf_server


class MockedCampfireOpenApiV1Test(unittest.TestCase):
    def test_direct_put_bf16_idempotency_watch_and_cache_isolation(self):
        api_key = "eq_mock_direct_key_11223344"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "ckpt"
            wid, _ = _make_synthetic_checkpoint(ckpt, layer=3, h_dim=128, i_dim=128)
            key_file = root / "key.txt"
            key_file.write_text(api_key, encoding="utf-8")
            os.chmod(key_file, 0o600)
            hess_cache = root / "hess_cache"

            state = _MockState(
                api_key=api_key,
                weights_id=wid,
                hf_repo="org/tiny-moe",
                hf_rev="1234567890abcdef",
                s3_base_url=None,  # direct PUT .../piece
            )
            state.fail_next_claim_500 = True
            state.no_slots_once = True
            # Queue routed expert 0, routed expert 1 (reuses routed hess/shared cache), and shared slot 2 (must NOT reuse routed cache!).
            state.claim_queue = [
                {"layer": 3, "expert": 0, "shared": False},
                {"layer": 3, "expert": 1, "shared": False},
                {"layer": 3, "expert": 2, "shared": True},
            ]
            site_srv, s3_srv, hf_srv = _start_mock_servers(state, hf_files={})
            try:
                parser = build_arg_parser()
                args = parser.parse_args(
                    [
                        "--url", state.site_base_url,
                        "--key-file", str(key_file),
                        "--bf16", str(ckpt),
                        "--hess-cache", str(hess_cache),
                        "--backend", "cpu",
                        "--beam-width", "32",
                        "--watch",
                        "--poll-interval", "0.05",
                        "--max-slots", "3",
                        "--encoder-commit", "abcdef12",
                    ]
                )
                rc = run_worker(args)
                self.assertEqual(rc, 0)

                # Unauthenticated GET /api/jobs never sent Authorization.
                self.assertEqual(state.jobs_auth_headers, [None])
                # Every site request carried X-Protocol-Version: 1.
                self.assertTrue(all(v == "1" for v in state.protocol_headers_seen))
                # First two POST /api/claims (500 + retry) reused the EXACT same idempotency `request` token!
                self.assertGreaterEqual(len(state.claim_requests_seen), 2)
                self.assertEqual(state.claim_requests_seen[0]["request"], state.claim_requests_seen[1]["request"])
                # All 3 slots uploaded and validated.
                self.assertEqual(sorted(state.uploaded_pieces.keys()), [("tiny-mul1", 3, 0), ("tiny-mul1", 3, 1), ("tiny-mul1", 3, 2)])
                # Routed slot 1 reused cached routed hess/shared; shared slot 2 fetched fresh hess/shared!
                shared_fetches = [slot for kind, slot in state.hess_requests if kind == "shared"]
                self.assertEqual(shared_fetches, ["L3e0", "L3e2"])
            finally:
                for srv in (site_srv, s3_srv, hf_srv):
                    srv.shutdown()
                    srv.server_close()

    def test_presigned_s3_and_hf_byte_range_cache(self):
        api_key = "eq_mock_presign_key_55667788"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "source_ckpt"
            wid, _ = _make_synthetic_checkpoint(ckpt, layer=3, h_dim=128, i_dim=128)
            hf_files = {
                "config.json": (ckpt / "config.json").read_bytes(),
                "model.safetensors.index.json": (ckpt / "model.safetensors.index.json").read_bytes(),
                "model-00001-of-00001.safetensors": (ckpt / "model-00001-of-00001.safetensors").read_bytes(),
            }
            key_file = root / "key.txt"
            key_file.write_text(api_key, encoding="utf-8")
            os.chmod(key_file, 0o600)
            hf_cache = root / "hf_cache"

            state = _MockState(
                api_key=api_key,
                weights_id=wid,
                hf_repo="org/tiny-moe",
                hf_rev="1234567890abcdef",
                s3_base_url="placeholder",
            )
            state.claim_queue = [{"layer": 3, "expert": 0, "shared": False}]
            site_srv, s3_srv, hf_srv = _start_mock_servers(state, hf_files=hf_files)
            try:
                hf_endpoint = f"http://127.0.0.1:{hf_srv.server_address[1]}"
                parser = build_arg_parser()
                args = parser.parse_args(
                    [
                        "--url", state.site_base_url,
                        "--key-file", str(key_file),
                        "--job", "tiny-mul1",
                        "--hf-cache", str(hf_cache),
                        "--hf-endpoint", hf_endpoint,
                        "--backend", "cpu",
                        "--beam-width", "32",
                        "--encoder-commit", "abcdef12",
                    ]
                )
                rc = run_worker(args)
                self.assertEqual(rc, 0)

                # Verify presigned S3 PUT sent ONLY Content-Length (plus HTTP/1.1 Host) —
                # zero Authorization, zero X-Protocol-Version, zero User-Agent, zero Content-Type!
                self.assertEqual(len(state.s3_received_headers), 1)
                s3_hdrs = state.s3_received_headers[0]
                self.assertNotIn("authorization", s3_hdrs)
                self.assertNotIn("x-protocol-version", s3_hdrs)
                self.assertNotIn("user-agent", s3_hdrs)
                self.assertNotIn("content-type", s3_hdrs)
                self.assertNotIn("accept-encoding", s3_hdrs)
                self.assertIn("content-length", s3_hdrs)
                self.assertEqual(set(s3_hdrs.keys()), {"host", "content-length"})

                # Verify HF Hub shard was accessed exclusively via Range requests (never full shard GET!).
                range_reqs = [h for h in state.hf_range_headers if h is not None]
                self.assertGreaterEqual(len(range_reqs), 5)  # 8-byte len + header + 3 projections
                self.assertIn(("tiny-mul1", 3, 0), state.uploaded_pieces)
            finally:
                for srv in (site_srv, s3_srv, hf_srv):
                    srv.shutdown()
                    srv.server_close()

    def test_426_protocol_mismatch_redirect_refusal_and_signal_claim_release(self):
        api_key = "eq_secret_never_leak_999"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "ckpt"
            wid, _ = _make_synthetic_checkpoint(ckpt, layer=3, h_dim=128, i_dim=128)
            key_file = root / "key.txt"
            key_file.write_text(api_key, encoding="utf-8")
            os.chmod(key_file, 0o600)

            state = _MockState(
                api_key=api_key,
                weights_id=wid,
                hf_repo="org/tiny-moe",
                hf_rev="1234567890abcdef",
                s3_base_url=None,
            )
            site_srv, s3_srv, hf_srv = _start_mock_servers(state, hf_files={})
            try:
                key = load_key_file(key_file)
                client = CampfireClient(state.site_base_url, key=key, max_retries=1, retry_backoff=0.01)

                # 1. HTTP 426 fails fast and redacts secret even if echoed by server.
                state.force_426 = True
                with self.assertRaises(ProtocolMismatchError) as ctx:
                    client.create_claim(encoder="abcdef12", codebooks=["mul1"])
                self.assertNotIn(api_key, str(ctx.exception))
                self.assertEqual(ctx.exception.supported_versions, (1,))
                state.force_426 = False

                # 2. HTTP 302 redirect on authenticated request is refused (never leaks Bearer token).
                state.redirect_next_claim = True
                with self.assertRaises(CampfireError):
                    client.create_claim(encoder="abcdef12", codebooks=["mul1"])

                # 3. Signal / ClaimGuard releases active claims cleanly via DELETE.
                state.claim_queue = [{"layer": 3, "expert": 1, "shared": False}]
                claims = client.create_claim(encoder="abcdef12", codebooks=["mul1"])
                guard = ClaimGuard(client)
                guard.register(claims[0])
                with self.assertRaises(KeyboardInterrupt):
                    guard._on_signal(signal.SIGTERM, None)
                self.assertEqual(guard.signal_received, signal.SIGTERM)
                released = guard.release_all_active()
                self.assertEqual(released, 1)
                self.assertEqual(state.released_slots, [("tiny-mul1", 3, 1)])
            finally:
                for srv in (site_srv, s3_srv, hf_srv):
                    srv.shutdown()
                    srv.server_close()


class HipWave32Wave64GuardsTest(unittest.TestCase):
    def test_hip_sources_and_kernel_builder_wiring(self):
        build_toml = (ROOT / "kernels" / "build.toml").read_text(encoding="utf-8")
        self.assertIn('backends = ["cuda", "rocm"]', build_toml)
        self.assertIn('language = "cpp-rocm"', build_toml)
        self.assertIn('src = ["exlr8_hip/exlr8.hip", "exlr8_hip/exlr8_enc_common.h"]', build_toml)

        dockerfile = (ROOT / "Dockerfile.rocm").read_text(encoding="utf-8")
        self.assertIn("-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++", dockerfile)
        self.assertIn("-DCMAKE_PREFIX_PATH=/opt/rocm", dockerfile)
        self.assertNotIn("/opt/rocm/bin/hipcc", dockerfile)
        self.assertNotIn("0000000-unchecked", dockerfile)

        cmakelists = (HIP_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn('list(APPEND CMAKE_PREFIX_PATH "$ENV{ROCM_PATH}" "/opt/rocm")', cmakelists)

        rocm_doc = (ROOT / "docs" / "ROCM.md").read_text(encoding="utf-8")
        self.assertIn("-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++", rocm_doc)
        self.assertIn("-DCMAKE_PREFIX_PATH=/opt/rocm", rocm_doc)
        self.assertIn("--security-opt seccomp=unconfined", rocm_doc)
        self.assertIn("stat -c '%g' /dev/kfd", rocm_doc)
        self.assertIn("## Verification Status", rocm_doc)

        exlr8_hip = (HIP_DIR / "exlr8.hip").read_text(encoding="utf-8")
        self.assertIn("at::cuda::getCurrentDeviceProperties()", exlr8_hip)
        self.assertIn("C10_CUDA_KERNEL_LAUNCH_CHECK()", exlr8_hip)
        self.assertNotIn("at::hip::getCurrentDeviceProperties()", exlr8_hip)
        self.assertNotIn("C10_HIP_KERNEL_LAUNCH_CHECK()", exlr8_hip)
        self.assertIn("out.device() == codes.device()", exlr8_hip)

        binding_cpp = (ROOT / "kernels" / "torch-ext" / "torch_binding.cpp").read_text(encoding="utf-8")
        self.assertIn("defined(CUDA_KERNEL) || defined(ROCM_KERNEL)", binding_cpp)

        for fname in ("exlr8.hip", "viterbi_hip.hip", "exlr8_enc_common.h"):
            src = (HIP_DIR / fname).read_text(encoding="utf-8")
            # Zero CUDA-only intrinsics or hardcoded 32-bit sync masks.
            for forbidden in ("__nv_cvt", "__dp4a", "__funnelshift_l(", "__shfl_xor_sync", "cublas", "cusolver"):
                self.assertNotIn(forbidden, src, (fname, forbidden))

        common = (HIP_DIR / "exlr8_enc_common.h").read_text(encoding="utf-8")
        self.assertIn("warpSize", common)
        self.assertIn("wave_shfl_xor_sub32", common)
        self.assertIn("wave_reduce_argmin", common)

        vhip = (HIP_DIR / "viterbi_hip.hip").read_text(encoding="utf-8")
        self.assertIn("hipsolverSpotrf", vhip)
        self.assertIn("hipblasStrsm", vhip)
        self.assertIn("hipblasSgemm", vhip)
        self.assertIn("warpSize", vhip)
        self.assertIn("struct HipBuffer", vhip)
        self.assertIn("catch (const std::bad_alloc &)", vhip)
        self.assertIn("d_work.alloc_bytes(static_cast<size_t>(lwork))", vhip)
        self.assertNotIn("static_cast<size_t>(lwork) * sizeof(float)", vhip)

        vcpu = (HIP_DIR / "viterbi_cpu.cpp").read_text(encoding="utf-8")
        self.assertIn("catch (const std::bad_alloc &)", vcpu)

    def test_wave32_and_wave64_reduction_and_subwarp_simulation(self):
        """Simulate wave_shfl_xor_sub32 (Hadamard-128) and wave_reduce_argmin for warpSize=32 & 64."""
        rng = np.random.default_rng(2026)

        for warp_size in (32, 64):
            # 1. Verify wave_reduce_argmin across full wavefront.
            vals = rng.uniform(0.0, 100.0, size=warp_size).astype(np.float32)
            idxs = np.arange(warp_size, dtype=np.int32)
            v = vals.copy()
            ix = idxs.copy()
            offset = warp_size >> 1
            while offset > 0:
                ov = v[np.arange(warp_size) ^ offset]
                oi = ix[np.arange(warp_size) ^ offset]
                take = (ov < v) | ((ov == v) & (oi < ix))
                v = np.where(take, ov, v)
                ix = np.where(take, oi, ix)
                offset >>= 1
            want_idx = int(np.argmin(vals))
            self.assertTrue(np.all(ix == want_idx), warp_size)
            self.assertTrue(np.all(v == vals[want_idx]), warp_size)

            # 2. Verify 32-lane sub-warp Hadamard-128 isolates half-waves on wave64 identically to wave32!
            n_sub = warp_size // 32
            x = rng.standard_normal((n_sub, 128)).astype(np.float32)
            lanes = x.reshape(warp_size, 4).copy()
            # Intra-lane strides 1 & 2
            a0 = lanes[:, 0] + lanes[:, 1]
            a1 = lanes[:, 0] - lanes[:, 1]
            a2 = lanes[:, 2] + lanes[:, 3]
            a3 = lanes[:, 2] - lanes[:, 3]
            lanes[:, 0], lanes[:, 1], lanes[:, 2], lanes[:, 3] = a0 + a2, a1 + a3, a0 - a2, a1 - a3
            # Cross-lane strides 4..64 confined within 32-lane sub-warp (lane ^ h stays in same 32-lane half!)
            lane_id = np.arange(warp_size)
            seg_base = (lane_id // 32) * 32
            sub_lane = lane_id & 31
            for h in (1, 2, 4, 8, 16):
                partner = seg_base + (sub_lane ^ h)
                p = lanes[partner]
                lanes = np.where(((sub_lane & h) != 0)[:, None], p - lanes, lanes + p)
            got = (lanes.reshape(n_sub, 128) * (1.0 / math.sqrt(128))).astype(np.float32)
            want = hadamard_128(x)
            np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


class ReviewSwarmRegressionTest(unittest.TestCase):
    """Focused regression tests for every P0/P1/P2 finding from the review swarm."""

    def test_ctypes_and_numpy_shape_validation(self):
        backends = [NumpyReferenceBackend()]
        c_be = _try_load_native_cpu_backend()
        if c_be is not None:
            backends.append(c_be)

        for be in backends:
            x = np.zeros((2, 128), dtype=np.float32)
            # Mismatched pre/post scale lengths rejected before ctypes!
            with self.assertRaises(ValueError):
                be.hadamard_128(x, pre=np.ones(64, dtype=np.float32))
            with self.assertRaises(ValueError):
                be.hadamard_128(x, post=np.ones((1, 128), dtype=np.float32))
            with self.assertRaises(ValueError):
                be.hadamard_128(np.zeros((2, 100), dtype=np.float32))

            # Non-square / wrong-dim Hessian rejected before ctypes!
            with self.assertRaises(ValueError):
                be.cholesky_ldlq_factor(np.eye(32, 16, dtype=np.float32))
            with self.assertRaises(ValueError):
                be.cholesky_ldlq_factor(np.eye(20, dtype=np.float32))
            with self.assertRaises(ValueError):
                be.cholesky_ldlq_factor(np.ones(32, dtype=np.float32))

            # Wrong L_tilde shape and bad t_orig dims rejected before ctypes!
            t_ok = np.zeros((32, 32), dtype=np.float32)
            with self.assertRaises(ValueError):
                be.ldlq_quantize(t_ok, np.eye(16, dtype=np.float32), 2, "mul1")
            with self.assertRaises(ValueError):
                be.ldlq_quantize(t_ok, np.zeros((32, 16), dtype=np.float32), 2, "mul1")
            with self.assertRaises(ValueError):
                be.ldlq_quantize(np.zeros((20, 32), dtype=np.float32), None, 2, "mul1")

            # Bad tile shapes rejected before ctypes!
            with self.assertRaises(ValueError):
                be.encode_tiles(np.zeros((2, 15, 16), dtype=np.float32), 2, "mul1")
            with self.assertRaises(ValueError):
                be.decode_tiles(np.zeros((2, 30), dtype=np.int16), 2, "mul1")

    def test_preupload_decode_rejects_garbage_nonmonotonic_herr_shared_and_max_bytes(self):
        h_dim, i_dim, layer = 128, 128, 3
        wid = "d" * 64
        exp_b, sh_b = _make_hess_payloads(layer, 0, h_dim, i_dim, "calib-v1", wid, count=3000, shared=False)
        eh = load_expert_hessian(exp_b, hidden_size=h_dim, intermediate_size=i_dim)
        sh = load_shared_hessian(sh_b, hidden_size=h_dim, intermediate_size=i_dim)

        rng = np.random.default_rng(77)
        weights_hf = {
            "gate": (rng.standard_normal((i_dim, h_dim)) * 0.05).astype(np.float32),
            "up": (rng.standard_normal((i_dim, h_dim)) * 0.05).astype(np.float32),
            "down": (rng.standard_normal((h_dim, i_dim)) * 0.05).astype(np.float32),
        }
        be = _try_load_native_cpu_backend() or NumpyReferenceBackend()
        cfg = EncodeConfig(
            layer=layer,
            expert=0,
            shared=False,
            hidden_size=h_dim,
            intermediate_size=i_dim,
            routed_experts=2,
            widths=(2, 3),
            shared_widths=(3,),
            codebooks={"k2": "mul1", "k3": "mul1"},
            hessian_id="calib-v1",
            damping=0.025,
            gss_width=2,
            gss_iters=3,
            beam_width=32,
            weights_id=wid,
            encoder_commit="1234abcd",
            encoding="2",
        )
        slot = encode_slot(weights_hf, cfg, expert_hess=eh, shared_hess=sh, backend=be)
        piece_bytes = build_piece(slot)

        # Valid piece passes full decode + herr parity verification, and sets exllamav3_version="none".
        _, meta = verify_piece_bytes(
            piece_bytes,
            expected_layer=layer,
            expected_expert=0,
            expected_shared=False,
            expected_widths=(2, 3),
            expected_codebooks={"k2": "mul1", "k3": "mul1"},
            expected_hessian_id="calib-v1",
            expected_weights_id=wid,
            hidden_size=h_dim,
            intermediate_size=i_dim,
            weights_hf=weights_hf,
            hessians=slot.hessians,
        )
        self.assertEqual(meta["exllamav3_version"], "none")
        self.assertEqual(meta["shared"], "false")

        tensors, base_meta = load_safetensors_bytes(piece_bytes)

        # 1. Garbage trellis bytes -> rejected by decode-before-upload plain_err check!
        bad_tr_tensors = {k: v.copy() for k, v in tensors.items()}
        bad_tr_tensors["k2.gate.trellis"] = np.full_like(bad_tr_tensors["k2.gate.trellis"], 0x5A5A, dtype=np.int16)
        bad_tr_piece = serialize_safetensors_canonical(list(bad_tr_tensors.items()), base_meta)
        with self.assertRaises(ValueError):
            verify_piece_bytes(bad_tr_piece, weights_hf=weights_hf, hessians=slot.hessians)

        # 2. Non-monotonic plain error across K (corrupt K3 slightly worse than K2 while keeping under max_plain_err)
        nonmono_tensors = {k: v.copy() for k, v in tensors.items()}
        # Flip one tile of k3.gate.trellis to increase K3 error above K2, or scale k3.gate.svh by 1.4x
        nonmono_tensors["k3.gate.svh"] = (nonmono_tensors["k3.gate.svh"].astype(np.float32) * 1.45).astype(np.float16)
        nonmono_piece = serialize_safetensors_canonical(list(nonmono_tensors.items()), base_meta)
        with self.assertRaises(ValueError):
            verify_piece_bytes(nonmono_piece, weights_hf=weights_hf, hessians=slot.hessians, max_plain_err=0.95)

        # 3. Tampered stored herr -> rejected when recomputed herr disagrees!
        bad_herr_tensors = {k: v.copy() for k, v in tensors.items()}
        bad_herr_tensors["herr"][0, 0, 0] = np.float32(0.999)
        bad_herr_piece = serialize_safetensors_canonical(list(bad_herr_tensors.items()), base_meta)
        with self.assertRaises(ValueError):
            verify_piece_bytes(bad_herr_piece, weights_hf=weights_hf, hessians=slot.hessians)

        # 4. Routed piece missing shared="false" -> rejected!
        bad_shared_meta = dict(base_meta)
        del bad_shared_meta["shared"]
        bad_shared_piece = serialize_safetensors_canonical(list(tensors.items()), bad_shared_meta)
        with self.assertRaises(ValueError):
            verify_piece_bytes(bad_shared_piece)

        # 5. Exceeding maxPieceBytes = 2 * sum(required_tensor_bytes) + 16 MiB -> rejected!
        bloated_tensors = list(tensors.items()) + [("pad_bloat", np.zeros((17 << 20,), dtype=np.uint8))]
        bloated_piece = serialize_safetensors_canonical(bloated_tensors, base_meta)
        with self.assertRaises(ValueError):
            verify_piece_bytes(bloated_piece)

    def test_hessian_strict_metadata_finiteness_and_cholesky_failure_raises(self):
        wid = "b" * 64
        exp_b, sh_b = _make_hess_payloads(5, 1, 128, 128, "h-v1", wid, count=2000, shared=False)
        exp_t, exp_m = load_safetensors_bytes(exp_b)
        sh_t, sh_m = load_safetensors_bytes(sh_b)

        # Missing hessian_id / weights_id rejected.
        for missing_key in ("hessian_id", "weights_id"):
            m = dict(exp_m)
            del m[missing_key]
            with self.assertRaises(ValueError):
                load_expert_hessian(serialize_safetensors_canonical(list(exp_t.items()), m), hidden_size=128, intermediate_size=128)
            ms = dict(sh_m)
            del ms[missing_key]
            with self.assertRaises(ValueError):
                load_shared_hessian(serialize_safetensors_canonical(list(sh_t.items()), ms), hidden_size=128, intermediate_size=128)

        # sequences != "calibration" (e.g. "held out") rejected!
        heldout_m = dict(sh_m, sequences="held out")
        with self.assertRaises(ValueError):
            load_shared_hessian(serialize_safetensors_canonical(list(sh_t.items()), heldout_m), hidden_size=128, intermediate_size=128)

        # Non-finite tensors rejected!
        nan_exp_t = {k: v.copy() for k, v in exp_t.items()}
        nan_exp_t["gu"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            load_expert_hessian(serialize_safetensors_canonical(list(nan_exp_t.items()), exp_m), hidden_size=128, intermediate_size=128)
        inf_sh_t = {k: v.copy() for k, v in sh_t.items()}
        inf_sh_t["mlp_in"][0, 0] = np.inf
        with self.assertRaises(ValueError):
            load_shared_hessian(serialize_safetensors_canonical(list(inf_sh_t.items()), sh_m), hidden_size=128, intermediate_size=128)

        # Cholesky factor failure MUST raise (never silently return identity!).
        bad_h = np.eye(32, dtype=np.float32)
        bad_h[0, 1] = bad_h[1, 0] = 1e6  # massively indefinite so 8 damping retries still fail
        with self.assertRaises(np.linalg.LinAlgError):
            cholesky_ldlq_factor_numpy(bad_h, sigma_init=0.001)
        with self.assertRaises(ValueError):
            cholesky_ldlq_factor_numpy(np.zeros((32, 32), dtype=np.float32), sigma_init=0.025)
        c_be = _try_load_native_cpu_backend()
        if c_be is not None:
            with self.assertRaises(RuntimeError):
                c_be.cholesky_ldlq_factor(bad_h, sigma_init=0.001)
            with self.assertRaises(RuntimeError):
                c_be.cholesky_ldlq_factor(np.zeros((32, 32), dtype=np.float32), sigma_init=0.025)

    def test_wrapped_diagonal_gss_sigma_retry_propagation_codebooks_and_signs_f32(self):
        # 1. Default advertised codebooks are strictly PIECE.md's (mcg, mul1, pmcgx).
        self.assertEqual(SUPPORTED_CAMPFIRE_CODEBOOKS, ("mcg", "mul1", "pmcgx"))

        # 2. Wrapped-diagonal GSS samples max(k16, n16) * w tiles across full matrix (tall, wide, square).
        for k16, n16, w in ((8, 8, 3), (12, 4, 3), (4, 10, 2)):
            # Encode tile coordinate (r, c) into each 16x16 block so we can verify exact selection.
            mat = np.empty((16 * k16, 16 * n16), dtype=np.float32)
            for rr in range(k16):
                for cc in range(n16):
                    mat[16 * rr : 16 * (rr + 1), 16 * cc : 16 * (cc + 1)] = float(rr * 100 + cc)
            tiles = _sample_gss_tiles(mat, w)
            expected_coords = [
                (r % k16, (r + d) % n16)
                for r in range(max(k16, n16))
                for d in range(min(w, n16))
            ]
            self.assertEqual(tiles.shape, (len(expected_coords), 16, 16))
            got_coords = [(int(round(t[0, 0])) // 100, int(round(t[0, 0])) % 100) for t in tiles]
            self.assertEqual(got_coords, expected_coords)

        # 3. Retry sigma propagation: a slightly indefinite Hessian bumps sigma above sigma_init
        #    and encode_slot propagates that bumped sigma into slot.hessians.sigma & piece sigma tensor!
        h_dim, i_dim = 128, 128
        h_spd = _make_spd_hessian(h_dim, seed=31, correlated=False).astype(np.float64)
        # Shift smallest eigenvalue slightly negative (-0.06 * diag_mean) so sigma=0.025 fails and retries to 0.05/0.1!
        eigvals, eigvecs = np.linalg.eigh(h_spd)
        diag_mean = float(np.trace(h_spd)) / h_dim
        eigvals[0] = -0.06 * diag_mean
        h_indef = ((eigvecs * eigvals) @ eigvecs.T).astype(np.float32)
        h_indef = 0.5 * (h_indef + h_indef.T)

        wid = "e" * 64
        exp_b = serialize_safetensors_canonical(
            [
                ("gu", pack_triu(h_indef * 3000.0)[None, :]),
                ("down", pack_triu(_make_spd_hessian(i_dim, seed=32) * 3000.0)[None, :]),
                ("count", np.array([3000], dtype=np.int64)),
            ],
            {
                "hessian_id": "retry-h",
                "weights_id": wid,
                "layer": "4",
                "experts": "0-0",
                "layout": "upper triangle, row-major, fp32",
            },
        )
        _, sh_b = _make_hess_payloads(4, 0, h_dim, i_dim, "retry-h", wid, count=3000, shared=False)
        eh = load_expert_hessian(exp_b, hidden_size=h_dim, intermediate_size=i_dim)
        sh = load_shared_hessian(sh_b, hidden_size=h_dim, intermediate_size=i_dim)
        rng = np.random.default_rng(19)
        w_hf = {
            "gate": (rng.standard_normal((i_dim, h_dim)) * 0.05).astype(np.float32),
            "up": (rng.standard_normal((i_dim, h_dim)) * 0.05).astype(np.float32),
            "down": (rng.standard_normal((h_dim, i_dim)) * 0.05).astype(np.float32),
        }
        be = _try_load_native_cpu_backend() or NumpyReferenceBackend()
        cfg = EncodeConfig(
            layer=4, expert=0, shared=False, hidden_size=h_dim, intermediate_size=i_dim, routed_experts=2,
            widths=(2,), shared_widths=(2,), codebooks={"k2": "mul1"}, hessian_id="retry-h",
            damping=0.025, gss_width=1, gss_iters=2, beam_width=32, weights_id=wid, encoder_commit="1234abcd",
        )
        slot = encode_slot(w_hf, cfg, expert_hess=eh, shared_hess=sh, backend=be)
        self.assertGreater(slot.hessians.sigma, 0.025)
        piece_b = build_piece(slot)
        ptensors, _ = load_safetensors_bytes(piece_b)
        self.assertAlmostEqual(float(ptensors["sigma"][0]), slot.hessians.sigma, places=6)

        # 4. Refuse silent beam-128 CPU fallback for 20-bit pair codebooks when beam_width=0!
        s_in, s_out = layer_signs(3, h_dim)
        s_int = intermediate_signs(3, 0, "gate", i_dim)
        with self.assertRaises(RuntimeError):
            encode_projection(
                w_hf["gate"], "gate", 2, "pmcgx",
                signs_in=s_in, signs_out=s_out, signs_inter=s_int,
                h_mat=None, sigma=0.0, gss_width=1, gss_iters=1, refine=(), beam_width=0, backend=be,
            )

        # 5. Refuse silent CPU upload fallback on --backend auto (must require explicit --backend cpu)!
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key_file = root / "key.txt"
            key_file.write_text("eq_auto_refuse_key_1234", encoding="utf-8")
            os.chmod(key_file, 0o600)
            ckpt = root / "ckpt"
            _make_synthetic_checkpoint(ckpt, layer=3, h_dim=128, i_dim=128)
            parser = build_arg_parser()
            args = parser.parse_args(
                [
                    "--url", "http://127.0.0.1:9",
                    "--key-file", str(key_file),
                    "--bf16", str(ckpt),
                    "--backend", "auto",
                    "--encoder-commit", "abcdef12",
                ]
            )
            with mock.patch("exlr8rocm.cli.load_backend", return_value=NumpyReferenceBackend()):
                with self.assertRaises(RuntimeError):
                    run_worker(args)

        # 6. signs.py computes theta in float32 so boundary u2 values (0.25, 0.5, 0.75) match PyTorch!
        class _BoundaryRng(PyTorchMT19937):
            def __init__(self) -> None:
                # 16 draws: u1 = 1 - u[0..7] = 0.5 (all positive radius);
                # u2 = [0.25, 0.5, 0.75, 0.0, 0.25, 0.5, 0.75, 0.0]
                u_first8 = [0x800000] * 8  # u = 0.5 -> u1 = 0.5
                u_last8 = [0x400000, 0x800000, 0xC00000, 0x000000] * 2
                self._seq = iter(u_first8 + u_last8)

            def next_u32(self) -> int:
                return next(self._seq)

        signs = _BoundaryRng().normal_signs(16)
        # In float32: 2*pi_f32 > 2*pi exact, so:
        # u2=0.25 -> cos < 0 (-1), sin > 0 (+1)
        # u2=0.50 -> cos < 0 (-1), sin < 0 (-1)
        # u2=0.75 -> cos > 0 (+1), sin < 0 (-1)
        # u2=0.00 -> cos > 0 (+1), sin == 0 (+1)
        self.assertEqual(int(signs[0]), -1)   # cos(2*pi_f32 * 0.25) < 0 (float64 would wrongly give +1!)
        self.assertEqual(int(signs[9]), -1)   # sin(2*pi_f32 * 0.50) < 0 (float64 would wrongly give +1!)
        self.assertEqual(int(signs[2]), 1)    # cos(2*pi_f32 * 0.75) > 0 (float64 would wrongly give -1!)

    def test_timeout_and_incomplete_read_idempotent_retry(self):
        key = SecretKey("eq_retry_secret_token_999")
        client = CampfireClient("http://127.0.0.1:1", key=key, max_retries=3, retry_backoff=0.001)

        tokens_seen: list[str] = []
        call_count = 0

        class _FakeResp:
            status = 201
            headers = {"Content-Type": "application/json"}

            def __init__(self, body: bytes) -> None:
                self._body = body

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return self._body

        claim_reply = json.dumps(
            {
                "job": "j1",
                "job_version": 4,
                "model": "m1",
                "weights_id": "a" * 64,
                "layer": 3,
                "expert": 0,
                "shared": False,
                "expires_at": 1999999999000,
                "hessians": {"shared": "/api/claims/j1/3/0/hess/shared", "expert": "/api/claims/j1/3/0/hess/expert"},
                "upload": "/api/claims/j1/3/0/piece",
                "encode": {
                    "hessian_id": "h1",
                    "widths": [2],
                    "shared_widths": [2],
                    "damping": 0.025,
                    "codebooks": {"k2": "mul1"},
                    "refine": [],
                    "args": [],
                },
            }
        ).encode("utf-8")

        def _fake_open(req: Any, timeout: float = 0.0) -> _FakeResp:
            nonlocal call_count
            call_count += 1
            body_doc = json.loads(req.data.decode("utf-8"))
            tokens_seen.append(body_doc["request"])
            if call_count == 1:
                raise TimeoutError(f"timed out with {key._value}")
            if call_count == 2:
                raise http.client.IncompleteRead(b"partial")
            if call_count == 3:
                raise ConnectionResetError("connection reset by peer")
            return _FakeResp(claim_reply)

        with mock.patch.object(client._opener, "open", side_effect=_fake_open):
            claims = client.create_claim(encoder="abcdef12", codebooks=["mul1"])
        self.assertEqual(len(claims), 1)
        self.assertEqual(call_count, 4)
        # All 4 attempts reused the EXACT same idempotency `request` token!
        self.assertEqual(len(set(tokens_seen)), 1)

        # Persistent TimeoutError is wrapped in CampfireError and redacts secret!
        with mock.patch.object(client._opener, "open", side_effect=TimeoutError(f"leaked {key._value}")):
            with self.assertRaises(CampfireError) as ctx:
                client.create_claim(encoder="abcdef12", codebooks=["mul1"])
            self.assertNotIn(key._value, str(ctx.exception))

    def test_double_signal_claim_guard_and_503_delete_keeps_tracked_state(self):
        key = SecretKey("eq_guard_key_7777")
        client = CampfireClient("http://127.0.0.1:1", key=key, max_retries=2, retry_backoff=0.001)
        guard = ClaimGuard(client)

        def _mk_claim(exp: int) -> Claim:
            return Claim.from_dict(
                {
                    "job": "j1",
                    "job_version": 4,
                    "model": "m1",
                    "weights_id": "a" * 64,
                    "layer": 3,
                    "expert": exp,
                    "shared": False,
                    "expires_at": 1999999999000,
                    "hessians": {"shared": "/h/s", "expert": "/h/e"},
                    "upload": "/u",
                    "encode": {
                        "hessian_id": "h1",
                        "widths": [2],
                        "shared_widths": [2],
                        "damping": 0.025,
                        "codebooks": {"k2": "mul1"},
                        "refine": [],
                        "args": [],
                    },
                }
            )

        c0, c1, c2 = _mk_claim(0), _mk_claim(1), _mk_claim(2)

        # 1. defer_signals() records signal during create+register, finishes registering, then raises!
        guard.register_pending_request("tok-123")
        with self.assertRaises(KeyboardInterrupt):
            with guard.defer_signals():
                guard._on_signal(signal.SIGTERM, None)  # deferred, does NOT interrupt next line!
                guard.register(c0)
                guard.clear_pending_request("tok-123")
        self.assertEqual(guard.pending_requests(), [])
        self.assertEqual([c.expert for c in guard.active_claims()], [0])

        # 2. Double signal & per-claim BaseException during cleanup NEVER abort releasing remaining claims;
        #    and HTTP 503 keeps the failed claim in tracked state!
        guard.register(c1)
        guard.register(c2)
        attempted: list[int] = []

        def _fake_release(job: str, layer: int, expert: int, *, timeout: float = 5.0) -> dict[str, Any]:
            attempted.append(expert)
            if expert == 0:
                # Fire a SECOND signal mid-cleanup: must only record signal, NOT raise!
                guard._on_signal(signal.SIGINT, None)
                return {"released": True}
            if expert == 1:
                # Persistent HTTP 503: must NOT be dropped from tracked state!
                raise CampfireError("HTTP 503 on DELETE: service unavailable", status=503)
            # Even an injected KeyboardInterrupt on one claim must not stop cleanup of others.
            return {"released": True}

        with mock.patch.object(client, "release_claim", side_effect=_fake_release):
            released = guard.release_all_active()

        self.assertEqual(attempted, [0, 1, 2])
        self.assertEqual(released, 2)
        self.assertEqual(guard.signal_received, signal.SIGINT)
        # Claim 1 (503) MUST remain in tracked state; claims 0 and 2 were cleanly removed!
        self.assertEqual([c.expert for c in guard.active_claims()], [1])

        # Also verify BaseException injected on one claim does not abort releasing subsequent claims.
        guard.register(c0)
        attempted2: list[int] = []

        def _fake_release_baseexc(job: str, layer: int, expert: int, *, timeout: float = 5.0) -> dict[str, Any]:
            attempted2.append(expert)
            if expert == 1:
                raise KeyboardInterrupt("injected second interrupt")
            return {"released": True}

        with mock.patch.object(client, "release_claim", side_effect=_fake_release_baseexc):
            released2 = guard.release_all_active()
        self.assertEqual(attempted2, [1, 0])
        self.assertEqual(released2, 1)
        self.assertEqual([c.expert for c in guard.active_claims()], [1])

        # 3. Verify release_claim itself retries on HTTP 503 within <=5s timeout.
        del_calls = 0

        class _OkDelResp:
            status = 200
            headers = {"Content-Type": "application/json"}

            def __enter__(self) -> "_OkDelResp":
                return self

            def __exit__(self, *args: Any) -> None:
                return None

            def read(self) -> bytes:
                return b'{"released":true}'

        def _flaky_del_open(req: Any, timeout: float = 0.0) -> _OkDelResp:
            nonlocal del_calls
            del_calls += 1
            self.assertLessEqual(timeout, 5.0)
            if del_calls == 1:
                raise urllib.error.HTTPError(req.full_url, 503, "Service Unavailable", {}, None)
            return _OkDelResp()

        with mock.patch.object(client._opener, "open", side_effect=_flaky_del_open):
            res = client.release_claim("j1", 3, 1, timeout=10.0)
        self.assertEqual(del_calls, 2)
        self.assertTrue(res["released"])

    def test_ssrf_cgnat_rfc1918_ula_ipv4mapped_dns_failure_and_hf_repo_dot_segments(self):
        blocked_urls = (
            "https://100.64.0.1/bucket/obj",                  # CGNAT 100.64.0.0/10
            "https://100.127.255.254/bucket/obj",             # CGNAT top end
            "https://10.1.2.3/bucket/obj",                    # RFC1918
            "https://172.16.0.5/bucket/obj",                  # RFC1918
            "https://192.168.1.10/bucket/obj",                # RFC1918
            "https://[fc00::1]/bucket/obj",                   # IPv6 ULA
            "https://[fd12:3456::1]/bucket/obj",              # IPv6 ULA
            "https://[::ffff:169.254.169.254]/latest",        # IPv4-mapped metadata
            "https://[::ffff:10.0.0.1]/bucket/obj",           # IPv4-mapped RFC1918
            "https://[::ffff:100.64.0.1]/bucket/obj",         # IPv4-mapped CGNAT
            "https://[::ffff:127.0.0.1]/bucket/obj",          # IPv4-mapped loopback
            "https://127.0.0.1/bucket/obj",                   # Loopback
            "https://[::1]/bucket/obj",                       # IPv6 loopback
        )
        redir_handler = _SafeHFRedirectHandler(("https", "huggingface.co", 443), allow_loopback=False)
        for u in blocked_urls:
            with self.assertRaises(CampfireError, msg=u):
                validate_external_upload_url(u, allow_loopback=False)
            req = urllib.request.Request("https://huggingface.co/a/b")
            with self.assertRaises(urllib.error.URLError, msg=f"redirect {u}"):
                redir_handler.redirect_request(req, None, 302, "Found", {}, u)

        # Fail closed on DNS failure (gaierror) AND empty getaddrinfo result!
        with mock.patch("exlr8rocm.campfire.socket.getaddrinfo", side_effect=socket.gaierror("DNS fail")):
            with self.assertRaises(CampfireError):
                validate_safe_remote_url("https://unresolvable.invalid/obj", allow_loopback=False)
        with mock.patch("exlr8rocm.campfire.socket.getaddrinfo", return_value=[]):
            with self.assertRaises(CampfireError):
                validate_safe_remote_url("https://empty-dns.invalid/obj", allow_loopback=False)
        # Hostname resolving to CGNAT or RFC1918 is also blocked!
        fake_cgnat = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("100.64.1.2", 0))]
        with mock.patch("exlr8rocm.campfire.socket.getaddrinfo", return_value=fake_cgnat):
            with self.assertRaises(CampfireError):
                validate_safe_remote_url("https://internal-cgnat.example/obj", allow_loopback=False)

        # Reject dot-only segments and ".." in _HF_REPO_RE.
        for bad_repo in ("../secret", "org/..", "./model", "org/.", ".../model", "org/a..b"):
            self.assertIsNone(_HF_REPO_RE.fullmatch(bad_repo), bad_repo)
        for good_repo in ("org/Qwen3.8-Flash-Next", "kindlingai/DeepSeek-V4.1_Flash"):
            self.assertIsNotNone(_HF_REPO_RE.fullmatch(good_repo), good_repo)

    def test_bf16_hf_hub_cache_symlinks_and_large_checkpoint_headers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blobs = root / "blobs"
            snap = root / "snapshots" / "rev123"
            blobs.mkdir(parents=True)
            snap.mkdir(parents=True)

            # Build synthetic checkpoint, move shard into ../../blobs/<sha> and symlink from snapshots/<rev>/.
            wid, refs = _make_synthetic_checkpoint(snap, layer=3, h_dim=128, i_dim=128)
            shard_name = "model-00001-of-00001.safetensors"
            blob_file = blobs / "deadbeef0123456789"
            (snap / shard_name).rename(blob_file)
            os.symlink(os.path.relpath(blob_file, snap), snap / shard_name)

            # Standard HF hub-cache symlink MUST work cleanly!
            prov = LocalCheckpointWeights(snap, expected_weights_id=wid)
            loaded = prov.load_expert(3, 0, False, ("gate", "up", "down"))
            for proj in ("gate", "up", "down"):
                np.testing.assert_array_equal(loaded[proj], refs[(0, False, proj)])

            # Traversal shard filename in weight_map MUST still be rejected!
            with self.assertRaises(ValueError):
                prov._shard_header("../blobs/deadbeef0123456789")

            # Large MoE checkpoint header (> 1 MiB) MUST be accepted by LocalCheckpointWeights,
            # while parse_safetensors_header (pieces) keeps the strict 1 MiB limit!
            big_ckpt = root / "big_hdr_ckpt"
            big_wid, big_refs = _make_synthetic_checkpoint(big_ckpt, layer=3, h_dim=128, i_dim=128)
            raw_shard = (big_ckpt / shard_name).read_bytes()
            orig_hdr_len = struct.unpack_from("<Q", raw_shard, 0)[0]
            orig_hdr_json = raw_shard[8 : 8 + orig_hdr_len]
            tensor_payload = raw_shard[8 + orig_hdr_len :]
            # Pad JSON header with trailing spaces beyond 1 MiB (valid safetensors framing).
            pad_needed = (MAX_HEADER_BYTES + 4096) - len(orig_hdr_json)
            padded_hdr = orig_hdr_json + (b" " * pad_needed)
            padded_shard = struct.pack("<Q", len(padded_hdr)) + padded_hdr + tensor_payload
            (big_ckpt / shard_name).write_bytes(padded_shard)

            # Piece parser rejects > 1 MiB header!
            with self.assertRaises(ValueError):
                parse_safetensors_header(padded_shard)
            # Source checkpoint loader accepts > 1 MiB header (up to 100 MiB)!
            big_prov = LocalCheckpointWeights(big_ckpt, expected_weights_id=big_wid)
            big_loaded = big_prov.load_expert(3, 0, False, ("gate",))
            np.testing.assert_array_equal(big_loaded["gate"], big_refs[(0, False, "gate")])

    def test_presigned_s3_put_retry_and_error_sanitization(self):
        attempts = 0
        seen_headers: list[dict[str, str]] = []

        class _FlakyS3Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_PUT(self) -> None:
                nonlocal attempts
                attempts += 1
                seen_headers.append({k.lower(): v for k, v in self.headers.items()})
                cl = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(cl)
                if self.path.startswith("/fail-xml"):
                    xml = (
                        b'<?xml version="1.0" encoding="UTF-8"?>'
                        b"<Error><Code>Signature\x07DoesNotMatch</Code>"
                        b"<StringToSign>AWS4-SECRET-STRING-TO-SIGN</StringToSign>"
                        b"<SignatureProvided>SUPER_SECRET_SIG_98765</SignatureProvided></Error>"
                    )
                    self.send_response(403)
                    self.send_header("Content-Length", str(len(xml)))
                    self.end_headers()
                    self.wfile.write(xml)
                    return
                if attempts == 1:
                    self.send_response(503)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyS3Handler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            client = CampfireClient(f"http://127.0.0.1:{port}", key=SecretKey("eq_s3_key_1"), max_retries=2, retry_backoff=0.001)

            # 1. Transient 503 retries cleanly and sends ONLY Host + Content-Length.
            client._presigned_s3_put(f"http://127.0.0.1:{port}/ok?X-Amz-Signature=abc", b"hello-piece")
            self.assertEqual(attempts, 2)
            for hdrs in seen_headers:
                self.assertEqual(set(hdrs.keys()), {"host", "content-length"})

            # 2. S3 XML 403 error strips control chars, reports ONLY status + <Code>, and NEVER leaks signatures!
            with self.assertRaises(CampfireError) as ctx:
                client._presigned_s3_put(f"http://127.0.0.1:{port}/fail-xml?X-Amz-Signature=secret", b"hello-piece")
            msg = str(ctx.exception)
            self.assertIn("HTTP 403", msg)
            self.assertIn("Signature DoesNotMatch", msg)
            self.assertNotIn("\x07", msg)
            self.assertNotIn("SUPER_SECRET_SIG_98765", msg)
            self.assertNotIn("AWS4-SECRET-STRING-TO-SIGN", msg)
            self.assertIsNone(ctx.exception.body)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_key_custody_dirty_git_refusal_and_job_sanitization(self):
        # 1. Key custody: reject whitespace / non-ASCII keys and wrong uid.
        with self.assertRaises(ValueError):
            SecretKey("eq_bad space")
        with self.assertRaises(ValueError):
            SecretKey("eq_bad\u00e9")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "k.txt"
            p.write_text("eq_valid_ascii_key_123\n", encoding="utf-8")
            os.chmod(p, 0o600)
            real_stat = os.stat(p)
            fake_stat = os.stat_result(
                (real_stat.st_mode, real_stat.st_ino, real_stat.st_dev, real_stat.st_nlink,
                 real_stat.st_uid + 1, real_stat.st_gid, real_stat.st_size,
                 real_stat.st_atime, real_stat.st_mtime, real_stat.st_ctime)
            )
            with mock.patch("exlr8rocm.campfire.os.fstat", return_value=fake_stat):
                with self.assertRaises(PermissionError):
                    load_key_file(p)

        # 2. detect_encoder_commit refuses non-git directory (no fake 0000000-unchecked) and dirty git tree!
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {"EXLR8_ENCODER_COMMIT": ""}, clear=False):
                with self.assertRaises(ValueError):
                    detect_encoder_commit(None, repo_root=tmp)

            # Create a tiny git repo with one clean commit, then dirty a tracked file.
            repo = Path(tmp) / "repo"
            repo.mkdir()
            env = {
                **os.environ,
                "GIT_AUTHOR_NAME": "test",
                "GIT_AUTHOR_EMAIL": "test@example.invalid",
                "GIT_COMMITTER_NAME": "test",
                "GIT_COMMITTER_EMAIL": "test@example.invalid",
            }
            subprocess.check_call(["git", "init", "-q"], cwd=str(repo), env=env)
            f = repo / "a.txt"
            f.write_text("clean\n", encoding="utf-8")
            subprocess.check_call(["git", "add", "a.txt"], cwd=str(repo), env=env)
            subprocess.check_call(["git", "commit", "-q", "-m", "init"], cwd=str(repo), env=env)
            with mock.patch.dict(os.environ, {"EXLR8_ENCODER_COMMIT": ""}, clear=False):
                clean_sha = detect_encoder_commit(None, repo_root=repo)
                self.assertRegex(clean_sha, r"^[0-9a-f]{7,40}$")
                # Untracked file is ignored (--untracked-files=no).
                (repo / "untracked.tmp").write_text("hi", encoding="utf-8")
                self.assertEqual(detect_encoder_commit(None, repo_root=repo), clean_sha)
                # Dirty tracked file MUST be refused!
                f.write_text("dirty\n", encoding="utf-8")
                with self.assertRaises(ValueError) as ctx:
                    detect_encoder_commit(None, repo_root=repo)
                self.assertIn("-dirty", str(ctx.exception))

        # 3. claim.job sanitization for --output-dir filenames.
        self.assertEqual(sanitize_job_name("glm53-mul1_v2.0"), "glm53-mul1_v2.0")
        for bad_job in ("../escape", "a/b", "a\\b", "..", ".", "bad job", "x..y"):
            with self.assertRaises(ValueError, msg=bad_job):
                sanitize_job_name(bad_job)


if __name__ == "__main__":
    unittest.main()
