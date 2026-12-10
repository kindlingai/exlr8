"""Command-line Campfire protocol v1 AMD ROCm quantization worker (`exlr8-rocm-worker`)."""
from __future__ import annotations

import argparse
import logging
import os
import re
import secrets
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .campfire import (
    CampfireClient,
    CampfireError,
    Claim,
    ClaimGuard,
    NoOpenSlotsError,
    ProtocolMismatchError,
    SecretKey,
    atomic_write_bytes,
    load_key_file,
)
from .codebook import SUPPORTED_CAMPFIRE_CODEBOOKS
from .encoder import EncodeConfig, encode_slot
from .hessian import load_expert_hessian, load_shared_hessian
from .native import NativeEncoderBackend, NumpyReferenceBackend, load_backend
from .piece import ENCODER_ID_RE, build_piece, parse_encode_args, verify_piece_bytes
from .weights import ExpertWeightsProvider, LocalCheckpointWeights, RemoteHFWeights

LOG = logging.getLogger("exlr8rocm")
_SAFE_JOB_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def sanitize_job_name(job: str) -> str:
    """Validate claim.job before using it in local output filenames."""
    if not job or not _SAFE_JOB_RE.fullmatch(job) or ".." in job or job in (".", ".."):
        raise ValueError(f"unsafe claim.job value for output filename: {job!r}")
    return job


def detect_encoder_commit(explicit: str | None = None, *, repo_root: str | Path | None = None) -> str:
    """Resolve a clean 7-40 lowercase hex git commit for Campfire (refuses dirty trees and missing git)."""
    env_commit = os.environ.get("EXLR8_ENCODER_COMMIT")
    candidate = explicit if explicit is not None else (env_commit if env_commit else None)
    if candidate is not None:
        if not ENCODER_ID_RE.fullmatch(candidate):
            raise ValueError(
                f"encoder commit {candidate!r} must match ^[0-9a-f]{{7,40}}(-unchecked)?$ (no -dirty suffix)"
            )
        return candidate

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty_status = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception as exc:
        raise ValueError(
            "cannot determine git commit outside a clean git checkout; "
            "pass --encoder-commit <7-40 lowercase hex> or set EXLR8_ENCODER_COMMIT"
        ) from exc

    if dirty_status:
        raise ValueError(
            f"git working tree is dirty ({sha}-dirty); commit tracked changes or pass explicit --encoder-commit"
        )
    if not ENCODER_ID_RE.fullmatch(sha):
        raise ValueError(f"invalid git commit id {sha!r}")
    return sha


def build_encode_config_from_claim(
    claim: Claim,
    model_info: Mapping[str, Any],
    *,
    weights_provider: ExpertWeightsProvider,
    encoder_commit: str,
    encoding: str,
    beam_width: int = 0,
) -> EncodeConfig:
    """Resolve EncodeConfig from a Campfire Claim + /api/config model entry."""
    parsed_args = parse_encode_args(" ".join(claim.encode.args))
    hidden_size = int(model_info.get("moe_latent_size") or model_info["hidden_size"])
    if claim.shared and model_info.get("shared_intermediate_size"):
        inter_size = int(model_info["shared_intermediate_size"])
    else:
        inter_size = int(model_info["moe_intermediate_size"])
    gated = bool(model_info.get("gated", True))
    return EncodeConfig(
        layer=claim.layer,
        expert=claim.expert,
        shared=claim.shared,
        hidden_size=hidden_size,
        intermediate_size=inter_size,
        routed_experts=int(model_info["routed_experts"]),
        widths=claim.encode.widths,
        shared_widths=claim.encode.shared_widths,
        codebooks=claim.encode.codebooks,
        hessian_id=claim.encode.hessian_id,
        damping=claim.encode.damping,
        refine=claim.encode.refine,
        shrink=float(parsed_args.get("--shrink", "8000")),
        shrink_min_erank=float(parsed_args.get("--shrink-min-erank", "200")),
        shrink_skip_layers=parsed_args.get("--shrink-skip-layers", "3-6"),
        hess_min=int(parsed_args.get("--hess-min", "500")),
        hess_full=int(parsed_args.get("--hess-full", "2000")),
        gss_width=int(parsed_args.get("--gss-width", "3")),
        gated=gated,
        beam_width=beam_width,
        weights_id=claim.weights_id or weights_provider.weights_id,
        weights_name=weights_provider.weights_name,
        swiglu_limit=weights_provider.swiglu_limit,
        encoder_commit=encoder_commit,
        encoding=encoding,
    )


def process_claim(
    client: CampfireClient,
    claim: Claim,
    config_doc: Mapping[str, Any],
    *,
    weights_provider: ExpertWeightsProvider,
    backend: NativeEncoderBackend | NumpyReferenceBackend,
    encoder_commit: str,
    encoding: str = "2",
    hess_cache_dir: str | Path | None = None,
    beam_width: int = 0,
    dry_run: bool = False,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Download Hessians, encode slot, self-verify piece, and upload to Campfire."""
    models = config_doc.get("models") or {}
    if claim.model not in models:
        raise CampfireError(f"claim references unknown model {claim.model!r}")
    model_info = models[claim.model]

    enc_cfg = build_encode_config_from_claim(
        claim,
        model_info,
        weights_provider=weights_provider,
        encoder_commit=encoder_commit,
        encoding=encoding,
        beam_width=beam_width,
    )

    exp_raw, shared_raw = client.download_hessians(claim, hess_cache_dir=hess_cache_dir)
    shared_hess = load_shared_hessian(
        shared_raw,
        hidden_size=enc_cfg.hidden_size,
        intermediate_size=enc_cfg.intermediate_size,
        require_shared_down=claim.shared,
        expected_layer=claim.layer,
        expected_hessian_id=claim.encode.hessian_id,
        expected_weights_id=claim.weights_id,
    )
    expert_hess = None
    if not claim.shared:
        assert exp_raw is not None
        expert_hess = load_expert_hessian(
            exp_raw,
            hidden_size=enc_cfg.hidden_size,
            intermediate_size=enc_cfg.intermediate_size,
            expected_layer=claim.layer,
            expected_expert=claim.expert,
            expected_hessian_id=claim.encode.hessian_id,
            expected_weights_id=claim.weights_id,
        )

    weights_hf = weights_provider.load_expert(claim.layer, claim.expert, claim.shared, enc_cfg.projections)
    slot = encode_slot(weights_hf, enc_cfg, expert_hess=expert_hess, shared_hess=shared_hess, backend=backend)
    piece_bytes = build_piece(slot, claim_args=claim.encode.args)

    # Self-verify every PIECE.md invariant (including full decode + error parity) before transmitting a single byte.
    verify_piece_bytes(
        piece_bytes,
        expected_layer=claim.layer,
        expected_expert=None if claim.shared else claim.expert,
        expected_shared=claim.shared,
        expected_widths=claim.encode.widths,
        expected_shared_widths=claim.encode.shared_widths,
        expected_codebooks=claim.encode.codebooks,
        expected_hessian_id=claim.encode.hessian_id,
        expected_weights_id=claim.weights_id,
        expected_damping=claim.encode.damping,
        expected_refine=claim.encode.refine,
        expected_claim_args=claim.encode.args,
        hidden_size=enc_cfg.hidden_size,
        intermediate_size=enc_cfg.intermediate_size,
        gated=enc_cfg.gated,
        check_signs=True,
        weights_hf=weights_hf,
        hessians=slot.hessians,
    )

    if output_dir is not None:
        out_root = Path(output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        safe_job = sanitize_job_name(claim.job)
        suffix = "shared" if claim.shared else f"e{claim.expert:03d}"
        atomic_write_bytes(out_root / f"piece-{safe_job}-L{claim.layer:03d}-{suffix}.safetensors", piece_bytes)

    if dry_run:
        return {
            "job": claim.job,
            "layer": claim.layer,
            "expert": claim.expert,
            "size": len(piece_bytes),
            "dry_run": True,
        }

    return client.upload_piece(claim, piece_bytes)


def _resolve_weights_provider(
    *,
    claim: Claim | None,
    config_doc: Mapping[str, Any],
    bf16_dir: str | None,
    hf_cache_dir: str | None,
    hf_endpoint: str,
    allow_loopback_hf: bool,
    provider_cache: dict[str, ExpertWeightsProvider],
) -> ExpertWeightsProvider:
    if bf16_dir is not None:
        key = f"local:{bf16_dir}"
        if key not in provider_cache:
            provider_cache[key] = LocalCheckpointWeights(
                bf16_dir, expected_weights_id=claim.weights_id if claim else None
            )
        prov = provider_cache[key]
        if claim is not None and claim.weights_id and prov.weights_id != claim.weights_id:
            raise ValueError(
                f"local checkpoint weights_id {prov.weights_id} != claim weights_id {claim.weights_id}"
            )
        return prov

    if hf_cache_dir is None or claim is None:
        raise ValueError("either --bf16 <checkpoint-dir> or --hf-cache <cache-dir> must be provided")

    model_info = (config_doc.get("models") or {}).get(claim.model) or {}
    wref = model_info.get("weights")
    if not isinstance(wref, Mapping) or "hf" not in wref or "revision" not in wref:
        raise CampfireError(f"model {claim.model!r} does not publish HF weights reference for --hf-cache")
    hf_repo = str(wref["hf"])
    revision = str(wref["revision"])
    key = f"hf:{hf_repo}@{revision}"
    if key not in provider_cache:
        provider_cache[key] = RemoteHFWeights(
            hf_repo,
            revision,
            hf_cache_dir,
            expected_weights_id=claim.weights_id or wref.get("id"),
            endpoint=hf_endpoint,
            allow_loopback=allow_loopback_hf,
        )
    return provider_cache[key]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="exlr8-rocm-worker",
        description="AMD ROCm (gfx1201 / general ROCm) Campfire protocol v1 quantization worker for EXLR8.",
    )
    p.add_argument("--url", default="https://campfire.kindlingai.dev", help="Campfire site base URL (https://)")
    p.add_argument("--key-file", required=True, help="Path to 0600 file containing Campfire API key (eq_...)")
    p.add_argument("--job", default=None, help="Explicit Campfire job name (default: match active jobs)")
    p.add_argument("--layer", type=int, default=None, help="Optional target MoE layer index")
    p.add_argument("--expert", type=int, default=None, help="Optional target expert slot index (requires --layer)")
    p.add_argument("--watch", action="store_true", help="Continuously claim and encode slots until interrupted")
    p.add_argument("--poll-interval", type=float, default=20.0, help="Seconds to wait on 409 no open slots in --watch mode")
    p.add_argument("--count", type=int, default=None, help="Optional batch claim count (1..16)")
    p.add_argument("--max-slots", type=int, default=None, help="Stop after processing this many slots")
    p.add_argument("--bf16", default=None, help="Path to local sharded BF16 checkpoint directory")
    p.add_argument("--hf-cache", default=None, help="Directory for Hugging Face byte-range weight cache")
    p.add_argument("--hf-endpoint", default="https://huggingface.co", help="Hugging Face Hub base URL")
    p.add_argument("--hess-cache", default=None, help="Directory to cache routed layer shared Hessians")
    p.add_argument(
        "--backend",
        choices=("auto", "rocm", "cpu", "numpy"),
        default="auto",
        help="Compute backend: auto (prefer ROCm HIP), rocm (require GPU), cpu (C++ ref), numpy",
    )
    p.add_argument(
        "--codebooks",
        default=",".join(SUPPORTED_CAMPFIRE_CODEBOOKS),
        help="Comma-separated codebooks advertised to Campfire",
    )
    p.add_argument("--encoder-commit", default=None, help="Clean 7-40 lowercase hex commit id (no -dirty)")
    p.add_argument("--encoding", default="2", help="Encoder output format version integer (default: 2)")
    p.add_argument("--beam-width", type=int, default=0, help="Beam width override for 20-bit pair search (0=auto)")
    p.add_argument("--dry-run", action="store_true", help="Encode and verify locally without uploading")
    p.add_argument("--output-dir", default=None, help="Optional directory to save encoded piece files")
    p.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    return p


def run_worker(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.expert is not None and args.layer is None:
        raise ValueError("--expert requires --layer")
    if args.bf16 is None and args.hf_cache is None:
        raise ValueError("one of --bf16 or --hf-cache is required")

    key: SecretKey = load_key_file(args.key_file)
    encoder_commit = detect_encoder_commit(args.encoder_commit)
    advertised_codebooks = [cb.strip() for cb in args.codebooks.split(",") if cb.strip()]
    backend = load_backend(args.backend)
    if args.backend == "auto" and not args.dry_run and backend.info.backend != "rocm":
        raise RuntimeError(
            f"ROCm GPU backend unavailable on --backend auto (resolved {backend.info.backend!r}); "
            "refusing silent CPU fallback for Campfire uploads (pass --backend cpu explicitly or --dry-run)"
        )
    LOG.info(
        "backend=%s device=%s arch=%s warp_size=%d codebooks=%s",
        backend.info.backend,
        backend.info.device,
        backend.info.arch,
        backend.info.warp_size,
        ",".join(advertised_codebooks),
    )

    client = CampfireClient(args.url, key=key)
    guard = ClaimGuard(client)
    guard.install_signal_handlers()

    provider_cache: dict[str, ExpertWeightsProvider] = {}
    local_weights_ids: list[str] | None = None
    if args.bf16 is not None:
        local_prov = LocalCheckpointWeights(args.bf16)
        provider_cache[f"local:{args.bf16}"] = local_prov
        local_weights_ids = [local_prov.weights_id]

    try:
        config_doc = client.get_config()
        jobs = client.list_jobs()
        LOG.info("connected to Campfire (%d active jobs, protocol v1)", len(jobs))

        processed = 0
        while not guard.stop_event.is_set():
            req_token = secrets.token_urlsafe(18)
            guard.register_pending_request(req_token)
            try:
                with guard.defer_signals():
                    claims = client.create_claim(
                        encoder=encoder_commit,
                        encoding=int(args.encoding),
                        codebooks=advertised_codebooks,
                        job=args.job,
                        weights=local_weights_ids if args.job is None else None,
                        layer=args.layer,
                        expert=args.expert,
                        count=args.count,
                        request_id=req_token,
                    )
                    for claim in claims:
                        guard.register(claim)
                    guard.clear_pending_request(req_token)
            except NoOpenSlotsError as exc:
                guard.clear_pending_request(req_token)
                LOG.info("no open slots available (%s)", exc)
                if not args.watch:
                    return 0
                guard.stop_event.wait(max(1.0, float(args.poll_interval)))
                continue
            except CampfireError as exc:
                if exc.status is not None and 400 <= exc.status < 500:
                    guard.clear_pending_request(req_token)
                raise

            for claim in claims:
                if guard.stop_event.is_set():
                    break
                try:
                    wprov = _resolve_weights_provider(
                        claim=claim,
                        config_doc=config_doc,
                        bf16_dir=args.bf16,
                        hf_cache_dir=args.hf_cache,
                        hf_endpoint=args.hf_endpoint,
                        allow_loopback_hf=args.hf_endpoint.startswith("http://127.0.0.1")
                        or args.hf_endpoint.startswith("http://localhost"),
                        provider_cache=provider_cache,
                    )
                    reply = process_claim(
                        client,
                        claim,
                        config_doc,
                        weights_provider=wprov,
                        backend=backend,
                        encoder_commit=encoder_commit,
                        encoding=args.encoding,
                        hess_cache_dir=args.hess_cache,
                        beam_width=args.beam_width,
                        dry_run=args.dry_run,
                        output_dir=args.output_dir,
                    )
                    if args.dry_run:
                        client.release_claim(claim.job, claim.layer, claim.expert)
                    guard.unregister(claim)
                    processed += 1
                    LOG.info(
                        "completed job=%s layer=%d expert=%d size=%s",
                        claim.job,
                        claim.layer,
                        claim.expert,
                        reply.get("size"),
                    )
                    if args.max_slots is not None and processed >= args.max_slots:
                        guard.release_all_active()
                        return 0
                except Exception:
                    try:
                        client.release_claim(claim.job, claim.layer, claim.expert)
                        guard.unregister(claim)
                    except CampfireError as rel_exc:
                        if rel_exc.status in (404, 410):
                            guard.unregister(claim)
                        else:
                            LOG.warning(
                                "failed to release claim %s/%d/%d after error (kept tracked): %s",
                                claim.job,
                                claim.layer,
                                claim.expert,
                                key.redact(str(rel_exc)),
                            )
                    except Exception as rel_exc:
                        LOG.warning(
                            "failed to release claim %s/%d/%d after error (kept tracked): %s",
                            claim.job,
                            claim.layer,
                            claim.expert,
                            key.redact(str(rel_exc)),
                        )
                    raise

            if not args.watch:
                break
        if guard.signal_received is not None:
            return 128 + guard.signal_received
        return 130 if guard.stop_event.is_set() else 0
    except KeyboardInterrupt:
        LOG.warning("interrupted; releasing active claims")
        return 128 + guard.signal_received if guard.signal_received is not None else 130
    except ProtocolMismatchError as exc:
        LOG.error("protocol/encoder upgrade required: %s", key.redact(str(exc)))
        return 2
    finally:
        guard.release_all_active()
        guard.restore_signal_handlers()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        return run_worker(args)
    except Exception as exc:
        LOG.error("worker failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
