"""AMD ROCm Campfire (protocol v1) quantization worker for EXLR8."""
from __future__ import annotations

from .campfire import CampfireClient, CampfireError, ProtocolMismatchError, SecretKey, load_key_file
from .codebook import (
    CODEBOOK_IDS,
    CODEBOOK_METADATA,
    CODEBOOK_PREFIXES,
    SUPPORTED_CAMPFIRE_CODEBOOKS,
    codebook_values,
    decode_tiles,
    hadamard_128,
    pack_tile_states,
    reconstruct,
    round_e4m3fn,
)
from .encoder import EncodeConfig, EncodedSlot, encode_slot
from .hessian import RegularizedHessians, load_expert_hessian, load_shared_hessian, regularize_hessians, unpack_triu
from .piece import build_piece, decode_piece_bytes, parse_encode_args, verify_piece_bytes
from .signs import intermediate_signs, layer_signs
from .weights import LocalCheckpointWeights, RemoteHFWeights, compute_weights_id

__all__ = [
    "CODEBOOK_IDS",
    "CODEBOOK_METADATA",
    "CODEBOOK_PREFIXES",
    "SUPPORTED_CAMPFIRE_CODEBOOKS",
    "CampfireClient",
    "CampfireError",
    "EncodeConfig",
    "EncodedSlot",
    "LocalCheckpointWeights",
    "ProtocolMismatchError",
    "RegularizedHessians",
    "RemoteHFWeights",
    "SecretKey",
    "build_piece",
    "codebook_values",
    "compute_weights_id",
    "decode_piece_bytes",
    "decode_tiles",
    "encode_slot",
    "hadamard_128",
    "intermediate_signs",
    "layer_signs",
    "load_expert_hessian",
    "load_key_file",
    "load_shared_hessian",
    "pack_tile_states",
    "parse_encode_args",
    "reconstruct",
    "regularize_hessians",
    "round_e4m3fn",
    "unpack_triu",
    "verify_piece_bytes",
]
