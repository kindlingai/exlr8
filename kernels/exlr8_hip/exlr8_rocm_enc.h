// C ABI for the EXLR8 AMD ROCm / CPU trellis quantization encoder backend.
//
// Exposed by both libexlr8_rocm_enc.so (HIP + hipBLAS + hipSOLVER) and
// libexlr8_cpu_enc.so (reference C++17 fallback) so Python callers and tests
// share one exact binary interface.
//
// Dual-licensed under MIT or Apache-2.0, at your option.
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct exlr8_backend_info {
  char backend[16];     // "rocm" or "cpu"
  char device[128];     // GPU model name or "CPU reference"
  char arch[32];        // e.g. "gfx1201" or "host"
  int32_t warp_size;    // 32 (RDNA4 gfx1201), 64 (CDNA), or 0 (CPU)
  int32_t compute_units;
} exlr8_backend_info_t;

// Query backend capabilities. Returns 0 on success, non-zero on error.
int32_t exlr8_enc_backend_info(exlr8_backend_info_t *out_info);

// Decode packed tiles uint8 [n_tiles, 32*K] (16*k2 bytes per tile) into
// float32 [n_tiles, 16, 16] in (input, output) row-major order.
int32_t exlr8_enc_decode_tiles(const uint8_t *codes, int32_t n_tiles, int32_t k2, int32_t codebook,
                               float *out_tiles);

// Encode float32 tiles [n_tiles, 16, 16] via tail-biting two-pass Viterbi
// search (plus optional seam refinement steps) into int16 [n_tiles, 8*k2]
// packed in exllamav3 / FORMAT.md tensor-core order.
//
// Also optionally outputs decoded tiles [n_tiles, 16, 16] (if out_decoded != NULL)
// and per-tile squared errors [n_tiles] (if out_mse != NULL).
//
// beam_width <= 0 selects exact full-state Viterbi (all 2^16 states for
// mcg/mul1, all 2^20 states for pmcgx/pmul1x on GPU). On CPU, beam_width > 0
// bounds 20-bit pair search width for fast unit tests.
int32_t exlr8_enc_encode_tiles(const float *target_tiles, int32_t n_tiles, int32_t k2, int32_t codebook,
                               const int32_t *refine_steps, int32_t n_refine, int32_t beam_width,
                               int16_t *out_codes, float *out_decoded, float *out_mse);

// Apply 128-point Sylvester Hadamard (scaled 1/sqrt(128)) along the last
// dimension of x [rows, cols] (cols % 128 == 0), with optional pre/post
// per-column float32 scale vectors (may be NULL).
int32_t exlr8_enc_hadamard_128(const float *x, int64_t rows, int64_t cols, const float *pre, const float *post,
                               float *out);

// Compute block-16 unit-lower-triangular LDLQ feedback factor L_tilde from
// symmetric Hessian H [dim, dim] (dim % 16 == 0, row-major float32) using
// FP32-accumulated Cholesky damping (hipSOLVER Spotrf + hipBLAS Strsm on ROCm).
//
// Applies diagonal damping (sigma * trace(H)/dim) and bumps damping smoothly
// if H is near-singular. Writes block-unit-lower L_tilde [dim, dim] row-major
// float32 and optionally reports the effective damping used.
int32_t exlr8_enc_cholesky_ldlq_factor(const float *h_in, int32_t dim, float sigma_init, float *out_l_tilde,
                                       float *out_sigma_used);

// Run full block-16 LDLQ quantization of rotated matrix T [k_in, n_out]
// (k_in % 16 == 0, n_out % 16 == 0) using precomputed block-unit-lower
// L_tilde [k_in, k_in] (may be NULL for identity/RTN mode).
// Walks blocks k = (k_in/16)-1 down to 0, feeding back committed errors
// Delta_j = T_orig_j - T_hat_j via hipBLAS Sgemm (on ROCm) and encoding each
// 16-row block's n_out/16 tiles via exlr8_enc_encode_tiles.
// Writes packed codes int16 [k_in/16, n_out/16, 8*k2] and decoded T_hat [k_in, n_out].
int32_t exlr8_enc_ldlq_quantize(const float *t_orig, const float *l_tilde, int32_t k_in, int32_t n_out,
                                int32_t k2, int32_t codebook, const int32_t *refine_steps, int32_t n_refine,
                                int32_t beam_width, int16_t *out_codes, float *out_t_hat);

#ifdef __cplusplus
}
#endif
