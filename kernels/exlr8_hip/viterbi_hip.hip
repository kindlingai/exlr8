// AMD ROCm / HIP quantization encoder backend for EXLR8 Campfire workers.
//
// Implements the exlr8_rocm_enc.h C ABI using:
// - HIP Viterbi tail-biting trellis encoder kernels (mcg, mul1, pmcgx, pmul1x,
//   and -f16 variants) with warpSize-guarded wave32 (RDNA4 gfx1201) and wave64
//   (CDNA gfx942/gfx90a) reductions
// - hipSOLVER Spotrf + hipBLAS Strsm / Sgemm for FP32-accumulated Cholesky
//   damping and block-16 LDLQ error feedback
// - HIP 128-point Sylvester Hadamard and tile decode kernels
//
// Dual-licensed under MIT or Apache-2.0, at your option.
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipsolver/hipsolver.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "exlr8_enc_common.h"
#include "exlr8_rocm_enc.h"

namespace {

constexpr float INF_COST = 1e30f;

#define EXLR8_HIP_CHECK(expr)                         \
  do {                                                \
    hipError_t _err = (expr);                         \
    if (_err != hipSuccess) return -static_cast<int32_t>(_err); \
  } while (0)

#define EXLR8_BLAS_CHECK(expr)                        \
  do {                                                \
    hipblasStatus_t _st = (expr);                     \
    if (_st != HIPBLAS_STATUS_SUCCESS) return -1000 - static_cast<int32_t>(_st); \
  } while (0)

#define EXLR8_SOLVER_CHECK(expr)                      \
  do {                                                \
    hipsolverStatus_t _st = (expr);                   \
    if (_st != HIPSOLVER_STATUS_SUCCESS) return -2000 - static_cast<int32_t>(_st); \
  } while (0)

// Build 65536-entry fp32 codebook LUT for 16-bit state codebooks (mcg, mul1, -f16).
__global__ void build_lut16_kernel(float *__restrict__ lut, int cb) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s < 65536) {
    lut[s] = exlr8::codebook_eval_single(static_cast<uint32_t>(s), cb);
  }
}

__global__ void init_cost_uniform_kernel(float *__restrict__ cost, int n_states) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s < n_states) cost[s] = 0.0f;
}

__global__ void init_cost_pinned_kernel(float *__restrict__ cost, int n_states, int pin_state) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s < n_states) cost[s] = (s == pin_state) ? 0.0f : INF_COST;
}

// One Viterbi DP step for 16-bit single-weight codebooks (65,536 states).
__global__ void viterbi_step16_kernel(const float *__restrict__ cost_in, float *__restrict__ cost_out,
                                      uint8_t *__restrict__ backptr_row, const float *__restrict__ lut,
                                      float target, int step_bits) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= 65536) return;
  const int n_preds = 1 << step_bits;
  const int shift_hi = 16 - step_bits;
  const int base_prev = s >> step_bits;
  float best = INF_COST;
  int best_p = 0;
  for (int p = 0; p < n_preds; ++p) {
    const int prev = base_prev | (p << shift_hi);
    const float c = cost_in[prev];
    if (c < best) {
      best = c;
      best_p = p;
    }
  }
  const float diff = lut[s] - target;
  cost_out[s] = best + diff * diff;
  if (backptr_row != nullptr) {
    backptr_row[s] = static_cast<uint8_t>(best_p);
  }
}

// One Viterbi DP step for 20-bit pair codebooks (1,048,576 states).
// Evaluates pair codebook directly in registers so zero LUT bandwidth is consumed.
__global__ void viterbi_step20_kernel(const float *__restrict__ cost_in, float *__restrict__ cost_out,
                                      uint16_t *__restrict__ backptr_row, int cb, float target0, float target1,
                                      int step_bits) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= 1048576) return;
  const int n_preds = 1 << step_bits;
  const int shift_hi = 20 - step_bits;
  const int base_prev = s >> step_bits;
  float best = INF_COST;
  int best_p = 0;
  for (int p = 0; p < n_preds; ++p) {
    const int prev = base_prev | (p << shift_hi);
    const float c = cost_in[prev];
    if (c < best) {
      best = c;
      best_p = p;
    }
  }
  float v0 = 0.0f, v1 = 0.0f;
  exlr8::codebook_eval_pair(static_cast<uint32_t>(s), cb, v0, v1);
  const float d0 = v0 - target0;
  const float d1 = v1 - target1;
  cost_out[s] = best + d0 * d0 + d1 * d1;
  if (backptr_row != nullptr) {
    backptr_row[s] = static_cast<uint16_t>(best_p);
  }
}

// Two-stage warpSize-guarded argmin reduction safe on both wave32 (gfx1201) and wave64 (gfx942).
__global__ void argmin_block_kernel(const float *__restrict__ cost, int n_states, float *__restrict__ block_vals,
                                    int *__restrict__ block_idxs) {
  float best_val = INF_COST;
  int best_idx = 0;
  const int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_states; i += stride) {
    const float v = cost[i];
    if (v < best_val) {
      best_val = v;
      best_idx = i;
    }
  }
  exlr8::wave_reduce_argmin(best_val, best_idx);
  // Up to 256 / 32 = 8 waves per block (wave32) or 256 / 64 = 4 waves (wave64).
  __shared__ float s_vals[32];
  __shared__ int s_idxs[32];
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const int n_waves = (blockDim.x + warpSize - 1) / warpSize;
  if (lane == 0) {
    s_vals[wave] = best_val;
    s_idxs[wave] = best_idx;
  }
  __syncthreads();
  if (wave == 0) {
    float v = (lane < n_waves) ? s_vals[lane] : INF_COST;
    int idx = (lane < n_waves) ? s_idxs[lane] : 0;
    exlr8::wave_reduce_argmin(v, idx);
    if (lane == 0) {
      block_vals[blockIdx.x] = v;
      block_idxs[blockIdx.x] = idx;
    }
  }
}

__global__ void argmin_final_kernel(const float *__restrict__ block_vals, const int *__restrict__ block_idxs,
                                    int n_blocks, int *__restrict__ out_idx) {
  float best_val = INF_COST;
  int best_idx = 0;
  for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
    const float v = block_vals[i];
    const int idx = block_idxs[i];
    if (v < best_val || (v == best_val && idx < best_idx)) {
      best_val = v;
      best_idx = idx;
    }
  }
  exlr8::wave_reduce_argmin(best_val, best_idx);
  __shared__ float s_vals[32];
  __shared__ int s_idxs[32];
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const int n_waves = (blockDim.x + warpSize - 1) / warpSize;
  if (lane == 0) {
    s_vals[wave] = best_val;
    s_idxs[wave] = best_idx;
  }
  __syncthreads();
  if (wave == 0) {
    float v = (lane < n_waves) ? s_vals[lane] : INF_COST;
    int idx = (lane < n_waves) ? s_idxs[lane] : 0;
    exlr8::wave_reduce_argmin(v, idx);
    if (lane == 0) {
      *out_idx = idx;
    }
  }
}

// Backtrace 256 steps for 16-bit state codebook on device (1 thread, tiny latency).
__global__ void backtrace16_kernel(const uint8_t *__restrict__ backptr, int pin_state, int step_bits,
                                   uint32_t *__restrict__ out_states) {
  if (threadIdx.x != 0) return;
  const int shift_hi = 16 - step_bits;
  int cur = pin_state;
  for (int step = 255; step >= 0; --step) {
    out_states[step] = static_cast<uint32_t>(cur);
    const int p = static_cast<int>(backptr[step * 65536 + cur]);
    cur = (cur >> step_bits) | (p << shift_hi);
  }
}

// Backtrace 128 steps for 20-bit pair codebook starting cyclically at start_step.
__global__ void backtrace20_kernel(const uint16_t *__restrict__ backptr, int pin_state, int start_step,
                                   int step_bits, uint32_t *__restrict__ out_states) {
  if (threadIdx.x != 0) return;
  const int shift_hi = 20 - step_bits;
  int cur = pin_state;
  for (int t = 127; t >= 0; --t) {
    const int step = (start_step + t) & 127;
    out_states[step] = static_cast<uint32_t>(cur);
    const int p = static_cast<int>(backptr[static_cast<int64_t>(t) * 1048576LL + cur]);
    cur = (cur >> step_bits) | (p << shift_hi);
  }
}

// Decode tiles kernel (1 logical 32-lane sub-warp per tile, wave32 & wave64 safe).
__global__ void decode_tiles_hip_kernel(const uint32_t *__restrict__ codes, int n_tiles, int k2, int cb,
                                        float *__restrict__ out_tiles) {
  const int tile = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (tile >= n_tiles) return;
  const int lane = threadIdx.x & 31;
  const bool pair = exlr8::codebook_is_pair(cb);
  const int nw = 4 * k2;
  const int total = 32 * nw;
  const int width = pair ? 20 : 16;
  const int step = pair ? k2 : (k2 / 2);
  const int ns = pair ? 4 : 8;
  const uint32_t *src = codes + static_cast<int64_t>(tile) * nw;

  int first = (step * (ns * lane + 1) - width) % total;
  if (first < 0) first += total;
  const int a = first >> 5;
  const int b0 = first & 31;
  const uint32_t w0 = src[a];
  const uint32_t w1 = src[(a + 1) % nw];
  const uint32_t w2 = src[(a + 2) % nw];

  float v[8];
  for (int q = 0; q < ns; ++q) {
    const int o = b0 + step * q;
    const uint32_t hi = o < 32 ? w0 : (o < 64 ? w1 : w2);
    const uint32_t lo = o < 32 ? w1 : (o < 64 ? w2 : 0u);
    const uint32_t state = exlr8::funnelshift_l_u32(lo, hi, o & 31) >> (32 - width);
    if (!pair) {
      v[q] = exlr8::codebook_eval_single(state, cb);
    } else {
      exlr8::codebook_eval_pair(state, cb, v[2 * q], v[2 * q + 1]);
    }
  }
  float *dst = out_tiles + static_cast<int64_t>(tile) * 256;
  const int base_j = 8 * lane;
  for (int i = 0; i < 8; ++i) {
    dst[exlr8::tile_perm_index(base_j + i)] = v[i];
  }
}

// 128-point Sylvester Hadamard along last dimension (wave32 & wave64 safe).
__global__ void had128_f32_kernel(const float *__restrict__ x, const float *__restrict__ pre,
                                  const float *__restrict__ post, int64_t blocks, int64_t cols,
                                  float *__restrict__ out) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (b >= blocks) return;
  const int lane = threadIdx.x & 31;
  const int64_t e0 = b * 128 + 4 * lane;
  const int64_t col = e0 % cols;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x[e0 + i] * (pre ? pre[col + i] : 1.0f);
  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = exlr8::wave_shfl_xor_sub32(v[i], h);
      v[i] = (lane & h) ? p - v[i] : v[i] + p;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) out[e0 + i] = v[i] * exlr8::HAD128_SCALE * (post ? post[col + i] : 1.0f);
}

// Zero strict upper triangle of row-major [dim, dim] matrix (strict lower triangle in col-major)
// after hipsolverSpotrf(UPPER).
__global__ void zero_strict_upper_rm_kernel(float *__restrict__ mat, int dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = dim * dim;
  if (idx >= total) return;
  const int r = idx / dim;
  const int c = idx % dim;
  if (c > r) mat[idx] = 0.0f;
}

// Set 16x16 diagonal blocks of row-major L_tilde to identity.
__global__ void set_diag_blocks_identity_kernel(float *__restrict__ mat, int dim) {
  const int blk = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid >= 256) return;
  const int r = blk * 16 + (tid >> 4);
  const int c = blk * 16 + (tid & 15);
  mat[r * dim + c] = (r == c) ? 1.0f : 0.0f;
}

// Add scalar damping to diagonal of row-major [dim, dim] matrix.
__global__ void add_diag_kernel(float *__restrict__ mat, int dim, float diag_add) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < dim) {
    mat[i * dim + i] += diag_add;
  }
}

void pack_stream_bits_host(const std::vector<uint32_t> &states, int n_steps, int step_bits, int k2,
                           int16_t *out_codes) {
  const int nw32 = 4 * k2;
  std::vector<uint32_t> words(static_cast<size_t>(nw32), 0u);
  int bit_pos = 0;
  const uint32_t mask = (1u << step_bits) - 1u;
  for (int i = 0; i < n_steps; ++i) {
    const uint32_t emit = states[static_cast<size_t>(i)] & mask;
    for (int b = step_bits - 1; b >= 0; --b) {
      const uint32_t bit = (emit >> b) & 1u;
      const int w = bit_pos >> 5;
      const int shift = 31 - (bit_pos & 31);
      words[static_cast<size_t>(w)] |= (bit << shift);
      ++bit_pos;
    }
  }
  for (int w = 0; w < nw32; ++w) {
    out_codes[2 * w + 0] = static_cast<int16_t>(words[static_cast<size_t>(w)] & 0xFFFFu);
    out_codes[2 * w + 1] = static_cast<int16_t>((words[static_cast<size_t>(w)] >> 16) & 0xFFFFu);
  }
}

int find_argmin_gpu(const float *d_cost, int n_states, float *d_bvals, int *d_bidxs, int *d_out,
                    int max_blocks) {
  const int threads = 256;
  const int blocks = std::min(max_blocks, (n_states + threads - 1) / threads);
  hipLaunchKernelGGL(argmin_block_kernel, dim3(blocks), dim3(threads), 0, 0, d_cost, n_states, d_bvals, d_bidxs);
  hipLaunchKernelGGL(argmin_final_kernel, dim3(1), dim3(threads), 0, 0, d_bvals, d_bidxs, blocks, d_out);
  int host_idx = 0;
  hipError_t err = hipMemcpy(&host_idx, d_out, sizeof(int), hipMemcpyDeviceToHost);
  return (err == hipSuccess) ? host_idx : -1;
}

}  // namespace

extern "C" {

int32_t exlr8_enc_backend_info(exlr8_backend_info_t *out_info) {
  if (!out_info) return -1;
  std::memset(out_info, 0, sizeof(*out_info));
  std::snprintf(out_info->backend, sizeof(out_info->backend), "%s", "rocm");
  int dev = 0;
  hipError_t err = hipGetDevice(&dev);
  if (err != hipSuccess) return -static_cast<int32_t>(err);
  hipDeviceProp_t prop{};
  err = hipGetDeviceProperties(&prop, dev);
  if (err != hipSuccess) return -static_cast<int32_t>(err);
  std::snprintf(out_info->device, sizeof(out_info->device), "%s", prop.name);
  std::snprintf(out_info->arch, sizeof(out_info->arch), "%s", prop.gcnArchName);
  out_info->warp_size = static_cast<int32_t>(prop.warpSize);
  out_info->compute_units = static_cast<int32_t>(prop.multiProcessorCount);
  return 0;
}

int32_t exlr8_enc_decode_tiles(const uint8_t *codes, int32_t n_tiles, int32_t k2, int32_t codebook,
                               float *out_tiles) {
  if (!codes || !out_tiles || n_tiles < 0 || !exlr8::width_valid(k2, codebook)) return -1;
  if (n_tiles == 0) return 0;
  const size_t in_bytes = static_cast<size_t>(n_tiles) * static_cast<size_t>(16 * k2);
  const size_t out_bytes = static_cast<size_t>(n_tiles) * 256u * sizeof(float);
  uint32_t *d_codes = nullptr;
  float *d_out = nullptr;
  EXLR8_HIP_CHECK(hipMalloc(&d_codes, in_bytes));
  hipError_t e2 = hipMalloc(&d_out, out_bytes);
  if (e2 != hipSuccess) {
    (void)hipFree(d_codes);
    return -static_cast<int32_t>(e2);
  }
  hipError_t err = hipMemcpy(d_codes, codes, in_bytes, hipMemcpyHostToDevice);
  if (err == hipSuccess) {
    const unsigned grid = static_cast<unsigned>((n_tiles + 3) / 4);
    hipLaunchKernelGGL(decode_tiles_hip_kernel, dim3(grid), dim3(128), 0, 0, d_codes, n_tiles, k2, codebook, d_out);
    err = hipGetLastError();
  }
  if (err == hipSuccess) err = hipMemcpy(out_tiles, d_out, out_bytes, hipMemcpyDeviceToHost);
  (void)hipFree(d_out);
  (void)hipFree(d_codes);
  return (err == hipSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t exlr8_enc_hadamard_128(const float *x, int64_t rows, int64_t cols, const float *pre, const float *post,
                               float *out) {
  if (!x || !out || rows < 0 || cols <= 0 || (cols % 128) != 0) return -1;
  if (rows == 0) return 0;
  const size_t n_elem = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  const size_t mat_bytes = n_elem * sizeof(float);
  const size_t vec_bytes = static_cast<size_t>(cols) * sizeof(float);
  float *d_x = nullptr, *d_out = nullptr, *d_pre = nullptr, *d_post = nullptr;
  hipError_t err = hipMalloc(&d_x, mat_bytes);
  if (err == hipSuccess) err = hipMalloc(&d_out, mat_bytes);
  if (err == hipSuccess && pre) err = hipMalloc(&d_pre, vec_bytes);
  if (err == hipSuccess && post) err = hipMalloc(&d_post, vec_bytes);
  if (err == hipSuccess) err = hipMemcpy(d_x, x, mat_bytes, hipMemcpyHostToDevice);
  if (err == hipSuccess && pre) err = hipMemcpy(d_pre, pre, vec_bytes, hipMemcpyHostToDevice);
  if (err == hipSuccess && post) err = hipMemcpy(d_post, post, vec_bytes, hipMemcpyHostToDevice);
  if (err == hipSuccess) {
    const int64_t blocks = static_cast<int64_t>(n_elem / 128);
    const unsigned grid = static_cast<unsigned>((blocks + 7) / 8);
    hipLaunchKernelGGL(had128_f32_kernel, dim3(grid), dim3(256), 0, 0, d_x, d_pre, d_post, blocks, cols, d_out);
    err = hipGetLastError();
  }
  if (err == hipSuccess) err = hipMemcpy(out, d_out, mat_bytes, hipMemcpyDeviceToHost);
  if (d_post) (void)hipFree(d_post);
  if (d_pre) (void)hipFree(d_pre);
  if (d_out) (void)hipFree(d_out);
  if (d_x) (void)hipFree(d_x);
  return (err == hipSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t exlr8_enc_encode_tiles(const float *target_tiles, int32_t n_tiles, int32_t k2, int32_t codebook,
                               const int32_t *refine_steps, int32_t n_refine, int32_t /*beam_width*/,
                               int16_t *out_codes, float *out_decoded, float *out_mse) {
  if (!target_tiles || !out_codes || n_tiles < 0 || !exlr8::width_valid(k2, codebook)) return -1;
  if (n_tiles == 0) return 0;

  const bool pair = exlr8::codebook_is_pair(codebook);
  const int n_states = pair ? 1048576 : 65536;
  const int n_steps = pair ? 128 : 256;
  const int step_bits = pair ? k2 : (k2 / 2);
  const int threads = 256;
  const int grid_states = (n_states + threads - 1) / threads;
  const int max_red_blocks = 256;

  float *d_cost_a = nullptr, *d_cost_b = nullptr, *d_lut = nullptr, *d_bvals = nullptr;
  int *d_bidxs = nullptr, *d_argmin = nullptr;
  uint32_t *d_states = nullptr;
  uint8_t *d_bp16 = nullptr;
  uint16_t *d_bp20 = nullptr;

  hipError_t err = hipMalloc(&d_cost_a, static_cast<size_t>(n_states) * sizeof(float));
  if (err == hipSuccess) err = hipMalloc(&d_cost_b, static_cast<size_t>(n_states) * sizeof(float));
  if (err == hipSuccess) err = hipMalloc(&d_bvals, static_cast<size_t>(max_red_blocks) * sizeof(float));
  if (err == hipSuccess) err = hipMalloc(&d_bidxs, static_cast<size_t>(max_red_blocks) * sizeof(int));
  if (err == hipSuccess) err = hipMalloc(&d_argmin, sizeof(int));
  if (err == hipSuccess) err = hipMalloc(&d_states, static_cast<size_t>(n_steps) * sizeof(uint32_t));
  if (err == hipSuccess && !pair) {
    err = hipMalloc(&d_lut, 65536u * sizeof(float));
    if (err == hipSuccess) err = hipMalloc(&d_bp16, static_cast<size_t>(256) * 65536u * sizeof(uint8_t));
  } else if (err == hipSuccess && pair) {
    err = hipMalloc(&d_bp20, static_cast<size_t>(128) * 1048576u * sizeof(uint16_t));
  }

  if (err == hipSuccess && !pair) {
    hipLaunchKernelGGL(build_lut16_kernel, dim3(65536 / threads), dim3(threads), 0, 0, d_lut, codebook);
    err = hipGetLastError();
  }

  std::vector<uint32_t> best_states(static_cast<size_t>(n_steps));
  std::vector<uint32_t> cand_states(static_cast<size_t>(n_steps));
  float stream_target[256];

  for (int tile = 0; err == hipSuccess && tile < n_tiles; ++tile) {
    const float *tile_in = target_tiles + static_cast<int64_t>(tile) * 256;
    for (int j = 0; j < 256; ++j) {
      stream_target[j] = tile_in[exlr8::tile_perm_index(j)];
    }

    // Pass 1: uniform start -> find best ending state to pin the tail-biting ring.
    hipLaunchKernelGGL(init_cost_uniform_kernel, dim3(grid_states), dim3(threads), 0, 0, d_cost_a, n_states);
    float *cur_in = d_cost_a;
    float *cur_out = d_cost_b;
    for (int step = 0; step < n_steps; ++step) {
      if (!pair) {
        hipLaunchKernelGGL(viterbi_step16_kernel, dim3(grid_states), dim3(threads), 0, 0, cur_in, cur_out, nullptr,
                           d_lut, stream_target[step], step_bits);
      } else {
        hipLaunchKernelGGL(viterbi_step20_kernel, dim3(grid_states), dim3(threads), 0, 0, cur_in, cur_out, nullptr,
                           codebook, stream_target[2 * step], stream_target[2 * step + 1], step_bits);
      }
      std::swap(cur_in, cur_out);
    }
    err = hipGetLastError();
    if (err != hipSuccess) break;
    int pin_state = find_argmin_gpu(cur_in, n_states, d_bvals, d_bidxs, d_argmin, max_red_blocks);
    if (pin_state < 0) {
      err = hipErrorUnknown;
      break;
    }

    // Pass 2: pinned closed ring starting at step 0.
    hipLaunchKernelGGL(init_cost_pinned_kernel, dim3(grid_states), dim3(threads), 0, 0, d_cost_a, n_states, pin_state);
    cur_in = d_cost_a;
    cur_out = d_cost_b;
    for (int step = 0; step < n_steps; ++step) {
      if (!pair) {
        hipLaunchKernelGGL(viterbi_step16_kernel, dim3(grid_states), dim3(threads), 0, 0, cur_in, cur_out,
                           d_bp16 + static_cast<size_t>(step) * 65536u, d_lut, stream_target[step], step_bits);
      } else {
        hipLaunchKernelGGL(viterbi_step20_kernel, dim3(grid_states), dim3(threads), 0, 0, cur_in, cur_out,
                           d_bp20 + static_cast<size_t>(step) * 1048576u, codebook, stream_target[2 * step],
                           stream_target[2 * step + 1], step_bits);
      }
      std::swap(cur_in, cur_out);
    }
    err = hipGetLastError();
    if (err != hipSuccess) break;
    float best_err = 0.0f;
    err = hipMemcpy(&best_err, cur_in + pin_state, sizeof(float), hipMemcpyDeviceToHost);
    if (err != hipSuccess) break;
    if (!pair) {
      hipLaunchKernelGGL(backtrace16_kernel, dim3(1), dim3(1), 0, 0, d_bp16, pin_state, step_bits, d_states);
    } else {
      hipLaunchKernelGGL(backtrace20_kernel, dim3(1), dim3(1), 0, 0, d_bp20, pin_state, 0, step_bits, d_states);
    }
    err = hipMemcpy(best_states.data(), d_states, static_cast<size_t>(n_steps) * sizeof(uint32_t),
                    hipMemcpyDeviceToHost);
    if (err != hipSuccess) break;

    // Optional tail-biting seam refinement passes (e.g. refine=[64, 32, 96] for pair codebooks).
    if (pair && refine_steps && n_refine > 0) {
      for (int ri = 0; ri < n_refine && err == hipSuccess; ++ri) {
        const int r = refine_steps[ri];
        if (r <= 0 || r >= 128) continue;
        const int cut_pin = static_cast<int>(best_states[static_cast<size_t>((r + 127) & 127)]);
        hipLaunchKernelGGL(init_cost_pinned_kernel, dim3(grid_states), dim3(threads), 0, 0, d_cost_a, n_states,
                           cut_pin);
        cur_in = d_cost_a;
        cur_out = d_cost_b;
        for (int t = 0; t < 128; ++t) {
          const int step = (r + t) & 127;
          hipLaunchKernelGGL(viterbi_step20_kernel, dim3(grid_states), dim3(threads), 0, 0, cur_in, cur_out,
                             d_bp20 + static_cast<size_t>(t) * 1048576u, codebook, stream_target[2 * step],
                             stream_target[2 * step + 1], step_bits);
          std::swap(cur_in, cur_out);
        }
        float cand_err = INF_COST;
        err = hipMemcpy(&cand_err, cur_in + cut_pin, sizeof(float), hipMemcpyDeviceToHost);
        if (err == hipSuccess && cand_err < best_err) {
          hipLaunchKernelGGL(backtrace20_kernel, dim3(1), dim3(1), 0, 0, d_bp20, cut_pin, r, step_bits, d_states);
          err = hipMemcpy(cand_states.data(), d_states, 128u * sizeof(uint32_t), hipMemcpyDeviceToHost);
          if (err == hipSuccess) {
            best_states.swap(cand_states);
            best_err = cand_err;
          }
        }
      }
    }

    pack_stream_bits_host(best_states, n_steps, step_bits, k2, out_codes + static_cast<int64_t>(tile) * (8 * k2));
    if (out_decoded || out_mse) {
      double sq_err = 0.0;
      float *dst = out_decoded ? (out_decoded + static_cast<int64_t>(tile) * 256) : nullptr;
      if (!pair) {
        for (int i = 0; i < 256; ++i) {
          const float v = exlr8::codebook_eval_single(best_states[static_cast<size_t>(i)], codebook);
          const double d = static_cast<double>(v) - static_cast<double>(stream_target[i]);
          sq_err += d * d;
          if (dst) dst[exlr8::tile_perm_index(i)] = v;
        }
      } else {
        for (int p = 0; p < 128; ++p) {
          float v0 = 0.0f, v1 = 0.0f;
          exlr8::codebook_eval_pair(best_states[static_cast<size_t>(p)], codebook, v0, v1);
          const double d0 = static_cast<double>(v0) - static_cast<double>(stream_target[2 * p]);
          const double d1 = static_cast<double>(v1) - static_cast<double>(stream_target[2 * p + 1]);
          sq_err += d0 * d0 + d1 * d1;
          if (dst) {
            dst[exlr8::tile_perm_index(2 * p)] = v0;
            dst[exlr8::tile_perm_index(2 * p + 1)] = v1;
          }
        }
      }
      if (out_mse) out_mse[tile] = static_cast<float>(sq_err);
    }
  }

  if (d_bp20) (void)hipFree(d_bp20);
  if (d_bp16) (void)hipFree(d_bp16);
  if (d_lut) (void)hipFree(d_lut);
  if (d_states) (void)hipFree(d_states);
  if (d_argmin) (void)hipFree(d_argmin);
  if (d_bidxs) (void)hipFree(d_bidxs);
  if (d_bvals) (void)hipFree(d_bvals);
  if (d_cost_b) (void)hipFree(d_cost_b);
  if (d_cost_a) (void)hipFree(d_cost_a);
  return (err == hipSuccess) ? 0 : -static_cast<int32_t>(err);
}

int32_t exlr8_enc_cholesky_ldlq_factor(const float *h_in, int32_t dim, float sigma_init, float *out_l_tilde,
                                       float *out_sigma_used) {
  if (!h_in || !out_l_tilde || dim <= 0 || (dim % 16) != 0) return -1;

  // FP32/FP64 trace accumulation for Cholesky damping (keep f32/f64 precision).
  double diag_sum = 0.0;
  for (int i = 0; i < dim; ++i) {
    diag_sum += static_cast<double>(h_in[static_cast<size_t>(i) * dim + i]);
  }
  const float diag_mean = static_cast<float>(diag_sum / static_cast<double>(dim));
  if (!(diag_mean > 0.0f) || !std::isfinite(diag_mean)) {
    std::memset(out_l_tilde, 0, static_cast<size_t>(dim) * dim * sizeof(float));
    for (int i = 0; i < dim; ++i) out_l_tilde[static_cast<size_t>(i) * dim + i] = 1.0f;
    if (out_sigma_used) *out_sigma_used = 0.0f;
    return 0;
  }

  hipblasHandle_t blas = nullptr;
  hipsolverHandle_t solver = nullptr;
  EXLR8_BLAS_CHECK(hipblasCreate(&blas));
  hipsolverStatus_t sst = hipsolverCreate(&solver);
  if (sst != HIPSOLVER_STATUS_SUCCESS) {
    (void)hipblasDestroy(blas);
    return -2000 - static_cast<int32_t>(sst);
  }

  const size_t mat_bytes = static_cast<size_t>(dim) * static_cast<size_t>(dim) * sizeof(float);
  float *d_H = nullptr;
  float *d_work = nullptr;
  int *d_info = nullptr;
  int lwork = 0;
  int32_t rc = 0;

  if (hipMalloc(&d_H, mat_bytes) != hipSuccess || hipMalloc(&d_info, sizeof(int)) != hipSuccess) {
    rc = -2;
  } else if (hipsolverSpotrf_bufferSize(solver, HIPSOLVER_FILL_MODE_UPPER, dim, d_H, dim, &lwork) !=
             HIPSOLVER_STATUS_SUCCESS) {
    rc = -2001;
  } else if (lwork > 0 && hipMalloc(&d_work, static_cast<size_t>(lwork) * sizeof(float)) != hipSuccess) {
    rc = -3;
  }

  float sigma = (sigma_init >= 0.0f) ? sigma_init : 0.025f;
  bool factored = false;
  for (int attempt = 0; rc == 0 && attempt < 8; ++attempt) {
    if (hipMemcpy(d_H, h_in, mat_bytes, hipMemcpyHostToDevice) != hipSuccess) {
      rc = -4;
      break;
    }
    const float damp = sigma * diag_mean;
    if (damp > 0.0f) {
      hipLaunchKernelGGL(add_diag_kernel, dim3((dim + 255) / 256), dim3(256), 0, 0, d_H, dim, damp);
    }
    // Symmetric H viewed in column-major: potrf(UPPER) computes U_cm so
    // L_rm = U_cm^T is row-major lower-triangular with H = L_rm * L_rm^T.
    if (hipsolverSpotrf(solver, HIPSOLVER_FILL_MODE_UPPER, dim, d_H, dim, d_work, lwork, d_info) !=
        HIPSOLVER_STATUS_SUCCESS) {
      rc = -2002;
      break;
    }
    int host_info = 0;
    if (hipMemcpy(&host_info, d_info, sizeof(int), hipMemcpyDeviceToHost) != hipSuccess) {
      rc = -5;
      break;
    }
    if (host_info == 0) {
      factored = true;
      break;
    }
    sigma = (sigma <= 0.0f) ? 1e-4f : sigma * 2.0f;
  }

  if (rc == 0 && !factored) {
    rc = -2003;
  }

  if (rc == 0) {
    const int total = dim * dim;
    hipLaunchKernelGGL(zero_strict_upper_rm_kernel, dim3((total + 255) / 256), dim3(256), 0, 0, d_H, dim);
    const int n_blocks = dim / 16;
    const float one = 1.0f;
    for (int k = 0; k < n_blocks - 1; ++k) {
      const int col0 = 16 * k;
      const int rem_rows = dim - (col0 + 16);
      hipblasStatus_t st = hipblasStrsm(
          blas, HIPBLAS_SIDE_LEFT, HIPBLAS_FILL_MODE_UPPER, HIPBLAS_OP_N, HIPBLAS_DIAG_NON_UNIT, 16, rem_rows, &one,
          d_H + static_cast<size_t>(col0) * dim + col0, dim, d_H + static_cast<size_t>(col0 + 16) * dim + col0, dim);
      if (st != HIPBLAS_STATUS_SUCCESS) {
        rc = -1000 - static_cast<int32_t>(st);
        break;
      }
    }
    if (rc == 0) {
      hipLaunchKernelGGL(set_diag_blocks_identity_kernel, dim3(n_blocks), dim3(256), 0, 0, d_H, dim);
      if (hipMemcpy(out_l_tilde, d_H, mat_bytes, hipMemcpyDeviceToHost) != hipSuccess) rc = -6;
    }
  }

  if (rc == 0 && out_sigma_used) *out_sigma_used = sigma;
  if (d_work) (void)hipFree(d_work);
  if (d_info) (void)hipFree(d_info);
  if (d_H) (void)hipFree(d_H);
  (void)hipsolverDestroy(solver);
  (void)hipblasDestroy(blas);
  return rc;
}

int32_t exlr8_enc_ldlq_quantize(const float *t_orig, const float *l_tilde, int32_t k_in, int32_t n_out,
                                int32_t k2, int32_t codebook, const int32_t *refine_steps, int32_t n_refine,
                                int32_t beam_width, int16_t *out_codes, float *out_t_hat) {
  if (!t_orig || !out_codes || !out_t_hat || k_in <= 0 || n_out <= 0 || (k_in % 16) != 0 || (n_out % 16) != 0 ||
      !exlr8::width_valid(k2, codebook)) {
    return -1;
  }

  const int n_row_blocks = k_in / 16;
  const int n_col_blocks = n_out / 16;
  const int words_per_tile = 8 * k2;

  hipblasHandle_t blas = nullptr;
  float *d_t_eff = nullptr;
  float *d_l_tilde = nullptr;
  float *d_delta = nullptr;

  std::vector<float> h_t_eff(t_orig, t_orig + static_cast<size_t>(k_in) * n_out);
  std::vector<float> block_tiles(static_cast<size_t>(n_col_blocks) * 256u);
  std::vector<float> decoded_tiles(static_cast<size_t>(n_col_blocks) * 256u);
  std::vector<float> delta_block(static_cast<size_t>(16) * n_out);

  int32_t rc = 0;
  if (l_tilde != nullptr) {
    EXLR8_BLAS_CHECK(hipblasCreate(&blas));
    if (hipMalloc(&d_t_eff, h_t_eff.size() * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_l_tilde, static_cast<size_t>(k_in) * k_in * sizeof(float)) != hipSuccess ||
        hipMalloc(&d_delta, delta_block.size() * sizeof(float)) != hipSuccess) {
      rc = -2;
    } else if (hipMemcpy(d_t_eff, h_t_eff.data(), h_t_eff.size() * sizeof(float), hipMemcpyHostToDevice) !=
                   hipSuccess ||
               hipMemcpy(d_l_tilde, l_tilde, static_cast<size_t>(k_in) * k_in * sizeof(float),
                         hipMemcpyHostToDevice) != hipSuccess) {
      rc = -3;
    }
  }

  // Walk input 16-row blocks backwards from last block to first (LDLQ).
  for (int blk = n_row_blocks - 1; rc == 0 && blk >= 0; --blk) {
    const int row0 = 16 * blk;
    if (l_tilde != nullptr) {
      if (hipMemcpy(h_t_eff.data() + static_cast<size_t>(row0) * n_out,
                    d_t_eff + static_cast<size_t>(row0) * n_out,
                    static_cast<size_t>(16) * n_out * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        rc = -4;
        break;
      }
    }

    // Gather n_col_blocks 16x16 tiles from row block `blk`.
    for (int cblk = 0; cblk < n_col_blocks; ++cblk) {
      const int col0 = 16 * cblk;
      float *dst = block_tiles.data() + static_cast<size_t>(cblk) * 256u;
      for (int r = 0; r < 16; ++r) {
        std::memcpy(dst + r * 16, h_t_eff.data() + static_cast<size_t>(row0 + r) * n_out + col0, 16 * sizeof(float));
      }
    }

    int16_t *dst_codes = out_codes + static_cast<size_t>(blk) * n_col_blocks * words_per_tile;
    rc = exlr8_enc_encode_tiles(block_tiles.data(), n_col_blocks, k2, codebook, refine_steps, n_refine, beam_width,
                                dst_codes, decoded_tiles.data(), nullptr);
    if (rc != 0) break;

    // Scatter decoded tiles into out_t_hat and compute Delta_blk = T_orig[blk] - T_hat[blk].
    for (int cblk = 0; cblk < n_col_blocks; ++cblk) {
      const int col0 = 16 * cblk;
      const float *src = decoded_tiles.data() + static_cast<size_t>(cblk) * 256u;
      for (int r = 0; r < 16; ++r) {
        float *hat_row = out_t_hat + static_cast<size_t>(row0 + r) * n_out + col0;
        const float *orig_row = t_orig + static_cast<size_t>(row0 + r) * n_out + col0;
        float *delta_row = delta_block.data() + static_cast<size_t>(r) * n_out + col0;
        for (int c = 0; c < 16; ++c) {
          hat_row[c] = src[r * 16 + c];
          delta_row[c] = orig_row[c] - hat_row[c];
        }
      }
    }

    // Feed back committed block error to remaining rows [0..row0) via hipBLAS Sgemm:
    // T_eff[0:row0, :] += L_tilde[row0:row0+16, 0:row0]^T @ Delta_blk.
    if (l_tilde != nullptr && row0 > 0) {
      if (hipMemcpy(d_delta, delta_block.data(), delta_block.size() * sizeof(float), hipMemcpyHostToDevice) !=
          hipSuccess) {
        rc = -5;
        break;
      }
      const float one = 1.0f;
      hipblasStatus_t st = hipblasSgemm(blas, HIPBLAS_OP_N, HIPBLAS_OP_T, n_out, row0, 16, &one, d_delta, n_out,
                                        d_l_tilde + static_cast<size_t>(row0) * k_in, k_in, &one, d_t_eff, n_out);
      if (st != HIPBLAS_STATUS_SUCCESS) {
        rc = -1000 - static_cast<int32_t>(st);
        break;
      }
    }
  }

  if (d_delta) (void)hipFree(d_delta);
  if (d_l_tilde) (void)hipFree(d_l_tilde);
  if (d_t_eff) (void)hipFree(d_t_eff);
  if (blas) (void)hipblasDestroy(blas);
  return rc;
}

}  // extern "C"
