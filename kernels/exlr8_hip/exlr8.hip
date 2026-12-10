// AMD ROCm / HIP exlr8 trellis decode, matvec, and Hadamard-128 kernels.
//
// Written from FORMAT.md ("Tiles", "Decode", "Codebook") to match
// kernels/exlr8_cuda/exlr8.cu bit for bit on both wave32 (RDNA4 gfx1201,
// RDNA3 gfx1100) and wave64 (CDNA gfx942, gfx90a) architectures.
//
// Dual-licensed under MIT or Apache-2.0, at your option.
#include <ATen/hip/HIPContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <torch/all.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>

#include "exlr8_enc_common.h"

namespace {

// Number of logical 32-lane EXLR8 groups per block in decode and matvec.
// 4 logical 32-lane groups = 128 threads = 4 wave32s on RDNA4 (gfx1201) or
// 2 wave64s on CDNA (gfx942/gfx90a).
constexpr int SUBWARPS = 4;
constexpr int MAX_M = 8;

template <int K2, int CB>
constexpr bool valid() {
  constexpr bool pair = (CB & 3) >= 2;
  constexpr bool f16 = (CB & exlr8::CB_F16) != 0;
  return K2 >= 1 && K2 <= (f16 ? 12 : 10) && (pair || K2 % 2 == 0);
}

// Decode the 8 weights owned by logical lane (0..31) of one 16x16 tile.
template <int K2, int CB>
__device__ __forceinline__ void decode_lane(const uint32_t *__restrict__ tile, int lane, float (&v)[8]) {
  constexpr bool PAIR = (CB & 3) >= 2;
  constexpr int NW = 4 * K2;                // uint32 words per tile (32*K bytes)
  constexpr int TOTAL = 32 * NW;            // stream bits (256*K)
  constexpr int WIDTH = PAIR ? 20 : 16;     // state bits
  constexpr int STEP = PAIR ? K2 : K2 / 2;  // new bits per state
  constexpr int NS = PAIR ? 4 : 8;          // states per lane
  static_assert(31 + STEP * (NS - 1) + WIDTH <= 96, "a lane's states must fit three words");

  int first = (STEP * (NS * lane + 1) - WIDTH) % TOTAL;
  if (first < 0) first += TOTAL;
  const int a = first >> 5;
  const int b0 = first & 31;
  const uint32_t w0 = tile[a];
  const uint32_t w1 = tile[(a + 1) % NW];
  const uint32_t w2 = tile[(a + 2) % NW];

#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int o = b0 + STEP * q;
    const uint32_t hi = o < 32 ? w0 : (o < 64 ? w1 : w2);
    const uint32_t lo = o < 32 ? w1 : (o < 64 ? w2 : 0u);
    const uint32_t state = exlr8::funnelshift_l_u32(lo, hi, o & 31) >> (32 - WIDTH);
    if constexpr (!PAIR) {
      v[q] = exlr8::codebook_eval_single(state, CB);
    } else {
      exlr8::codebook_eval_pair(state, CB, v[2 * q], v[2 * q + 1]);
    }
  }
}

// out[16 k16 + row][16 c16 + col] = T, one logical 32-lane group per tile.
template <int K2, int CB>
__global__ void decode_kernel(float *__restrict__ out, const uint32_t *__restrict__ codes, int64_t tiles, int n16) {
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * SUBWARPS + (threadIdx.x >> 5);
  if (tile >= tiles) return;
  const int lane = threadIdx.x & 31;
  float v[8];
  decode_lane<K2, CB>(codes + tile * (4 * K2), lane, v);
  const int64_t k16 = tile / n16;
  const int64_t c16 = tile % n16;
  const int64_t cols = 16 * static_cast<int64_t>(n16);
  const int r0 = 2 * (lane & 3);
  const int c0 = lane >> 2;
  float *base = out + (16 * k16 + r0) * cols + 16 * c16 + c0;
  const int rows[4] = {0, 1, 8, 9};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    base[rows[i] * cols] = v[i];
    base[rows[i] * cols + 8] = v[4 + i];
  }
}

// y[m][col] += sum_row x[m][row] * T[row][col], for M <= MAX_M.
// Safe across both wave32 (gfx1201) and wave64 (gfx942/gfx90a) via warpSize-guarded sub-warp shuffles.
template <int K2, int CB>
__global__ void matvec_kernel(float *__restrict__ y, const float *__restrict__ x, const uint32_t *__restrict__ codes,
                              int M, int k16n, int n16, int kchunk) {
  const int c16 = blockIdx.x;
  const int kbeg = blockIdx.y * kchunk;
  const int kend = min(kbeg + kchunk, k16n);
  const int subwarp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r0 = 2 * (lane & 3);
  const int c0 = lane >> 2;
  const int64_t in = 16 * static_cast<int64_t>(k16n);
  const int64_t out = 16 * static_cast<int64_t>(n16);

  float acc[MAX_M][2];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m][0] = acc[m][1] = 0.0f;

  for (int k = kbeg + subwarp; k < kend; k += SUBWARPS) {
    float v[8];
    decode_lane<K2, CB>(codes + (static_cast<int64_t>(k) * n16 + c16) * (4 * K2), lane, v);
    const float *xr = x + 16 * static_cast<int64_t>(k) + r0;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const float *xm = xr + m * in;
        const float x0 = xm[0], x1 = xm[1], x8 = xm[8], x9 = xm[9];
        acc[m][0] += x0 * v[0] + x1 * v[1] + x8 * v[2] + x9 * v[3];
        acc[m][1] += x0 * v[4] + x1 * v[5] + x8 * v[6] + x9 * v[7];
      }
    }
  }

  // The four lanes of one column pair differ in their low two bits (width 4 <= 32 <= warpSize).
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[m][j] += exlr8::wave_shfl_xor_sub32(acc[m][j], 1);
      acc[m][j] += exlr8::wave_shfl_xor_sub32(acc[m][j], 2);
    }
  }

  __shared__ float red[SUBWARPS][MAX_M][16];
  if ((lane & 3) == 0) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      red[subwarp][m][c0] = acc[m][0];
      red[subwarp][m][c0 + 8] = acc[m][1];
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * 16; i += blockDim.x) {
    const int m = i / 16;
    const int c = i % 16;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < SUBWARPS; ++w) s += red[w][m][c];
    atomicAdd(y + m * out + 16 * c16 + c, s);
  }
}

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(__hip_bfloat16 v) { return __bfloat162float(v); }

// out = H128(x * pre) * post on each 128-element block of the last dimension.
// One logical 32-lane group per 128-element block (lane l holds elements 4l..4l+3).
// On wave64 (CDNA), all 32 lanes in a half-wave share the same block index `b`
// and wave_shfl_xor_sub32 restricts XOR exchange to that 32-lane segment.
template <typename T>
__global__ void had128_kernel(float *__restrict__ out, const T *__restrict__ x, const float *__restrict__ pre,
                              const float *__restrict__ post, int64_t blocks, int64_t n) {
  const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (b >= blocks) return;
  const int lane = threadIdx.x & 31;
  const int64_t e0 = b * 128 + 4 * lane;
  const int64_t col = e0 % n;
  float v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = to_float(x[e0 + i]) * (pre ? pre[col + i] : 1.0f);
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

template <int V>
using ic = std::integral_constant<int, V>;

template <int CB, typename Fn>
void dispatch_k2(int64_t k2, Fn &&fn) {
#define EXLR8_K2(N)                                            \
  case N:                                                      \
    if constexpr (valid<N, CB>()) return fn(ic<N>{}, ic<CB>{}); \
    break;
  switch (k2) {
    EXLR8_K2(1) EXLR8_K2(2) EXLR8_K2(3) EXLR8_K2(4) EXLR8_K2(5) EXLR8_K2(6)
    EXLR8_K2(7) EXLR8_K2(8) EXLR8_K2(9) EXLR8_K2(10) EXLR8_K2(11) EXLR8_K2(12)
    default: break;
  }
#undef EXLR8_K2
  TORCH_CHECK(false, "exlr8: codebook ", CB, " has no width K", k2 / 2.0);
}

template <typename Fn>
void dispatch(int64_t k2, int64_t cb, Fn &&fn) {
  switch (cb) {
    case 0: return dispatch_k2<0>(k2, fn);
    case 1: return dispatch_k2<1>(k2, fn);
    case 2: return dispatch_k2<2>(k2, fn);
    case 3: return dispatch_k2<3>(k2, fn);
    case 4: return dispatch_k2<4>(k2, fn);
    case 5: return dispatch_k2<5>(k2, fn);
    case 6: return dispatch_k2<6>(k2, fn);
    case 7: return dispatch_k2<7>(k2, fn);
    default: TORCH_CHECK(false, "exlr8: unknown codebook id ", cb);
  }
}

void check_codes(torch::Tensor const &codes, int64_t k2) {
  TORCH_CHECK(codes.is_cuda() && codes.is_contiguous(), "exlr8: codes must be a contiguous GPU tensor");
  TORCH_CHECK(codes.scalar_type() == at::ScalarType::Byte, "exlr8: codes must be uint8");
  TORCH_CHECK(codes.dim() == 3 && codes.size(2) == 16 * k2, "exlr8: codes must be [k16, c16, 32K bytes]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(codes.data_ptr()) % 4 == 0, "exlr8: codes must be 4-byte aligned");
}

}  // namespace

void decode(torch::Tensor &out, torch::Tensor const &codes, int64_t k2, int64_t codebook) {
  check_codes(codes, k2);
  const int64_t k16 = codes.size(0), n16 = codes.size(1), tiles = k16 * n16;
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::ScalarType::Float,
              "exlr8: out must be a contiguous float32 GPU tensor");
  TORCH_CHECK(out.device() == codes.device(), "exlr8: out and codes must reside on the same GPU device");
  TORCH_CHECK(out.numel() == tiles * 256 && out.size(-1) == 16 * n16, "exlr8: out must be [16 k16, 16 c16]");
  if (tiles == 0) return;
  const c10::OptionalDeviceGuard guard(device_of(codes));
  const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  const auto *c = reinterpret_cast<const uint32_t *>(codes.data_ptr());
  const unsigned grid = static_cast<unsigned>((tiles + SUBWARPS - 1) / SUBWARPS);
  dispatch(k2, codebook, [&](auto k2c, auto cbc) {
    hipLaunchKernelGGL((decode_kernel<decltype(k2c)::value, decltype(cbc)::value>), dim3(grid), dim3(32 * SUBWARPS), 0,
                       stream, out.data_ptr<float>(), c, tiles, static_cast<int>(n16));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void matvec(torch::Tensor &out, torch::Tensor const &x, torch::Tensor const &codes, int64_t k2, int64_t codebook) {
  check_codes(codes, k2);
  const int64_t k16 = codes.size(0), n16 = codes.size(1);
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::ScalarType::Float && x.dim() == 2,
              "exlr8: x must be a contiguous float32 GPU matrix");
  TORCH_CHECK(x.device() == codes.device(), "exlr8: x and codes must reside on the same GPU device");
  TORCH_CHECK(x.size(1) == 16 * k16, "exlr8: x has ", x.size(1), " columns, codes expect ", 16 * k16);
  const int64_t M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= MAX_M, "exlr8: matvec takes 1 to ", MAX_M, " rows, got ", M);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::ScalarType::Float &&
                  out.dim() == 2 && out.size(0) == M && out.size(1) == 16 * n16,
              "exlr8: out must be a contiguous float32 [M, 16 c16] GPU tensor");
  TORCH_CHECK(out.device() == codes.device(), "exlr8: out and codes must reside on the same GPU device");
  const c10::OptionalDeviceGuard guard(device_of(codes));
  out.zero_();
  if (k16 == 0 || n16 == 0) return;
  const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  const int cus = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int64_t splits = (16 * cus + n16 - 1) / n16;
  splits = std::max<int64_t>(1, std::min<int64_t>(splits, (k16 + SUBWARPS - 1) / SUBWARPS));
  const int kchunk = static_cast<int>((k16 + splits - 1) / splits);
  splits = (k16 + kchunk - 1) / kchunk;
  const dim3 grid(static_cast<unsigned>(n16), static_cast<unsigned>(splits));
  const auto *c = reinterpret_cast<const uint32_t *>(codes.data_ptr());
  dispatch(k2, codebook, [&](auto k2c, auto cbc) {
    hipLaunchKernelGGL((matvec_kernel<decltype(k2c)::value, decltype(cbc)::value>), grid, dim3(32 * SUBWARPS), 0,
                       stream, out.data_ptr<float>(), x.data_ptr<float>(), c, static_cast<int>(M),
                       static_cast<int>(k16), static_cast<int>(n16), kchunk);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void had128(torch::Tensor &out, torch::Tensor const &x, std::optional<torch::Tensor> const &pre,
            std::optional<torch::Tensor> const &post) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() >= 1, "exlr8: x must be a contiguous GPU tensor");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::ScalarType::Float &&
                  out.sizes() == x.sizes(),
              "exlr8: out must be a contiguous float32 GPU tensor shaped like x");
  TORCH_CHECK(out.device() == x.device(), "exlr8: out and x must reside on the same GPU device");
  const int64_t n = x.size(-1);
  TORCH_CHECK(n % 128 == 0, "exlr8: the last dimension must be a multiple of 128, got ", n);
  for (auto const *s : {&pre, &post}) {
    if (s->has_value()) {
      TORCH_CHECK((*s)->is_cuda() && (*s)->is_contiguous() && (*s)->scalar_type() == at::ScalarType::Float &&
                      (*s)->numel() == n,
                  "exlr8: scales must be contiguous float32 GPU vectors of length ", n);
      TORCH_CHECK((*s)->device() == x.device(), "exlr8: scales must reside on the same GPU device as x");
    }
  }
  const int64_t blocks = x.numel() / 128;
  if (blocks == 0) return;
  const c10::OptionalDeviceGuard guard(device_of(x));
  const hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
  const float *p = pre.has_value() ? pre->data_ptr<float>() : nullptr;
  const float *q = post.has_value() ? post->data_ptr<float>() : nullptr;
  const unsigned grid = static_cast<unsigned>((blocks + 7) / 8);
  switch (x.scalar_type()) {
    case at::ScalarType::Float:
      hipLaunchKernelGGL((had128_kernel<float>), dim3(grid), dim3(256), 0, stream, out.data_ptr<float>(),
                         x.data_ptr<float>(), p, q, blocks, n);
      break;
    case at::ScalarType::Half:
      hipLaunchKernelGGL((had128_kernel<__half>), dim3(grid), dim3(256), 0, stream, out.data_ptr<float>(),
                         reinterpret_cast<const __half *>(x.data_ptr()), p, q, blocks, n);
      break;
    case at::ScalarType::BFloat16:
      hipLaunchKernelGGL((had128_kernel<__hip_bfloat16>), dim3(grid), dim3(256), 0, stream, out.data_ptr<float>(),
                         reinterpret_cast<const __hip_bfloat16 *>(x.data_ptr()), p, q, blocks, n);
      break;
    default:
      TORCH_CHECK(false, "exlr8: had128 takes float32, float16 or bfloat16, got ", x.scalar_type());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
