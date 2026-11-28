// exlr8 trellis decode kernels, written from FORMAT.md ("Tiles", "Decode", "Codebook").
//
// A coded matrix is a grid of 16 x 16 tiles: codes[k16][c16][32K bytes], rows (k16) on the input side, columns
// (c16) on the output side. Each tile is a ring of 256K stream bits: little-endian uint32 words read MSB first
// (FORMAT.md's "int16 words in pairs, the two words of each pair swapped").
//
// Lane t of a warp owns stream positions 8t..8t+7. Those land on rows r0, r0+1, r0+8, r0+9 (r0 = 2(t mod 4)) of
// columns c0 and c0+8 (c0 = t / 4), FORMAT.md's placement rule.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <optional>
#include <type_traits>

namespace {

// Codebook ids: the low two bits pick the hash, bit 2 the unrounded (-f16) form.
constexpr int CB_MCG = 0, CB_MUL1 = 1, CB_PMCGX = 2, CB_PMUL1X = 3, CB_F16 = 4;

constexpr uint32_t MCG = 0xCBAC1FEDu, MCG2 = 0xBCA14C51u, MUL1 = 0x83DCD12Du;
constexpr uint32_t PMUL1X_1 = 0x13755EC1u, PMUL1X_2 = 0xF8D9B559u;
constexpr float C_MUL1 = 0.00676727294921875f;  // fp16 0x1EEE

constexpr int WARPS = 4;  // warps per block in decode and matvec
constexpr int MAX_M = 8;  // rows of x per matvec call

__device__ __forceinline__ uint32_t mcg_mask(uint32_t x) { return (x & 0x8FFF8FFFu) ^ 0x3B603B60u; }

__device__ __forceinline__ __half h16(uint32_t bits) { return __ushort_as_half(static_cast<unsigned short>(bits)); }

// E4M3, round to nearest even, saturating to +-448, read back as fp32.
__device__ __forceinline__ float round_e4m3(__half v) {
  __nv_fp8_storage_t q = __nv_cvt_halfraw_to_fp8(static_cast<__half_raw>(v), __NV_SATFINITE, __NV_E4M3);
  return __half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)));
}

__device__ __forceinline__ float hash_value(__half v, bool f16) { return f16 ? __half2float(v) : round_e4m3(v); }

// mul1 and pmul1x: fp16(1024 + s) * c + d rounded once, then E4M3; the -f16 form is exactly (s - 510) * c.
__device__ __forceinline__ float byte_sum_value(uint32_t s, bool f16) {
  if (f16) return static_cast<float>(static_cast<int>(s) - 510) * C_MUL1;
  __half v = __hfma(__float2half_rn(1024.0f + static_cast<float>(s)), h16(0x1EEE), h16(0xC931));
  return round_e4m3(v);
}

__device__ __forceinline__ uint32_t bytes(uint32_t x, uint32_t b0, uint32_t b1) {
  return ((x >> (8 * b0)) & 0xFF) + ((x >> (8 * b1)) & 0xFF);
}

template <int K2, int CB>
constexpr bool valid() {
  constexpr bool pair = (CB & 3) >= 2, f16 = (CB & CB_F16) != 0;
  return K2 >= 1 && K2 <= (f16 ? 12 : 10) && (pair || K2 % 2 == 0);
}

// The 8 weights of one lane of one tile, in stream order 8t..8t+7.
template <int K2, int CB>
__device__ __forceinline__ void decode_lane(const uint32_t *__restrict__ tile, int lane, float (&v)[8]) {
  constexpr bool PAIR = (CB & 3) >= 2, F16 = (CB & CB_F16) != 0;
  constexpr int NW = 4 * K2;              // words per tile (32K bytes)
  constexpr int TOTAL = 32 * NW;          // stream bits (256K)
  constexpr int WIDTH = PAIR ? 20 : 16;   // state bits
  constexpr int STEP = PAIR ? K2 : K2 / 2;  // new bits per state
  constexpr int NS = PAIR ? 4 : 8;        // states per lane
  static_assert(31 + STEP * (NS - 1) + WIDTH <= 96, "a lane's states must fit three words");

  // first bit of the lane's first state, as a ring position
  int first = (STEP * (NS * lane + 1) - WIDTH) % TOTAL;
  if (first < 0) first += TOTAL;
  const int a = first >> 5, b0 = first & 31;
  const uint32_t w0 = __ldg(tile + a), w1 = __ldg(tile + (a + 1) % NW), w2 = __ldg(tile + (a + 2) % NW);

#pragma unroll
  for (int q = 0; q < NS; ++q) {
    const int o = b0 + STEP * q;
    const uint32_t hi = o < 32 ? w0 : (o < 64 ? w1 : w2);
    const uint32_t lo = o < 32 ? w1 : (o < 64 ? w2 : 0u);
    const uint32_t state = __funnelshift_l(lo, hi, o & 31) >> (32 - WIDTH);
    if constexpr ((CB & 3) == CB_MCG) {
      const uint32_t x = mcg_mask(state * MCG);
      v[q] = hash_value(__hadd(h16(x & 0xFFFF), h16(x >> 16)), F16);
    } else if constexpr ((CB & 3) == CB_MUL1) {
      v[q] = byte_sum_value(__dp4a(state * MUL1, 0x01010101u, 0u), F16);
    } else if constexpr ((CB & 3) == CB_PMCGX) {
      const uint32_t x1 = mcg_mask(state * MCG), x2 = mcg_mask(state * MCG2);
      v[2 * q] = hash_value(__hadd(h16(x1 & 0xFFFF), h16(x2 >> 16)), F16);
      v[2 * q + 1] = hash_value(__hadd(h16(x1 >> 16), h16(x2 & 0xFFFF)), F16);
    } else {
      static_assert((CB & 3) == CB_PMUL1X);
      const uint32_t x1 = state * PMUL1X_1, x2 = state * PMUL1X_2;
      v[2 * q] = byte_sum_value(bytes(x1, 0, 1) + bytes(x2, 2, 3), F16);
      v[2 * q + 1] = byte_sum_value(bytes(x1, 2, 3) + bytes(x2, 0, 1), F16);
    }
  }
}

// out[16 k16 + row][16 c16 + col] = T, one warp per tile.
template <int K2, int CB>
__global__ void decode_kernel(float *__restrict__ out, const uint32_t *__restrict__ codes, int64_t tiles, int n16) {
  const int64_t tile = static_cast<int64_t>(blockIdx.x) * WARPS + (threadIdx.x >> 5);
  if (tile >= tiles) return;
  const int lane = threadIdx.x & 31;
  float v[8];
  decode_lane<K2, CB>(codes + tile * (4 * K2), lane, v);
  const int64_t k16 = tile / n16, c16 = tile % n16, cols = 16 * static_cast<int64_t>(n16);
  const int r0 = 2 * (lane & 3), c0 = lane >> 2;
  float *base = out + (16 * k16 + r0) * cols + 16 * c16 + c0;
  const int rows[4] = {0, 1, 8, 9};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    base[rows[i] * cols] = v[i];
    base[rows[i] * cols + 8] = v[4 + i];
  }
}

// y[m][col] += sum over rows of x[m][row] * T[row][col], for M <= MAX_M rows of x. Block (c16, split): one column
// of tiles, a range of k16; y must start at zero.
template <int K2, int CB>
__global__ void matvec_kernel(float *__restrict__ y, const float *__restrict__ x, const uint32_t *__restrict__ codes,
                              int M, int k16n, int n16, int kchunk) {
  const int c16 = blockIdx.x, kbeg = blockIdx.y * kchunk, kend = min(kbeg + kchunk, k16n);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = 2 * (lane & 3), c0 = lane >> 2;
  const int64_t in = 16 * static_cast<int64_t>(k16n), out = 16 * static_cast<int64_t>(n16);

  float acc[MAX_M][2];
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) acc[m][0] = acc[m][1] = 0.0f;

  for (int k = kbeg + warp; k < kend; k += WARPS) {
    float v[8];
    decode_lane<K2, CB>(codes + (static_cast<int64_t>(k) * n16 + c16) * (4 * K2), lane, v);
    const float *xr = x + 16 * static_cast<int64_t>(k) + r0;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      if (m < M) {
        const float *xm = xr + m * in;
        const float x0 = __ldg(xm), x1 = __ldg(xm + 1), x8 = __ldg(xm + 8), x9 = __ldg(xm + 9);
        acc[m][0] += x0 * v[0] + x1 * v[1] + x8 * v[2] + x9 * v[3];
        acc[m][1] += x0 * v[4] + x1 * v[5] + x8 * v[6] + x9 * v[7];
      }
    }
  }

  // the four lanes of one column pair differ in their low two bits
#pragma unroll
  for (int m = 0; m < MAX_M; ++m) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[m][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[m][j], 1);
      acc[m][j] += __shfl_xor_sync(0xFFFFFFFFu, acc[m][j], 2);
    }
  }
  __shared__ float red[WARPS][MAX_M][16];
  if ((lane & 3) == 0) {
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
      red[warp][m][c0] = acc[m][0];
      red[warp][m][c0 + 8] = acc[m][1];
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < M * 16; i += blockDim.x) {
    const int m = i / 16, c = i % 16;
    float s = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) s += red[w][m][c];
    atomicAdd(y + m * out + 16 * c16 + c, s);
  }
}

// torch builds with the half and bfloat16 conversion operators disabled
__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float to_float(__nv_bfloat16 v) { return __bfloat162float(v); }

// out = H128(x * pre) * post on each 128-element block of the last dimension (Sylvester order, scaled 1/sqrt(128)).
// One warp per block; lane l holds elements 4l..4l+3.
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
  // strides 1 and 2 inside the lane
  float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
  v[0] = a0 + a2, v[1] = a1 + a3, v[2] = a0 - a2, v[3] = a1 - a3;
  // strides 4..64 across lanes: the element with the stride bit set keeps lower - upper
#pragma unroll
  for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float p = __shfl_xor_sync(0xFFFFFFFFu, v[i], h);
      v[i] = (lane & h) ? p - v[i] : v[i] + p;
    }
  }
  constexpr float S = 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
  for (int i = 0; i < 4; ++i) out[e0 + i] = v[i] * S * (post ? post[col + i] : 1.0f);
}

template <int V>
using ic = std::integral_constant<int, V>;

template <int CB, typename Fn>
void dispatch_k2(int64_t k2, Fn &&fn) {
#define EXLR8_K2(N)                                  \
  case N:                                            \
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
  TORCH_CHECK(codes.is_cuda() && codes.is_contiguous(), "exlr8: codes must be a contiguous CUDA tensor");
  TORCH_CHECK(codes.scalar_type() == at::ScalarType::Byte, "exlr8: codes must be uint8");
  TORCH_CHECK(codes.dim() == 3 && codes.size(2) == 16 * k2, "exlr8: codes must be [k16, c16, 32K bytes]");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(codes.data_ptr()) % 4 == 0, "exlr8: codes must be 4-byte aligned");
}

}  // namespace

void decode(torch::Tensor &out, torch::Tensor const &codes, int64_t k2, int64_t codebook) {
  check_codes(codes, k2);
  const int64_t k16 = codes.size(0), n16 = codes.size(1), tiles = k16 * n16;
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::ScalarType::Float,
              "exlr8: out must be a contiguous float32 CUDA tensor");
  TORCH_CHECK(out.numel() == tiles * 256 && out.size(-1) == 16 * n16, "exlr8: out must be [16 k16, 16 c16]");
  if (tiles == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(codes));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const auto *c = reinterpret_cast<const uint32_t *>(codes.data_ptr());
  const unsigned grid = static_cast<unsigned>((tiles + WARPS - 1) / WARPS);
  dispatch(k2, codebook, [&](auto k2c, auto cbc) {
    decode_kernel<decltype(k2c)::value, decltype(cbc)::value>
        <<<grid, 32 * WARPS, 0, stream>>>(out.data_ptr<float>(), c, tiles, static_cast<int>(n16));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void matvec(torch::Tensor &out, torch::Tensor const &x, torch::Tensor const &codes, int64_t k2, int64_t codebook) {
  check_codes(codes, k2);
  const int64_t k16 = codes.size(0), n16 = codes.size(1);
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::ScalarType::Float && x.dim() == 2,
              "exlr8: x must be a contiguous float32 CUDA matrix");
  TORCH_CHECK(x.size(1) == 16 * k16, "exlr8: x has ", x.size(1), " columns, codes expect ", 16 * k16);
  const int64_t M = x.size(0);
  TORCH_CHECK(M >= 1 && M <= MAX_M, "exlr8: matvec takes 1 to ", MAX_M, " rows, got ", M);
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::ScalarType::Float &&
                  out.dim() == 2 && out.size(0) == M && out.size(1) == 16 * n16,
              "exlr8: out must be a contiguous float32 [M, 16 c16] CUDA tensor");
  if (k16 == 0 || n16 == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(codes));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  out.zero_();
  // About sixteen blocks per SM, at least WARPS tiles each. On GB10 at one row, 4 per SM was 12% slower and 64 was
  // 10% slower.
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  int64_t splits = (16 * sms + n16 - 1) / n16;
  splits = std::max<int64_t>(1, std::min<int64_t>(splits, (k16 + WARPS - 1) / WARPS));
  const int kchunk = static_cast<int>((k16 + splits - 1) / splits);
  splits = (k16 + kchunk - 1) / kchunk;
  const dim3 grid(static_cast<unsigned>(n16), static_cast<unsigned>(splits));
  const auto *c = reinterpret_cast<const uint32_t *>(codes.data_ptr());
  dispatch(k2, codebook, [&](auto k2c, auto cbc) {
    matvec_kernel<decltype(k2c)::value, decltype(cbc)::value><<<grid, 32 * WARPS, 0, stream>>>(
        out.data_ptr<float>(), x.data_ptr<float>(), c, static_cast<int>(M), static_cast<int>(k16),
        static_cast<int>(n16), kchunk);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void had128(torch::Tensor &out, torch::Tensor const &x, std::optional<torch::Tensor> const &pre,
            std::optional<torch::Tensor> const &post) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous(), "exlr8: x must be a contiguous CUDA tensor");
  TORCH_CHECK(out.is_cuda() && out.is_contiguous() && out.scalar_type() == at::ScalarType::Float &&
                  out.sizes() == x.sizes(),
              "exlr8: out must be a contiguous float32 CUDA tensor shaped like x");
  const int64_t n = x.size(-1);
  TORCH_CHECK(n % 128 == 0, "exlr8: the last dimension must be a multiple of 128, got ", n);
  for (auto const *s : {&pre, &post}) {
    if (s->has_value()) {
      TORCH_CHECK((*s)->is_cuda() && (*s)->is_contiguous() && (*s)->scalar_type() == at::ScalarType::Float &&
                      (*s)->numel() == n,
                  "exlr8: scales must be contiguous float32 CUDA vectors of length ", n);
    }
  }
  const int64_t blocks = x.numel() / 128;
  if (blocks == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(x));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const float *p = pre.has_value() ? pre->data_ptr<float>() : nullptr;
  const float *q = post.has_value() ? post->data_ptr<float>() : nullptr;
  const unsigned grid = static_cast<unsigned>((blocks + 7) / 8);
  switch (x.scalar_type()) {
    case at::ScalarType::Float:
      had128_kernel<float><<<grid, 256, 0, stream>>>(out.data_ptr<float>(), x.data_ptr<float>(), p, q, blocks, n);
      break;
    case at::ScalarType::Half:
      had128_kernel<__half><<<grid, 256, 0, stream>>>(
          out.data_ptr<float>(), reinterpret_cast<const __half *>(x.data_ptr()), p, q, blocks, n);
      break;
    case at::ScalarType::BFloat16:
      had128_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
          out.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16 *>(x.data_ptr()), p, q, blocks, n);
      break;
    default:
      TORCH_CHECK(false, "exlr8: had128 takes float32, float16 or bfloat16, got ", x.scalar_type());
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
