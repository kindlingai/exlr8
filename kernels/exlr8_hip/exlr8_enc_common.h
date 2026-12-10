// Shared EXLR8 trellis codec, OCP E4M3FN rounding, Hadamard, and wave32/wave64
// primitives for AMD ROCm HIP kernels and the CPU reference backend.
//
// Dual-licensed under MIT or Apache-2.0, at your option.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define EXLR8_HD __host__ __device__
#define EXLR8_DEV __device__
#define EXLR8_INLINE __forceinline__
#else
#define EXLR8_HD
#define EXLR8_DEV
#define EXLR8_INLINE inline
#endif

namespace exlr8 {

// Codebook ids matching kernels/exlr8_cuda/exlr8.cu and FORMAT.md:
// low 2 bits pick hash family, bit 2 picks the unrounded (-f16) variant.
constexpr int CB_MCG = 0;
constexpr int CB_MUL1 = 1;
constexpr int CB_PMCGX = 2;
constexpr int CB_PMUL1X = 3;
constexpr int CB_F16 = 4;

constexpr uint32_t MCG_MULT = 0xCBAC1FEDu;
constexpr uint32_t MCG2_MULT = 0xBCA14C51u;
constexpr uint32_t MUL1_MULT = 0x83DCD12Du;
constexpr uint32_t PMUL1X_1 = 0x13755EC1u;
constexpr uint32_t PMUL1X_2 = 0xF8D9B559u;

// mul1/pmul1x exact fp16 constants (FORMAT.md "Codebook"):
// c = fp16 0x1EEE = 0.00676727294921875, d = fp16 0xC931 = -10.3828125.
constexpr double C_MUL1_D = 0.00676727294921875;
constexpr double D_MUL1_D = -10.3828125;
constexpr float C_MUL1_F = 0.00676727294921875f;
constexpr float HAD128_SCALE = 0.08838834764831845f;  // 1 / sqrt(128)

EXLR8_HD EXLR8_INLINE bool codebook_is_pair(int cb) { return (cb & 3) >= 2; }
EXLR8_HD EXLR8_INLINE bool codebook_is_f16(int cb) { return (cb & CB_F16) != 0; }
EXLR8_HD EXLR8_INLINE int codebook_state_bits(int cb) { return codebook_is_pair(cb) ? 20 : 16; }

EXLR8_HD EXLR8_INLINE bool width_valid(int k2, int cb) {
  if (cb < 0 || cb > 7) return false;
  const bool pair = codebook_is_pair(cb);
  const bool f16 = codebook_is_f16(cb);
  return k2 >= 1 && k2 <= (f16 ? 12 : 10) && (pair || (k2 % 2 == 0));
}

EXLR8_HD EXLR8_INLINE uint32_t mcg_mask(uint32_t x) { return (x & 0x8FFF8FFFu) ^ 0x3B603B60u; }

EXLR8_HD EXLR8_INLINE uint32_t sum_u8_bytes(uint32_t x) {
  return (x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24);
}

EXLR8_HD EXLR8_INLINE uint32_t sum_two_bytes(uint32_t x, uint32_t b0, uint32_t b1) {
  return ((x >> (8u * b0)) & 0xFFu) + ((x >> (8u * b1)) & 0xFFu);
}

// UB-free funnel shift left on (hi:lo) by shift in [0, 31], returning top 32 bits.
EXLR8_HD EXLR8_INLINE uint32_t funnelshift_l_u32(uint32_t lo, uint32_t hi, int shift) {
  const uint64_t combined = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
  return static_cast<uint32_t>(combined >> (32 - (shift & 31)));
}

// Exact bit-level IEEE-754 float32 <-> uint32 reinterpretation (portable host & device).
EXLR8_HD EXLR8_INLINE uint32_t f32_to_bits(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(v);
#else
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
#endif
}

EXLR8_HD EXLR8_INLINE float bits_to_f32(uint32_t u) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(u);
#else
  float v = 0.0f;
  std::memcpy(&v, &u, sizeof(v));
  return v;
#endif
}

// Exact IEEE-754 binary16 (uint16 bit pattern) -> float32 (no hardware assumptions).
EXLR8_HD EXLR8_INLINE float fp16_bits_to_f32(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  return bits_to_f32(bits);
}

// Exact IEEE-754 float32 -> binary16 (round-to-nearest-even).
EXLR8_HD EXLR8_INLINE uint16_t f32_to_fp16_bits(float v) {
  const uint32_t x = f32_to_bits(v);
  const uint16_t sign = static_cast<uint16_t>((x >> 16) & 0x8000u);
  const uint32_t abs_x = x & 0x7FFFFFFFu;
  if (abs_x >= 0x7F800000u) {
    if (abs_x > 0x7F800000u) {
      uint16_t nan_payload = static_cast<uint16_t>((abs_x >> 13) & 0x3FFu);
      return static_cast<uint16_t>(sign | 0x7C00u | (nan_payload ? nan_payload : 1u));
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (abs_x >= 0x47800000u) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }
  if (abs_x < 0x38800000u) {
    // Subnormal or underflow to zero in fp16.
    const int exp = static_cast<int>(abs_x >> 23) - 127;
    if (exp < -25) return sign;
    const uint32_t sig = (abs_x & 0x7FFFFFu) | 0x800000u;
    const int shift = (-14 - exp) + 13;  // shift in [14, 24]
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rem_mask = (1u << shift) - 1u;
    const uint32_t rem = sig & rem_mask;
    uint32_t mant = sig >> shift;
    if (rem > half_bit || (rem == half_bit && (mant & 1u))) {
      ++mant;
    }
    return static_cast<uint16_t>(sign | mant);
  }
  const uint32_t exp_unbiased = (abs_x >> 23) - 112u;
  uint32_t mant = (abs_x >> 13) & 0x3FFu;
  const uint32_t rem = abs_x & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) {
    ++mant;
    if (mant == 0x400u) {
      return static_cast<uint16_t>(sign | ((exp_unbiased + 1u) << 10));
    }
  }
  return static_cast<uint16_t>(sign | (exp_unbiased << 10) | mant);
}

// Exact OCP FP8 E4M3FN (bias 7, max 448.0, no infinities, 0x7F/0xFF NaN).
// Round-to-nearest-even, saturating finite to +-448.0 (matches torch.float8_e4m3fn
// and FORMAT.md across RDNA4 gfx1201, CDNA gfx942/gfx90a, and CPU without FNUZ drift).
EXLR8_HD EXLR8_INLINE uint8_t f32_to_e4m3fn_sat(float v) {
  const uint32_t x = f32_to_bits(v);
  const uint8_t sign = static_cast<uint8_t>((x >> 24) & 0x80u);
  const uint32_t abs_x = x & 0x7FFFFFFFu;

  // NaN -> E4M3FN NaN (0x7F | sign).
  if (abs_x > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu);
  // Saturate at +-448.0 (0x43E00000 -> E4M3 0x7E).
  if (abs_x >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu);
  // Underflow below half the smallest subnormal (2^-10 = 0x3A800000).
  if (abs_x <= 0x3A800000u) return sign;

  const int exp = static_cast<int>(abs_x >> 23) - 127;
  const uint32_t sig = (abs_x & 0x7FFFFFu) | 0x800000u;

  if (exp < -6) {
    // E4M3 subnormal: value = mant * 2^-9, mant in 1..7.
    const int shift = (-6 - exp) + 20;  // shift in [21, 23]
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t rem = sig & ((1u << shift) - 1u);
    uint32_t mant = sig >> shift;
    if (rem > half_bit || (rem == half_bit && (mant & 1u))) {
      ++mant;
    }
    if (mant >= 8u) {
      return static_cast<uint8_t>(sign | (1u << 3));
    }
    return static_cast<uint8_t>(sign | mant);
  }

  // Normal E4M3: biased exponent in [1, 15], 3 mantissa bits.
  uint32_t e4 = static_cast<uint32_t>(exp + 7);
  uint32_t m3 = (sig >> 20) & 0x7u;
  const uint32_t rem = sig & 0xFFFFFu;
  if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
    ++m3;
    if (m3 == 8u) {
      m3 = 0u;
      ++e4;
    }
  }
  if (e4 > 15u || (e4 == 15u && m3 == 7u)) {
    return static_cast<uint8_t>(sign | 0x7Eu);
  }
  return static_cast<uint8_t>(sign | (e4 << 3) | m3);
}

EXLR8_HD EXLR8_INLINE float e4m3fn_to_f32(uint8_t q) {
  const uint32_t sign = static_cast<uint32_t>(q & 0x80u) << 24;
  const uint32_t exp = (q >> 3) & 0xFu;
  const uint32_t mant = q & 0x7u;
  if (exp == 15u && mant == 7u) {
    return bits_to_f32(sign | 0x7FC00000u);
  }
  if (exp == 0u) {
    if (mant == 0u) return bits_to_f32(sign);
    float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    return sign ? -mag : mag;
  }
  const uint32_t f_exp = (exp + (127u - 7u)) << 23;
  return bits_to_f32(sign | f_exp | (mant << 20));
}

EXLR8_HD EXLR8_INLINE float round_e4m3fn_f32(float v) { return e4m3fn_to_f32(f32_to_e4m3fn_sat(v)); }

// Exact fp16 addition matching IEEE-754 binary16 round-to-nearest-even.
EXLR8_HD EXLR8_INLINE float fp16_add_f32(uint16_t a, uint16_t b) {
  return fp16_bits_to_f32(f32_to_fp16_bits(fp16_bits_to_f32(a) + fp16_bits_to_f32(b)));
}

// mul1/pmul1x single-rounded fp16 FMA: fp16(1024 + s) * c + d.
// Uses double accumulation (53-bit significand) before a single fp16 rounding so
// there is zero double-rounding vs hardware __hfma.
EXLR8_HD EXLR8_INLINE float byte_sum_to_f32(uint32_t s, bool f16) {
  if (f16) {
    return static_cast<float>(static_cast<int>(s) - 510) * C_MUL1_F;
  }
  const double exact = static_cast<double>(1024u + s) * C_MUL1_D + D_MUL1_D;
  const uint16_t h = f32_to_fp16_bits(static_cast<float>(exact));
  return round_e4m3fn_f32(fp16_bits_to_f32(h));
}

// Evaluate single-weight codebook (mcg, mul1, and -f16 forms) for 16-bit state.
EXLR8_HD EXLR8_INLINE float codebook_eval_single(uint32_t state, int cb) {
  const bool f16 = codebook_is_f16(cb);
  const int fam = cb & 3;
  const uint32_t s16 = state & 0xFFFFu;
  if (fam == CB_MCG) {
    const uint32_t x = mcg_mask(s16 * MCG_MULT);
    const float v = fp16_add_f32(static_cast<uint16_t>(x & 0xFFFFu), static_cast<uint16_t>(x >> 16));
    return f16 ? v : round_e4m3fn_f32(v);
  }
  // CB_MUL1
  const uint32_t bs = sum_u8_bytes(s16 * MUL1_MULT);
  return byte_sum_to_f32(bs, f16);
}

// Evaluate pair codebook (pmcgx, pmul1x, and -f16 forms) for 20-bit state.
EXLR8_HD EXLR8_INLINE void codebook_eval_pair(uint32_t state, int cb, float &v0, float &v1) {
  const bool f16 = codebook_is_f16(cb);
  const int fam = cb & 3;
  const uint32_t w = state & 0xFFFFFu;
  if (fam == CB_PMCGX) {
    const uint32_t x1 = mcg_mask(w * MCG_MULT);
    const uint32_t x2 = mcg_mask(w * MCG2_MULT);
    const float a = fp16_add_f32(static_cast<uint16_t>(x1 & 0xFFFFu), static_cast<uint16_t>(x2 >> 16));
    const float b = fp16_add_f32(static_cast<uint16_t>(x1 >> 16), static_cast<uint16_t>(x2 & 0xFFFFu));
    v0 = f16 ? a : round_e4m3fn_f32(a);
    v1 = f16 ? b : round_e4m3fn_f32(b);
    return;
  }
  // CB_PMUL1X
  const uint32_t x1 = w * PMUL1X_1;
  const uint32_t x2 = w * PMUL1X_2;
  const uint32_t s0 = sum_two_bytes(x1, 0u, 1u) + sum_two_bytes(x2, 2u, 3u);
  const uint32_t s1 = sum_two_bytes(x1, 2u, 3u) + sum_two_bytes(x2, 0u, 1u);
  v0 = byte_sum_to_f32(s0, f16);
  v1 = byte_sum_to_f32(s1, f16);
}

// Placement map (FORMAT.md "Decode"): stream position j = 8*t + i -> row*16 + col.
EXLR8_HD EXLR8_INLINE int tile_perm_index(int j) {
  const int t = j >> 3;
  const int i = j & 7;
  const int r0 = 2 * (t & 3);
  const int c0 = t >> 2;
  const int dr = (i & 1) + ((i & 2) ? 8 : 0);
  const int dc = (i & 4) ? 8 : 0;
  return (r0 + dr) * 16 + (c0 + dc);
}

#if defined(__HIPCC__)
// Wave32 (RDNA4 gfx1201 / RDNA3 gfx1100) and wave64 (CDNA gfx942 / gfx90a)
// warp-level shuffle and reduction helpers guarded by warpSize.
EXLR8_DEV EXLR8_INLINE float wave_shfl_xor_sub32(float val, int lane_mask) {
  // On wave32 (warpSize == 32), width=32 spans the full wavefront.
  // On wave64 (warpSize == 64), width=32 cleanly partitions the 64-lane wave
  // into two independent 32-lane sub-warps so 32-lane EXLR8 tile/Hadamard
  // algorithms work identically on both RDNA4 and CDNA.
  const int sub_width = (warpSize < 32) ? warpSize : 32;
  return __shfl_xor(val, lane_mask, sub_width);
}

EXLR8_DEV EXLR8_INLINE float wave_reduce_sum(float val) {
  for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
    val += __shfl_xor(val, offset, warpSize);
  }
  return val;
}

EXLR8_DEV EXLR8_INLINE void wave_reduce_argmin(float &val, int &idx) {
  for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
    const float other_val = __shfl_xor(val, offset, warpSize);
    const int other_idx = __shfl_xor(idx, offset, warpSize);
    if (other_val < val || (other_val == val && other_idx < idx)) {
      val = other_val;
      idx = other_idx;
    }
  }
}
#endif

}  // namespace exlr8
