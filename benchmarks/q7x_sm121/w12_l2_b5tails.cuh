#pragma once
// ============================================================================
// w12_l2_b5tails.cuh — Wave 12 Vector 2:
//   (A) Zero-LUT Scaled-13b QMMA.16816 B=5 Tail Engines (72t / 36t / 12t / 8t)
//   (B) L2-Pinned DP Wave Sizing (B=3 M=32, B=4 W=1+W6+M32, B=5 opt 72t)
//   (C) Blackwell sm_121a L2::evict_last DP Persistence + L2::evict_first BP
//       Streaming Stores + B=5 st1 / B=3 bwd_st0 SASS Stall Elimination
// ============================================================================
// Drop-in #include inside q7x_hotswap_v20.cu right after #include "w11_blackwell_mma.cuh"
// and #include "w11_gss_phb_turbo.cuh" (before k_pair_fwd_g_w).
//
// ZERO extra static SMEM on B=3, B=4, AND B=5 (0 B added vs V20.0!).
// ZERO global LUT (reuses 28-byte s_n2_e4[0..6] across ALL widths & B=5 tails).
// ZERO quality loss target (100% 13-bit Scaled QMMA.16816 exact FP16 argmin).
//
// Independent A/B Compile-Time Knobs:
//   - W12_B5_TAIL_QMMA (default 1): Upgrade ALL 4 B=5 tails (72t/36t/12t/8t,
//       69% of B=5 calls / 58% of B=5 PhA rounds!) from old HMMA.1688 + 2-SHFL
//       + spills to Zero-LUT Zero-PRMT Scaled-13b QMMA.16816 (0 spills!).
//   - W12_L2_PIN_B4    (default 1):
//       0 = V20.0 W=2x64=128t (8 MiB/bank x 3 = 24 MiB = 100% L2 thrash)
//       1 = L2-Pinned W=1x64=64t (4 MiB/bank x 3 = 12 MiB = 50% L2) + Wave-6
//           M-split (0% compute overhead vs W=2!) + exact M=32 (6 MiB) on 32t!
//   - W12_L2_PIN_B3    (default 1):
//       0 = V20.0 M=64 on all 64t & 32t waves (8 MiB/bank x 3 = 24 MiB)
//       1 = Exact Zero-PRMT M=32 (12 MiB) on 32t tails only (strict 2x on 32t!)
//       2 = Full L2-Pinned Zero-PRMT M=32 (4 MiB/bank x 3 = 12 MiB = 50% L2!)
//           on ALL B=3 waves (64t -> 2x32t, 32t -> 1x32t), annihilating 1.1 TB
//           of B=3 LPDDR5X DP traffic!
//   - W12_L2_PIN_B5    (default 0):
//       0 = 144t stays W=3x48 (6 MiB/bank x 3 = 18 MiB <= 24 MiB L2 once DP_in
//           uses L2::evict_last!) + B=5 tails upgraded by W12_B5_TAIL_QMMA=1
//       1 = Splits 144t -> 2x72t (3 MiB/bank x 3 = 9 MiB = 37.5% L2, 100% SM bal)
//   - W12_DP_LD_POLICY (default 1):
//       0 = V20.0 default L1::no_allocate (evict_normal — downgrades evict_last!)
//       1 = L1::no_allocate.L2::evict_last on DP_in loads & DP_init zeroing,
//           L2::evict_first streaming-consume on IS_LAST DP_f & all BP writes!
//       2 = L2::evict_first streaming-consume on B=3 1x-read DP_in + evict_last
//           on B=4/B=5 (2x/4x reused DP_in) & all DP_out stores
//       3 = L2::evict_unchanged on DP_in loads
//   - W12_B5_ST1_OPT   (default 1):
//       Eliminates 28-cycle st=15+NOP st=13 serialization in B=5 144t st1 via
//       grouped 3-QMMA in-place issue + prevents D_LO/D_HI remat in B=3/B=5 st0!
// ============================================================================

#ifndef W12_B5_TAIL_QMMA
#define W12_B5_TAIL_QMMA 1
#endif

#ifndef W12_L2_PIN_B3
#define W12_L2_PIN_B3 1
#endif

#ifndef W12_L2_PIN_B4
#define W12_L2_PIN_B4 1
#endif

#ifndef W12_L2_PIN_B5
#define W12_L2_PIN_B5 0
#endif

#ifndef W12_DP_LD_POLICY
#define W12_DP_LD_POLICY 1
#endif

#ifndef W12_B5_ST1_OPT
#define W12_B5_ST1_OPT 1
#endif

// ============================================================================
// Section 1: Blackwell sm_121a L2 Cache-Policy Primitives & Pipelined QMMA
// ============================================================================

__device__ __forceinline__ uint64_t w12_l2_policy_evict_unchanged() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(p));
    return p;
}

template <int B>
__device__ __forceinline__ uint64_t w12_dp_ld_policy() {
    if constexpr (W12_DP_LD_POLICY == 1) {
        return v13_l2_policy_evict_last();
    } else if constexpr (W12_DP_LD_POLICY == 2) {
        if constexpr (B == 3) return v13_l2_policy_evict_first();
        else                  return v13_l2_policy_evict_last();
    } else if constexpr (W12_DP_LD_POLICY == 3) {
        return w12_l2_policy_evict_unchanged();
    } else {
        return 0ull;
    }
}

template <int B>
__device__ __forceinline__ uint2 w12_ld_dp_u64(const uint2* p, uint64_t pol) {
    if constexpr (W12_DP_LD_POLICY == 0) {
        (void)pol;
        return w11_ld_dp_na_u64(p);
    } else {
        uint2 v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
        return v;
    }
}

template <int B>
__device__ __forceinline__ uint32_t w12_ld_dp_u32(const uint32_t* p, uint64_t pol) {
    if constexpr (W12_DP_LD_POLICY == 0) {
        (void)pol;
        return w11_ld_dp_na_u32(p);
    } else {
        uint32_t v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
            : "=r"(v) : "l"(p), "l"(pol));
        return v;
    }
}

template <int B>
__device__ __forceinline__ uint32_t w12_ld_dp_u16(const uint16_t* p, uint64_t pol) {
    if constexpr (W12_DP_LD_POLICY == 0) {
        (void)pol;
        uint16_t v;
        asm("ld.global.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p));
        return (uint32_t)v;
    } else {
        uint16_t v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
            : "=h"(v) : "l"(p), "l"(pol));
        return (uint32_t)v;
    }
}

// Streaming-consume load for DP_f on IS_LAST=true (read once, never reused!)
__device__ __forceinline__ uint2 w12_ld_dp_last_u64(const uint2* p, uint64_t pol_ef) {
    if constexpr (W12_DP_LD_POLICY == 0) {
        (void)pol_ef;
        return w11_ld_dp_na_u64(p);
    } else {
        uint2 v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
            : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol_ef));
        return v;
    }
}

__device__ __forceinline__ uint32_t w12_ld_dp_last_u32(const uint32_t* p, uint64_t pol_ef) {
    if constexpr (W12_DP_LD_POLICY == 0) {
        (void)pol_ef;
        return w11_ld_dp_na_u32(p);
    } else {
        uint32_t v;
        asm("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
            : "=r"(v) : "l"(p), "l"(pol_ef));
        return v;
    }
}

// L2-pinned DP bank zeroing (drops .STRONG.GPU and pins bank 0 at evict_last!)
__device__ __forceinline__ void w12_zero_dp_u64(
    uint2* __restrict__ dp_buf,
    uint32_t total_u2,
    uint32_t gtid,
    uint32_t gstride)
{
    if constexpr (W12_DP_LD_POLICY != 0) {
        const uint64_t pel = v13_l2_policy_evict_last();
        #pragma unroll 1
        for (uint32_t idx = gtid; idx < total_u2; idx += gstride) {
            st_dp_na_el_u64(&dp_buf[idx], make_uint2(0u, 0u), pel);
        }
    } else {
        #pragma unroll 1
        for (uint32_t idx = gtid; idx < total_u2; idx += gstride) {
            st_cg_u64(&dp_buf[idx], make_uint2(0u, 0u));
        }
    }
}

// Prevent ptxas from rematerializing MOV+SEL inside inner OTF k-loops!
template <uint32_t STEP_E>
__device__ __forceinline__ void w12_otf_delta(uint32_t t_in, uint32_t& d_lo, uint32_t& d_hi) {
    w11_otf_delta<STEP_E>(t_in, d_lo, d_hi);
    if constexpr (W12_B5_ST1_OPT != 0) {
        asm("" : "+r"(d_lo), "+r"(d_hi));
    }
}

// Grouped 3-QMMA in-place issue (0 extra regs, kills 28-cyc NOP serialization!)
__device__ __forceinline__ void w12_qmma_16816_x3_inplace(
    uint32_t& c0, uint32_t& c1,
    uint32_t& c2, uint32_t& c3,
    uint32_t& c4, uint32_t& c5,
    uint32_t a0x, uint32_t a0y,
    uint32_t a1x, uint32_t a1y,
    uint32_t a2x, uint32_t a2y,
    uint32_t b0)
{
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%0, %1}, {%6, %7}, {%12}, {%0, %1};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%2, %3}, {%8, %9}, {%12}, {%2, %3};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%4, %5}, {%10, %11}, {%12}, {%4, %5};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3), "+r"(c4), "+r"(c5)
        : "r"(a0x), "r"(a0y), "r"(a1x), "r"(a1y), "r"(a2x), "r"(a2y), "r"(b0));
}

// Grouped 2-QMMA in-place issue (for 72t / B3 M=32 / B4 M=32 / B4 W6)
__device__ __forceinline__ void w12_qmma_16816_x2_inplace(
    uint32_t& c0, uint32_t& c1,
    uint32_t& c2, uint32_t& c3,
    uint32_t a0x, uint32_t a0y,
    uint32_t a1x, uint32_t a1y,
    uint32_t b0)
{
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%0, %1}, {%4, %5}, {%8}, {%0, %1};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%2, %3}, {%6, %7}, {%8}, {%2, %3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0x), "r"(a0y), "r"(a1x), "r"(a1y), "r"(b0));
}

// Grouped 2-step K-unrolled 1-QMMA issue (hides 29-cycle QMMA latency on 36t/12t/8t!)
__device__ __forceinline__ void w12_qmma_16816_k2_inplace(
    uint32_t& c0a, uint32_t& c1a,
    uint32_t& c0b, uint32_t& c1b,
    uint32_t a0x, uint32_t a0y,
    uint32_t b0a, uint32_t b0b)
{
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%0, %1}, {%4, %5}, {%6}, {%0, %1};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%2, %3}, {%4, %5}, {%7}, {%2, %3};\n"
        : "+r"(c0a), "+r"(c1a), "+r"(c0b), "+r"(c1b)
        : "r"(a0x), "r"(a0y), "r"(b0a), "r"(b0b));
}

// ============================================================================
// Section 2: Zero-LUT Scaled-13b QMMA.16816 B=5 Tail Engines (72t/36t/12t/8t)
// ============================================================================

// Exact FP16 shift builder for B=5 tail slices (M_SLICE in {24, 12, 8})
//   st_idx == 0: sh = pack_h2(-(BIAS_F + pm0 + L0_0), -(BIAS_F + pm1 + L0_1))
//   st_idx == 1: sh = pack_h2(-L1_0, -L1_1)
template <uint32_t M_SLICE>
__device__ __forceinline__ void w12_build_b5_tail_shifts_pair(
    uint32_t* __restrict__ s_sh_out,
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tile_base,
    uint32_t mq_base,
    uint32_t n_tiles,
    uint32_t q0_idx, uint32_t q1_idx,
    int t_rel,
    uint32_t st_idx,
    uint32_t out_slot,
    uint32_t sub_m, uint32_t g,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr float BIAS_F = v13_e2m6_bias_f<5>();
    const uint32_t off0 = (sub_m << 4) + g;
    const uint32_t off1 = off0 + 8u;
    const bool ok0 = (off0 < M_SLICE);
    const bool ok1 = (off1 < M_SLICE);
    const uint32_t m0  = tile_base + off0;
    const uint32_t m1  = tile_base + off1;
    const uint32_t mq0 = mq_base + off0;
    const uint32_t mq1 = mq_base + off1;
    if (st_idx == 0u) {
        const float pm0  = ok0 ? w11_load_pm<5>(mq_in, m0, mq0, n_tiles, t_rel) : 0.0f;
        const float pm1  = ok1 ? w11_load_pm<5>(mq_in, m1, mq1, n_tiles, t_rel) : 0.0f;
        const float l0_0 = ok0 ? w11_load_quad_lb(X_quads, m0, n_tiles, q0_idx, tile_cuts) : 0.0f;
        const float l0_1 = ok1 ? w11_load_quad_lb(X_quads, m1, n_tiles, q0_idx, tile_cuts) : 0.0f;
        s_sh_out[out_slot] = w11_pack_h2_f(ok0 ? -(BIAS_F + pm0 + l0_0) : 0.0f,
                                           ok1 ? -(BIAS_F + pm1 + l0_1) : 0.0f);
    } else {
        const float l1_0 = ok0 ? w11_load_quad_lb(X_quads, m0, n_tiles, q1_idx, tile_cuts) : 0.0f;
        const float l1_1 = ok1 ? w11_load_quad_lb(X_quads, m1, n_tiles, q1_idx, tile_cuts) : 0.0f;
        s_sh_out[out_slot] = w11_pack_h2_f(ok0 ? -l1_0 : 0.0f,
                                           ok1 ? -l1_1 : 0.0f);
    }
}

// ----------------------------------------------------------------------------
// 2A. B=5 72t Tail (W=3 x M=24, uint32_t DP = 3.0 MiB/bank, 96 KiB Zero-PRMT)
//   - s_dyn_smem[0..64K]: s_mid_lo {splat(m0), splat(m8)}
//   - s_dyn_smem[64K..96K]: s_mid_hi {splat(m16)}
//   - s_mq_sh[0..23]: s_mq_tmp; s_mq_sh[24..119]: s_sh_72t (3 x 2 x 16 u32)
//   - Peer __noinline__ st0 & st1 -> ~40 regs, 0 spills, 0 SHFLs, 0 R2UR, 0 PRMT st1!
// ----------------------------------------------------------------------------

__device__ __noinline__ void w12_b5_72t_qmma_fwd_st0(
    const uint32_t* __restrict__ dp_in,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld = w12_dp_ld_policy<5>();

    const uint2 af0 = g_a_cta[(w_l << 7) | lane_id];
    const uint2 af1 = g_a_cta[(w_l << 7) | 32u | lane_id];
    const uint32_t db0 = (warp_id << 10) | (x_lo << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint32_t* dp_p = dp_in + ((size_t)w_l * 32768u + (size_t)((warp_id << 5) | x_lo)) * 8u + g;
    uint32_t dpv = w12_ld_dp_u32<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
    uint32_t c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
    uint32_t c1 = __byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5;
    uint32_t c2 = __byte_perm(dpv, 0u, 0x4242u) * 16u + BH2_5;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t d0a, d1a, d0b, d1b;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, BH2_5);
        dpv = w12_ld_dp_u32<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
        w11_h2_argmin(d0a, b01_0, k01_0, ks);
        w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_h2_argmin(d0b, b01_1, k01_1, ks);
        c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
        c1 = __byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5;
        c2 = __byte_perm(dpv, 0u, 0x4242u) * 16u + BH2_5;
    }
    {
        uint32_t d0a, d1a, d0b, d1b;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, BH2_5);
        w11_h2_argmin(d0a, b01_0, k01_0, 0x001F001Fu);
        w11_h2_argmin(d1a, b23_0, k23_0, 0x001F001Fu);
        w11_h2_argmin(d0b, b01_1, k01_1, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 96u + (w_l << 7); // +24 u32 + w_l*32 u32
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u | g) << 2));
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, 0u,    0x4410u), sh1);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, 0u,    0x4432u), sh1);
    const uint32_t mb   = (warp_id << 5) | (sub << 3);
    const uint32_t sw0  = swiz_col(mb + (t_in << 1), g);
    const uint32_t sw1  = swiz_col(mb + ((t_in << 1) | 1u), g);
    // Zero-PRMT pre-splatted s_mid (64 KiB lo + 32 KiB hi = 96 KiB exact!)
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0 << 3)),
        "r"(__byte_perm(h0_0, h0_0, 0x1010u)), "r"(__byte_perm(h0_0, h0_0, 0x3232u)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0 << 2)),
        "r"(__byte_perm(h0_1, h0_1, 0x1010u)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
        "r"(__byte_perm(h1_0, h1_0, 0x1010u)), "r"(__byte_perm(h1_0, h1_0, 0x3232u)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1 << 2)),
        "r"(__byte_perm(h1_1, h1_1, 0x1010u)) : "memory");
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack20_10_b5(bp0_w, db0 >> 3, k01_0, k23_0, k01_1, g, t_in, lane_id, pef);
    }
}

__device__ __noinline__ void w12_b5_72t_qmma_fwd_st1(
    uint32_t* __restrict__ dp_out,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);

    const uint2 af0 = g_a_cta[(w_l << 7) | 64u | lane_id];
    const uint2 af1 = g_a_cta[(w_l << 7) | 96u | lane_id];
    const uint32_t sw_st1 = swiz_col(warp_id, g);
    uint32_t slo_off = s_dyn_off + (sw_st1 << 3);
    uint32_t shi_off = s_dyn_off + 65536u + (sw_st1 << 2);
    const uint32_t db0 = (x_lo << 10) | (warp_id << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint2 dlo; uint32_t dhi;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x), "=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t c0 = dlo.x, c1 = dlo.y, c2 = dhi, c3 = 0u;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x), "=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
        w11_h2_argmin(c0, b01_0, k01_0, ks);
        w11_h2_argmin(c1, b23_0, k23_0, ks);
        w11_h2_argmin(c2, b01_1, k01_1, ks);
    }
    {
        uint32_t c0 = dlo.x, c1 = dlo.y, c2 = dhi, c3 = 0u;
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
        w11_h2_argmin(c0, b01_0, k01_0, 0x001F001Fu);
        w11_h2_argmin(c1, b23_0, k23_0, 0x001F001Fu);
        w11_h2_argmin(c2, b01_1, k01_1, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 96u + (w_l << 7) + 64u; // st==1 shifts
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u | g) << 2));
    const uint32_t r0x  = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0z  = w11_h2_add(__byte_perm(b01_1, 0u,    0x4410u), sh1);
    const uint32_t r1x  = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1z  = w11_h2_add(__byte_perm(b01_1, 0u,    0x4432u), sh1);
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    uint32_t* const dout_w = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel = v13_l2_policy_evict_last();
    st_dp_na_el_u32(&dout_w[(size_t)(db0 + n0_l) * 8u + g], h2pair_to_e2m6<5>(r0x, h0z), pel);
    st_dp_na_el_u32(&dout_w[(size_t)(db0 + n1_l) * 8u + g], h2pair_to_e2m6<5>(r1x, h1z), pel);
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack20_10_b5(bp1_w, db0 >> 3, k01_0, k23_0, k01_1, g, t_in, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(r0x, r1x), mh1 = w11_h2_min(h0z, h1z);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t e0 = h2pair_to_e2m6<5>(mh0, mh1);
        w11_atom_min_u32(s_mq_sh_off + ((g      ) << 2),  e0        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g +  8u) << 2), (e0 >>  8) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 16u) << 2), (e0 >> 16) & 0xFFu);
    }
}

__device__ __forceinline__ void w12_b5_72t_qmma_fwd_2s(
    const uint32_t* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_sh,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc)
{
    const uint32_t s_dyn_off   = (uint32_t)__cvta_generic_to_shared(s_dyn_smem);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_mq_sh_off = (uint32_t)__cvta_generic_to_shared(s_mq_sh);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t total_items = W_loc << 5;
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_72t_qmma_fwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        if (threadIdx.x < 24u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_72t_qmma_fwd_st1(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        __syncthreads();
        if (threadIdx.x < 24u) atomicMin(&g_mq_out[(item >> 5) * 24u + threadIdx.x], s_mq_sh[threadIdx.x]);
        __syncthreads();
    }
}

__device__ __noinline__ void w12_b5_72t_qmma_bwd_st0(
    const uint32_t* __restrict__ dp_in,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld = w12_dp_ld_policy<5>();

    const uint2 af0 = g_a_cta[(w_l << 7) | lane_id];
    const uint2 af1 = g_a_cta[(w_l << 7) | 32u | lane_id];
    const uint32_t s_base = (x_mid << 10) | (warp_id << 5);
    const uint32_t e_init = (((sub << 3) | g) << 15) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint32_t* dp_p = dp_in + ((size_t)w_l * 32768u + (size_t)s_base) * 8u + g;
    uint32_t dpv = w12_ld_dp_u32<5>(dp_p, pol_ld); dp_p += 8u;
    uint32_t c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
    uint32_t c1 = __byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5;
    uint32_t c2 = __byte_perm(dpv, 0u, 0x4242u) * 16u + BH2_5;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t d0a, d1a, d0b, d1b;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, BH2_5);
        dpv = w12_ld_dp_u32<5>(dp_p, pol_ld); dp_p += 8u;
        w11_h2_argmin(d0a, b01_0, k01_0, ks);
        w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_h2_argmin(d0b, b01_1, k01_1, ks);
        c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
        c1 = __byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5;
        c2 = __byte_perm(dpv, 0u, 0x4242u) * 16u + BH2_5;
    }
    {
        uint32_t d0a, d1a, d0b, d1b;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, BH2_5);
        w11_h2_argmin(d0a, b01_0, k01_0, 0x001F001Fu);
        w11_h2_argmin(d1a, b23_0, k23_0, 0x001F001Fu);
        w11_h2_argmin(d0b, b01_1, k01_1, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 96u + (w_l << 7);
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u | g) << 2));
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, 0u,    0x4410u), sh1);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, 0u,    0x4432u), sh1);
    const uint32_t r0   = (warp_id << 5) | (sub << 3) | (t_in << 1);
    const uint32_t r1   = r0 | 1u;
    const uint32_t sw0  = swiz_col(r0, g), sw1 = swiz_col(r1, g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0 << 3)),
        "r"(__byte_perm(h0_0, h0_0, 0x1010u)), "r"(__byte_perm(h0_0, h0_0, 0x3232u)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0 << 2)),
        "r"(__byte_perm(h0_1, h0_1, 0x1010u)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
        "r"(__byte_perm(h1_0, h1_0, 0x1010u)), "r"(__byte_perm(h1_0, h1_0, 0x3232u)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1 << 2)),
        "r"(__byte_perm(h1_1, h1_1, 0x1010u)) : "memory");
    const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack20_10_b5(bp0_w, g8, k01_0, k23_0, k01_1, g, t_in, lane_id, pef);
    }
}

__device__ __noinline__ void w12_b5_72t_qmma_bwd_st1(
    uint32_t* __restrict__ dp_out,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);

    const uint2 af0 = g_a_cta[(w_l << 7) | 64u | lane_id];
    const uint2 af1 = g_a_cta[(w_l << 7) | 96u | lane_id];
    const uint32_t sw_st1 = swiz_col(warp_id, g);
    uint32_t slo_off = s_dyn_off + (sw_st1 << 3);
    uint32_t shi_off = s_dyn_off + 65536u + (sw_st1 << 2);
    const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint2 dlo; uint32_t dhi;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x), "=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t c0 = dlo.x, c1 = dlo.y, c2 = dhi, c3 = 0u;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x), "=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
        w11_h2_argmin(c0, b01_0, k01_0, ks);
        w11_h2_argmin(c1, b23_0, k23_0, ks);
        w11_h2_argmin(c2, b01_1, k01_1, ks);
    }
    {
        uint32_t c0 = dlo.x, c1 = dlo.y, c2 = dhi, c3 = 0u;
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
        w11_h2_argmin(c0, b01_0, k01_0, 0x001F001Fu);
        w11_h2_argmin(c1, b23_0, k23_0, 0x001F001Fu);
        w11_h2_argmin(c2, b01_1, k01_1, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 96u + (w_l << 7) + 64u;
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u | g) << 2));
    const uint32_t r0x  = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0z  = w11_h2_add(__byte_perm(b01_1, 0u,    0x4410u), sh1);
    const uint32_t r1x  = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1z  = w11_h2_add(__byte_perm(b01_1, 0u,    0x4432u), sh1);
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    const uint32_t st0  = (((sub << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1  = (((sub << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    uint32_t* const dout_w = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel = v13_l2_policy_evict_last();
    st_dp_na_el_u32(&dout_w[(size_t)st0 * 8u + g], h2pair_to_e2m6<5>(r0x, h0z), pel);
    st_dp_na_el_u32(&dout_w[(size_t)st1 * 8u + g], h2pair_to_e2m6<5>(r1x, h1z), pel);
    const uint32_t g8 = (((warp_id << 5) | x_mid) << 2) | sub;
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack20_10_b5(bp1_w, g8, k01_0, k23_0, k01_1, g, t_in, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(r0x, r1x), mh1 = w11_h2_min(h0z, h1z);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t e0 = h2pair_to_e2m6<5>(mh0, mh1);
        w11_atom_min_u32(s_mq_sh_off + ((g      ) << 2),  e0        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g +  8u) << 2), (e0 >>  8) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 16u) << 2), (e0 >> 16) & 0xFFu);
    }
}

__device__ __forceinline__ void w12_b5_72t_qmma_bwd_2s(
    const uint32_t* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_sh,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc)
{
    const uint32_t s_dyn_off   = (uint32_t)__cvta_generic_to_shared(s_dyn_smem);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_mq_sh_off = (uint32_t)__cvta_generic_to_shared(s_mq_sh);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t total_items = W_loc << 5;
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_72t_qmma_bwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        if (threadIdx.x < 24u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_72t_qmma_bwd_st1(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        __syncthreads();
        if (threadIdx.x < 24u) atomicMin(&g_mq_out[(item >> 5) * 24u + threadIdx.x], s_mq_sh[threadIdx.x]);
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 2B. B=5 36t Tail (W=3 x M=12, uint16_t DP = 1.5 MiB/bank, 64 KiB Zero-PRMT)
//   - s_dyn_smem[0..64K]: s_mid {splat(m0), splat(m8)} (0 PRMTs in st1!)
//   - s_dyn_smem[+64K]:   s_a_36t[192] (1.5 KiB IN SMEM — 0 global A loads!)
//   - s_dyn_smem[+65.5K]: s_sh_36t[48] (192 B: w_l*16 + st_o*8 + g)
//   - 2x K-unrolled QMMA.16816 hides 29-cycle TC latency (~30 regs, 0 spills!)
// ----------------------------------------------------------------------------

__device__ __noinline__ void w12_b5_36t_qmma_fwd_st0(
    const uint16_t* __restrict__ dp_in,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld = w12_dp_ld_policy<5>();

    const uint2 af0 = w11_lds_u64(s_dyn_off + 65536u + (((w_l << 6) | lane_id) << 3));
    const uint32_t db0 = (warp_id << 10) | (x_lo << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    const uint16_t* dp_p = dp_in + ((size_t)w_l * 32768u + (size_t)((warp_id << 5) | x_lo)) * 8u + g;
    uint32_t dpa = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
    uint32_t dpb = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
    uint32_t b01 = 0x7BFF7BFFu, b23 = 0x7BFF7BFFu, k01 = 0u, k23 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b, dva = dpa, dvb = dpb;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpa = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpb = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
        uint32_t c0a = __byte_perm(dva, 0u, 0x4040u) * 16u + BH2_5;
        uint32_t c1a = __byte_perm(dva, 0u, 0x4141u) * 16u + BH2_5;
        uint32_t c0b = __byte_perm(dvb, 0u, 0x4040u) * 16u + BH2_5;
        uint32_t c1b = __byte_perm(dvb, 0u, 0x4141u) * 16u + BH2_5;
        w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, cb0a, cb0b);
        w11_h2_argmin(c0a, b01, k01, ks);
        w11_h2_argmin(c1a, b23, k23, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01, k01, ks1);
        w11_h2_argmin(c1b, b23, k23, ks1);
    }
    {
        uint32_t c0a = __byte_perm(dpa, 0u, 0x4040u) * 16u + BH2_5;
        uint32_t c1a = __byte_perm(dpa, 0u, 0x4141u) * 16u + BH2_5;
        uint32_t c0b = __byte_perm(dpb, 0u, 0x4040u) * 16u + BH2_5;
        uint32_t c1b = __byte_perm(dpb, 0u, 0x4141u) * 16u + BH2_5;
        w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, b0a, b0b);
        w11_h2_argmin(c0a, b01, k01, 0x001E001Eu);
        w11_h2_argmin(c1a, b23, k23, 0x001E001Eu);
        w11_h2_argmin(c0b, b01, k01, 0x001F001Fu);
        w11_h2_argmin(c1b, b23, k23, 0x001F001Fu);
    }
    const uint32_t sh0  = w11_lds_u32(s_dyn_off + 67072u + ((w_l << 4) | g) * 4u);
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01, b23, 0x5410u), sh0);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01, b23, 0x7632u), sh0);
    const uint32_t mb   = (warp_id << 5) | (sub << 3);
    const uint32_t sw0  = swiz_col(mb + (t_in << 1), g);
    const uint32_t sw1  = swiz_col(mb + ((t_in << 1) | 1u), g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0 << 3)),
        "r"(__byte_perm(h0_0, h0_0, 0x1010u)), "r"(__byte_perm(h0_0, h0_0, 0x3232u)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
        "r"(__byte_perm(h1_0, h1_0, 0x1010u)), "r"(__byte_perm(h1_0, h1_0, 0x3232u)) : "memory");
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack15_b5(bp0_w, db0 >> 3, k01, k23, g, lane_id, pef);
    }
}

__device__ __noinline__ void w12_b5_36t_qmma_fwd_st1(
    uint16_t* __restrict__ dp_out,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);

    const uint2 af0 = w11_lds_u64(s_dyn_off + 65536u + (((w_l << 6) | 32u | lane_id) << 3));
    uint32_t sdp_off = s_dyn_off + (swiz_col(warp_id, g) << 3);
    const uint32_t db0 = (x_lo << 10) | (warp_id << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    uint2 dpa, dpb;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x), "=r"(dpa.y) : "r"(sdp_off));
    asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x), "=r"(dpb.y) : "r"(sdp_off));
    sdp_off += 4096u;
    uint32_t b01 = 0x7BFF7BFFu, b23 = 0x7BFF7BFFu, k01 = 0u, k23 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t c0a = dpa.x, c1a = dpa.y, c0b = dpb.x, c1b = dpb.y;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x), "=r"(dpa.y) : "r"(sdp_off));
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x), "=r"(dpb.y) : "r"(sdp_off));
        sdp_off += 4096u;
        w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, cb0a, cb0b);
        w11_h2_argmin(c0a, b01, k01, ks);
        w11_h2_argmin(c1a, b23, k23, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01, k01, ks1);
        w11_h2_argmin(c1b, b23, k23, ks1);
    }
    {
        uint32_t c0a = dpa.x, c1a = dpa.y, c0b = dpb.x, c1b = dpb.y;
        w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, b0a, b0b);
        w11_h2_argmin(c0a, b01, k01, 0x001E001Eu);
        w11_h2_argmin(c1a, b23, k23, 0x001E001Eu);
        w11_h2_argmin(c0b, b01, k01, 0x001F001Fu);
        w11_h2_argmin(c1b, b23, k23, 0x001F001Fu);
    }
    const uint32_t sh1 = w11_lds_u32(s_dyn_off + 67072u + ((w_l << 4) | 8u | g) * 4u);
    const uint32_t r0  = w11_h2_add(__byte_perm(b01, b23, 0x5410u), sh1);
    const uint32_t r1  = w11_h2_add(__byte_perm(b01, b23, 0x7632u), sh1);
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    uint16_t* const dout_w = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel = v13_l2_policy_evict_last();
    st_dp_na_el_u16(&dout_w[(size_t)(db0 + n0_l) * 8u + g], h2_to_e2m6_u16<5>(r0), pel);
    st_dp_na_el_u16(&dout_w[(size_t)(db0 + n1_l) * 8u + g], h2_to_e2m6_u16<5>(r1), pel);
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack15_b5(bp1_w, db0 >> 3, k01, k23, g, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(r0, r1);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    if (t_in == 0u) {
        const uint32_t e0 = (uint32_t)h2_to_e2m6_u16<5>(mh0);
        w11_atom_min_u32(s_mq_off + (g << 2), e0 & 0xFFu);
        if (g < 4u) w11_atom_min_u32(s_mq_off + ((g + 8u) << 2), (e0 >> 8) & 0xFFu);
    }
}

__device__ __forceinline__ void w12_b5_36t_qmma_fwd_2s(
    const uint16_t* __restrict__ dp_in,
    uint16_t* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc)
{
    const uint32_t s_dyn_off   = (uint32_t)__cvta_generic_to_shared(s_dyn_smem);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_mq_off    = (uint32_t)__cvta_generic_to_shared(s_mq_tmp);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t total_items = W_loc << 5;
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_36t_qmma_fwd_st0(dp_in, s_dyn_off, s_b0_off, s_bp_sp_off, (item << 2) | sub);
        }
        if (threadIdx.x < 12u) s_mq_tmp[threadIdx.x] = 255u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_36t_qmma_fwd_st1(dp_out, s_dyn_off, s_b0_off, s_mq_off, s_bp_sp_off, (item << 2) | sub);
        }
        __syncthreads();
        if (threadIdx.x < 12u) atomicMin(&g_mq_out[(item >> 5) * 12u + threadIdx.x], s_mq_tmp[threadIdx.x]);
        __syncthreads();
    }
}

__device__ __noinline__ void w12_b5_36t_qmma_bwd_st0(
    const uint16_t* __restrict__ dp_in,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld = w12_dp_ld_policy<5>();

    const uint2 af0 = w11_lds_u64(s_dyn_off + 65536u + (((w_l << 6) | lane_id) << 3));
    const uint32_t s_base = (x_mid << 10) | (warp_id << 5);
    const uint32_t e_init = (((sub << 3) | g) << 15) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    const uint16_t* dp_p = dp_in + ((size_t)w_l * 32768u + (size_t)s_base) * 8u + g;
    uint32_t dpa = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 8u;
    uint32_t dpb = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 8u;
    uint32_t b01 = 0x7BFF7BFFu, b23 = 0x7BFF7BFFu, k01 = 0u, k23 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b, dva = dpa, dvb = dpb;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpa = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 8u;
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpb = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 8u;
        uint32_t c0a = __byte_perm(dva, 0u, 0x4040u) * 16u + BH2_5;
        uint32_t c1a = __byte_perm(dva, 0u, 0x4141u) * 16u + BH2_5;
        uint32_t c0b = __byte_perm(dvb, 0u, 0x4040u) * 16u + BH2_5;
        uint32_t c1b = __byte_perm(dvb, 0u, 0x4141u) * 16u + BH2_5;
        w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, cb0a, cb0b);
        w11_h2_argmin(c0a, b01, k01, ks);
        w11_h2_argmin(c1a, b23, k23, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01, k01, ks1);
        w11_h2_argmin(c1b, b23, k23, ks1);
    }
    {
        uint32_t c0a = __byte_perm(dpa, 0u, 0x4040u) * 16u + BH2_5;
        uint32_t c1a = __byte_perm(dpa, 0u, 0x4141u) * 16u + BH2_5;
        uint32_t c0b = __byte_perm(dpb, 0u, 0x4040u) * 16u + BH2_5;
        uint32_t c1b = __byte_perm(dpb, 0u, 0x4141u) * 16u + BH2_5;
        w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, b0a, b0b);
        w11_h2_argmin(c0a, b01, k01, 0x001E001Eu);
        w11_h2_argmin(c1a, b23, k23, 0x001E001Eu);
        w11_h2_argmin(c0b, b01, k01, 0x001F001Fu);
        w11_h2_argmin(c1b, b23, k23, 0x001F001Fu);
    }
    const uint32_t sh0  = w11_lds_u32(s_dyn_off + 67072u + ((w_l << 4) | g) * 4u);
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01, b23, 0x5410u), sh0);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01, b23, 0x7632u), sh0);
    const uint32_t r0   = (warp_id << 5) | (sub << 3) | (t_in << 1);
    const uint32_t r1   = r0 | 1u;
    const uint32_t sw0  = swiz_col(r0, g), sw1 = swiz_col(r1, g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0 << 3)),
        "r"(__byte_perm(h0_0, h0_0, 0x1010u)), "r"(__byte_perm(h0_0, h0_0, 0x3232u)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
        "r"(__byte_perm(h1_0, h1_0, 0x1010u)), "r"(__byte_perm(h1_0, h1_0, 0x3232u)) : "memory");
    const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack15_b5(bp0_w, g8, k01, k23, g, lane_id, pef);
    }
}

__device__ __noinline__ void w12_b5_36t_qmma_bwd_st1(
    uint16_t* __restrict__ dp_out,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);

    const uint2 af0 = w11_lds_u64(s_dyn_off + 65536u + (((w_l << 6) | 32u | lane_id) << 3));
    uint32_t sdp_off = s_dyn_off + (swiz_col(warp_id, g) << 3);
    const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    uint2 dpa, dpb;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x), "=r"(dpa.y) : "r"(sdp_off));
    asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x), "=r"(dpb.y) : "r"(sdp_off));
    sdp_off += 4096u;
    uint32_t b01 = 0x7BFF7BFFu, b23 = 0x7BFF7BFFu, k01 = 0u, k23 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t c0a = dpa.x, c1a = dpa.y, c0b = dpb.x, c1b = dpb.y;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x), "=r"(dpa.y) : "r"(sdp_off));
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x), "=r"(dpb.y) : "r"(sdp_off));
        sdp_off += 4096u;
        w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, cb0a, cb0b);
        w11_h2_argmin(c0a, b01, k01, ks);
        w11_h2_argmin(c1a, b23, k23, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01, k01, ks1);
        w11_h2_argmin(c1b, b23, k23, ks1);
    }
    {
        uint32_t c0a = dpa.x, c1a = dpa.y, c0b = dpb.x, c1b = dpb.y;
        w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, b0a, b0b);
        w11_h2_argmin(c0a, b01, k01, 0x001E001Eu);
        w11_h2_argmin(c1a, b23, k23, 0x001E001Eu);
        w11_h2_argmin(c0b, b01, k01, 0x001F001Fu);
        w11_h2_argmin(c1b, b23, k23, 0x001F001Fu);
    }
    const uint32_t sh1 = w11_lds_u32(s_dyn_off + 67072u + ((w_l << 4) | 8u | g) * 4u);
    const uint32_t r0  = w11_h2_add(__byte_perm(b01, b23, 0x5410u), sh1);
    const uint32_t r1  = w11_h2_add(__byte_perm(b01, b23, 0x7632u), sh1);
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    const uint32_t st0  = (((sub << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1  = (((sub << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    uint16_t* const dout_w = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel = v13_l2_policy_evict_last();
    st_dp_na_el_u16(&dout_w[(size_t)st0 * 8u + g], h2_to_e2m6_u16<5>(r0), pel);
    st_dp_na_el_u16(&dout_w[(size_t)st1 * 8u + g], h2_to_e2m6_u16<5>(r1), pel);
    const uint32_t g8 = (((warp_id << 5) | x_mid) << 2) | sub;
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack15_b5(bp1_w, g8, k01, k23, g, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(r0, r1);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    if (t_in == 0u) {
        const uint32_t e0 = (uint32_t)h2_to_e2m6_u16<5>(mh0);
        w11_atom_min_u32(s_mq_off + (g << 2), e0 & 0xFFu);
        if (g < 4u) w11_atom_min_u32(s_mq_off + ((g + 8u) << 2), (e0 >> 8) & 0xFFu);
    }
}

__device__ __forceinline__ void w12_b5_36t_qmma_bwd_2s(
    const uint16_t* __restrict__ dp_in,
    uint16_t* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc)
{
    const uint32_t s_dyn_off   = (uint32_t)__cvta_generic_to_shared(s_dyn_smem);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_mq_off    = (uint32_t)__cvta_generic_to_shared(s_mq_tmp);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t total_items = W_loc << 5;
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_36t_qmma_bwd_st0(dp_in, s_dyn_off, s_b0_off, s_bp_sp_off, (item << 2) | sub);
        }
        if (threadIdx.x < 12u) s_mq_tmp[threadIdx.x] = 255u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_36t_qmma_bwd_st1(dp_out, s_dyn_off, s_b0_off, s_mq_off, s_bp_sp_off, (item << 2) | sub);
        }
        __syncthreads();
        if (threadIdx.x < 12u) atomicMin(&g_mq_out[(item >> 5) * 12u + threadIdx.x], s_mq_tmp[threadIdx.x]);
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 2C. B=5 12t & 8t Concurrent 32+16 CTA Zero-LUT Zero-PRMT QMMA.16816
//   - s_dyn_smem[0..64K]: Zero-PRMT s_mid (uint2 for 12t, uint32 for 8t)
//   - s_dyn_smem[+64K]:   s_a_loc[64] (512 B) + s_sh_loc[16] (64 B)
//   - Peer __noinline__ st0 & st1 -> 0 spills (fixes V16.1b LDL=3-4 STL=2!),
//     2x K-unrolled QMMA.16816, 0 SHFLs, 0 PRMTs on st1!
// ----------------------------------------------------------------------------

template <bool IS_8T>
__device__ __noinline__ void w12_b5_conc_qmma_fwd_st0(
    const uint16_t* __restrict__ dp_in,
    uint8_t* __restrict__ bp0,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t xlo_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = xlo_sub & 3u;
    const uint32_t x_lo     = xlo_sub >> 2;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld = w12_dp_ld_policy<5>();

    const uint2 af0 = w11_lds_u64(s_dyn_off + 65536u + (lane_id << 3));
    const uint32_t db0 = (warp_id << 10) | (x_lo << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    const uint16_t* dp_p = dp_in + (size_t)((warp_id << 5) | x_lo) * 8u + g;
    uint32_t dpa = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
    uint32_t dpb = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
    uint32_t c0a = __byte_perm(dpa, 0u, 0x4040u) * 16u + BH2_5;
    uint32_t c1a = IS_8T ? BH2_5 : (__byte_perm(dpa, 0u, 0x4141u) * 16u + BH2_5);
    uint32_t c0b = __byte_perm(dpb, 0u, 0x4040u) * 16u + BH2_5;
    uint32_t c1b = IS_8T ? BH2_5 : (__byte_perm(dpb, 0u, 0x4141u) * 16u + BH2_5);
    uint32_t b01 = 0x7BFF7BFFu, b23 = 0x7BFF7BFFu, k01 = 0u, k23 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0a, c0a, c1a);
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpa = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
        w11_qmma_16816(d0b, d1b, af0.x, af0.y, cb0b, c0b, c1b);
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpb = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
        w11_h2_argmin(d0a, b01, k01, ks);
        if constexpr (!IS_8T) w11_h2_argmin(d1a, b23, k23, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(d0b, b01, k01, ks1);
        if constexpr (!IS_8T) w11_h2_argmin(d1b, b23, k23, ks1);
        c0a = __byte_perm(dpa, 0u, 0x4040u) * 16u + BH2_5;
        if constexpr (!IS_8T) c1a = __byte_perm(dpa, 0u, 0x4141u) * 16u + BH2_5;
        c0b = __byte_perm(dpb, 0u, 0x4040u) * 16u + BH2_5;
        if constexpr (!IS_8T) c1b = __byte_perm(dpb, 0u, 0x4141u) * 16u + BH2_5;
    }
    {
        uint32_t d0a, d1a, d0b, d1b;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0a, c1a);
        w11_qmma_16816(d0b, d1b, af0.x, af0.y, b0b, c0b, c1b);
        w11_h2_argmin(d0a, b01, k01, 0x001E001Eu);
        if constexpr (!IS_8T) w11_h2_argmin(d1a, b23, k23, 0x001E001Eu);
        w11_h2_argmin(d0b, b01, k01, 0x001F001Fu);
        if constexpr (!IS_8T) w11_h2_argmin(d1b, b23, k23, 0x001F001Fu);
    }
    const uint32_t sh0 = w11_lds_u32(s_dyn_off + 66048u + (g << 2));
    const uint32_t mb  = (warp_id << 5) | (sub << 3);
    const uint32_t sw0 = swiz_col(mb + (t_in << 1), g);
    const uint32_t sw1 = swiz_col(mb + ((t_in << 1) | 1u), g);
    const uint64_t pef = v13_l2_policy_evict_first();
    if constexpr (IS_8T) {
        const uint32_t h0_0 = w11_h2_add(__byte_perm(b01, 0u, 0x4410u), sh0);
        const uint32_t h1_0 = w11_h2_add(__byte_perm(b01, 0u, 0x4432u), sh0);
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + (sw0 << 2)),
            "r"(__byte_perm(h0_0, h0_0, 0x1010u)) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + (sw1 << 2)),
            "r"(__byte_perm(h1_0, h1_0, 0x1010u)) : "memory");
        flush_bp_v16_pack10_b5(bp0, db0 >> 3, k01, g, t_in, pef);
    } else {
        const uint32_t h0_0 = w11_h2_add(__byte_perm(b01, b23, 0x5410u), sh0);
        const uint32_t h1_0 = w11_h2_add(__byte_perm(b01, b23, 0x7632u), sh0);
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0 << 3)),
            "r"(__byte_perm(h0_0, h0_0, 0x1010u)), "r"(__byte_perm(h0_0, h0_0, 0x3232u)) : "memory");
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
            "r"(__byte_perm(h1_0, h1_0, 0x1010u)), "r"(__byte_perm(h1_0, h1_0, 0x3232u)) : "memory");
        flush_bp_v16_pack15_b5(bp0, db0 >> 3, k01, k23, g, lane_id, pef);
    }
}

template <bool IS_8T>
__device__ __noinline__ void w12_b5_conc_qmma_fwd_st1(
    uint16_t* __restrict__ dp_out,
    uint8_t* __restrict__ bp1,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_off,
    uint32_t xlo_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = xlo_sub & 3u;
    const uint32_t x_lo     = xlo_sub >> 2;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);

    const uint2 af0 = w11_lds_u64(s_dyn_off + 65536u + ((32u | lane_id) << 3));
    const uint32_t db0 = (x_lo << 10) | (warp_id << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    uint32_t b01 = 0x7BFF7BFFu, b23 = 0x7BFF7BFFu, k01 = 0u, k23 = 0u;

    if constexpr (IS_8T) {
        uint32_t sdp_off = s_dyn_off + (swiz_col(warp_id, g) << 2);
        uint32_t dpa, dpb;
        asm("ld.shared.u32 %0, [%1];"      : "=r"(dpa) : "r"(sdp_off));
        asm("ld.shared.u32 %0, [%1+1024];" : "=r"(dpb) : "r"(sdp_off));
        sdp_off += 2048u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
            const uint32_t cb0a = b0a, cb0b = b0b;
            uint32_t c0a = dpa, c1a = 0u, c0b = dpb, c1b = 0u;
            b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.u32 %0, [%1];"      : "=r"(dpa) : "r"(sdp_off));
            b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.u32 %0, [%1+1024];" : "=r"(dpb) : "r"(sdp_off));
            sdp_off += 2048u;
            w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, cb0a, cb0b);
            w11_h2_argmin(c0a, b01, k01, ks);
            w11_h2_argmin(c0b, b01, k01, ks | 0x00010001u);
        }
        {
            uint32_t c0a = dpa, c1a = 0u, c0b = dpb, c1b = 0u;
            w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, b0a, b0b);
            w11_h2_argmin(c0a, b01, k01, 0x001E001Eu);
            w11_h2_argmin(c0b, b01, k01, 0x001F001Fu);
        }
    } else {
        uint32_t sdp_off = s_dyn_off + (swiz_col(warp_id, g) << 3);
        uint2 dpa, dpb;
        asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x), "=r"(dpa.y) : "r"(sdp_off));
        asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x), "=r"(dpb.y) : "r"(sdp_off));
        sdp_off += 4096u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
            const uint32_t cb0a = b0a, cb0b = b0b;
            uint32_t c0a = dpa.x, c1a = dpa.y, c0b = dpb.x, c1b = dpb.y;
            b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x), "=r"(dpa.y) : "r"(sdp_off));
            b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x), "=r"(dpb.y) : "r"(sdp_off));
            sdp_off += 4096u;
            w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, cb0a, cb0b);
            w11_h2_argmin(c0a, b01, k01, ks);
            w11_h2_argmin(c1a, b23, k23, ks);
            const uint32_t ks1 = ks | 0x00010001u;
            w11_h2_argmin(c0b, b01, k01, ks1);
            w11_h2_argmin(c1b, b23, k23, ks1);
        }
        {
            uint32_t c0a = dpa.x, c1a = dpa.y, c0b = dpb.x, c1b = dpb.y;
            w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, b0a, b0b);
            w11_h2_argmin(c0a, b01, k01, 0x001E001Eu);
            w11_h2_argmin(c1a, b23, k23, 0x001E001Eu);
            w11_h2_argmin(c0b, b01, k01, 0x001F001Fu);
            w11_h2_argmin(c1b, b23, k23, 0x001F001Fu);
        }
    }
    const uint32_t sh1 = w11_lds_u32(s_dyn_off + 66048u + ((8u | g) << 2));
    const uint32_t r0  = w11_h2_add(IS_8T ? __byte_perm(b01, 0u, 0x4410u) : __byte_perm(b01, b23, 0x5410u), sh1);
    const uint32_t r1  = w11_h2_add(IS_8T ? __byte_perm(b01, 0u, 0x4432u) : __byte_perm(b01, b23, 0x7632u), sh1);
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    const uint64_t pel = v13_l2_policy_evict_last();
    st_dp_na_el_u16(&dp_out[(size_t)(db0 + n0_l) * 8u + g], h2_to_e2m6_u16<5>(r0), pel);
    st_dp_na_el_u16(&dp_out[(size_t)(db0 + n1_l) * 8u + g], h2_to_e2m6_u16<5>(r1), pel);
    const uint64_t pef = v13_l2_policy_evict_first();
    if constexpr (IS_8T) {
        flush_bp_v16_pack10_b5(bp1, db0 >> 3, k01, g, t_in, pef);
    } else {
        flush_bp_v16_pack15_b5(bp1, db0 >> 3, k01, k23, g, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(r0, r1);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    if (t_in == 0u) {
        const uint32_t e0 = (uint32_t)h2_to_e2m6_u16<5>(mh0);
        w11_atom_min_u32(s_mq_off + (g << 2), e0 & 0xFFu);
        if constexpr (!IS_8T) {
            if (g < 4u) w11_atom_min_u32(s_mq_off + ((g + 8u) << 2), (e0 >> 8) & 0xFFu);
        }
    }
}

template <bool IS_8T>
__device__ __noinline__ void w12_b5_conc_qmma_bwd_st0(
    const uint16_t* __restrict__ dp_in,
    uint8_t* __restrict__ bp0,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t xmid_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = xmid_sub & 3u;
    const uint32_t x_mid    = xmid_sub >> 2;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld = w12_dp_ld_policy<5>();

    const uint2 af0 = w11_lds_u64(s_dyn_off + 65536u + (lane_id << 3));
    const uint32_t s_base = (x_mid << 10) | (warp_id << 5);
    const uint32_t e_init = (((sub << 3) | g) << 15) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    const uint16_t* dp_p = dp_in + (size_t)s_base * 8u + g;
    uint32_t dpa = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 8u;
    uint32_t dpb = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 8u;
    uint32_t c0a = __byte_perm(dpa, 0u, 0x4040u) * 16u + BH2_5;
    uint32_t c1a = IS_8T ? BH2_5 : (__byte_perm(dpa, 0u, 0x4141u) * 16u + BH2_5);
    uint32_t c0b = __byte_perm(dpb, 0u, 0x4040u) * 16u + BH2_5;
    uint32_t c1b = IS_8T ? BH2_5 : (__byte_perm(dpb, 0u, 0x4141u) * 16u + BH2_5);
    uint32_t b01 = 0x7BFF7BFFu, b23 = 0x7BFF7BFFu, k01 = 0u, k23 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0a, c0a, c1a);
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpa = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 8u;
        w11_qmma_16816(d0b, d1b, af0.x, af0.y, cb0b, c0b, c1b);
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpb = w12_ld_dp_u16<5>(dp_p, pol_ld); dp_p += 8u;
        w11_h2_argmin(d0a, b01, k01, ks);
        if constexpr (!IS_8T) w11_h2_argmin(d1a, b23, k23, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(d0b, b01, k01, ks1);
        if constexpr (!IS_8T) w11_h2_argmin(d1b, b23, k23, ks1);
        c0a = __byte_perm(dpa, 0u, 0x4040u) * 16u + BH2_5;
        if constexpr (!IS_8T) c1a = __byte_perm(dpa, 0u, 0x4141u) * 16u + BH2_5;
        c0b = __byte_perm(dpb, 0u, 0x4040u) * 16u + BH2_5;
        if constexpr (!IS_8T) c1b = __byte_perm(dpb, 0u, 0x4141u) * 16u + BH2_5;
    }
    {
        uint32_t d0a, d1a, d0b, d1b;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0a, c1a);
        w11_qmma_16816(d0b, d1b, af0.x, af0.y, b0b, c0b, c1b);
        w11_h2_argmin(d0a, b01, k01, 0x001E001Eu);
        if constexpr (!IS_8T) w11_h2_argmin(d1a, b23, k23, 0x001E001Eu);
        w11_h2_argmin(d0b, b01, k01, 0x001F001Fu);
        if constexpr (!IS_8T) w11_h2_argmin(d1b, b23, k23, 0x001F001Fu);
    }
    const uint32_t sh0 = w11_lds_u32(s_dyn_off + 66048u + (g << 2));
    const uint32_t r0  = (warp_id << 5) | (sub << 3) | (t_in << 1);
    const uint32_t r1  = r0 | 1u;
    const uint32_t sw0 = swiz_col(r0, g), sw1 = swiz_col(r1, g);
    const uint32_t g8  = (((x_mid << 5) | warp_id) << 2) | sub;
    const uint64_t pef = v13_l2_policy_evict_first();
    if constexpr (IS_8T) {
        const uint32_t h0_0 = w11_h2_add(__byte_perm(b01, 0u, 0x4410u), sh0);
        const uint32_t h1_0 = w11_h2_add(__byte_perm(b01, 0u, 0x4432u), sh0);
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + (sw0 << 2)),
            "r"(__byte_perm(h0_0, h0_0, 0x1010u)) : "memory");
        asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + (sw1 << 2)),
            "r"(__byte_perm(h1_0, h1_0, 0x1010u)) : "memory");
        flush_bp_v16_pack10_b5(bp0, g8, k01, g, t_in, pef);
    } else {
        const uint32_t h0_0 = w11_h2_add(__byte_perm(b01, b23, 0x5410u), sh0);
        const uint32_t h1_0 = w11_h2_add(__byte_perm(b01, b23, 0x7632u), sh0);
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0 << 3)),
            "r"(__byte_perm(h0_0, h0_0, 0x1010u)), "r"(__byte_perm(h0_0, h0_0, 0x3232u)) : "memory");
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
            "r"(__byte_perm(h1_0, h1_0, 0x1010u)), "r"(__byte_perm(h1_0, h1_0, 0x3232u)) : "memory");
        flush_bp_v16_pack15_b5(bp0, g8, k01, k23, g, lane_id, pef);
    }
}

template <bool IS_8T>
__device__ __noinline__ void w12_b5_conc_qmma_bwd_st1(
    uint16_t* __restrict__ dp_out,
    uint8_t* __restrict__ bp1,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_off,
    uint32_t xmid_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = xmid_sub & 3u;
    const uint32_t x_mid    = xmid_sub >> 2;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);

    const uint2 af0 = w11_lds_u64(s_dyn_off + 65536u + ((32u | lane_id) << 3));
    const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    uint32_t b01 = 0x7BFF7BFFu, b23 = 0x7BFF7BFFu, k01 = 0u, k23 = 0u;

    if constexpr (IS_8T) {
        uint32_t sdp_off = s_dyn_off + (swiz_col(warp_id, g) << 2);
        uint32_t dpa, dpb;
        asm("ld.shared.u32 %0, [%1];"      : "=r"(dpa) : "r"(sdp_off));
        asm("ld.shared.u32 %0, [%1+1024];" : "=r"(dpb) : "r"(sdp_off));
        sdp_off += 2048u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
            const uint32_t cb0a = b0a, cb0b = b0b;
            uint32_t c0a = dpa, c1a = 0u, c0b = dpb, c1b = 0u;
            b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.u32 %0, [%1];"      : "=r"(dpa) : "r"(sdp_off));
            b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.u32 %0, [%1+1024];" : "=r"(dpb) : "r"(sdp_off));
            sdp_off += 2048u;
            w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, cb0a, cb0b);
            w11_h2_argmin(c0a, b01, k01, ks);
            w11_h2_argmin(c0b, b01, k01, ks | 0x00010001u);
        }
        {
            uint32_t c0a = dpa, c1a = 0u, c0b = dpb, c1b = 0u;
            w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, b0a, b0b);
            w11_h2_argmin(c0a, b01, k01, 0x001E001Eu);
            w11_h2_argmin(c0b, b01, k01, 0x001F001Fu);
        }
    } else {
        uint32_t sdp_off = s_dyn_off + (swiz_col(warp_id, g) << 3);
        uint2 dpa, dpb;
        asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x), "=r"(dpa.y) : "r"(sdp_off));
        asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x), "=r"(dpb.y) : "r"(sdp_off));
        sdp_off += 4096u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x001E001Eu; ks += 0x00020002u) {
            const uint32_t cb0a = b0a, cb0b = b0b;
            uint32_t c0a = dpa.x, c1a = dpa.y, c0b = dpb.x, c1b = dpb.y;
            b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x), "=r"(dpa.y) : "r"(sdp_off));
            b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x), "=r"(dpb.y) : "r"(sdp_off));
            sdp_off += 4096u;
            w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, cb0a, cb0b);
            w11_h2_argmin(c0a, b01, k01, ks);
            w11_h2_argmin(c1a, b23, k23, ks);
            const uint32_t ks1 = ks | 0x00010001u;
            w11_h2_argmin(c0b, b01, k01, ks1);
            w11_h2_argmin(c1b, b23, k23, ks1);
        }
        {
            uint32_t c0a = dpa.x, c1a = dpa.y, c0b = dpb.x, c1b = dpb.y;
            w12_qmma_16816_k2_inplace(c0a, c1a, c0b, c1b, af0.x, af0.y, b0a, b0b);
            w11_h2_argmin(c0a, b01, k01, 0x001E001Eu);
            w11_h2_argmin(c1a, b23, k23, 0x001E001Eu);
            w11_h2_argmin(c0b, b01, k01, 0x001F001Fu);
            w11_h2_argmin(c1b, b23, k23, 0x001F001Fu);
        }
    }
    const uint32_t sh1 = w11_lds_u32(s_dyn_off + 66048u + ((8u | g) << 2));
    const uint32_t r0  = w11_h2_add(IS_8T ? __byte_perm(b01, 0u, 0x4410u) : __byte_perm(b01, b23, 0x5410u), sh1);
    const uint32_t r1  = w11_h2_add(IS_8T ? __byte_perm(b01, 0u, 0x4432u) : __byte_perm(b01, b23, 0x7632u), sh1);
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    const uint32_t st0  = (((sub << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1  = (((sub << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    const uint64_t pel = v13_l2_policy_evict_last();
    st_dp_na_el_u16(&dp_out[(size_t)st0 * 8u + g], h2_to_e2m6_u16<5>(r0), pel);
    st_dp_na_el_u16(&dp_out[(size_t)st1 * 8u + g], h2_to_e2m6_u16<5>(r1), pel);
    const uint32_t g8  = (((warp_id << 5) | x_mid) << 2) | sub;
    const uint64_t pef = v13_l2_policy_evict_first();
    if constexpr (IS_8T) {
        flush_bp_v16_pack10_b5(bp1, g8, k01, g, t_in, pef);
    } else {
        flush_bp_v16_pack15_b5(bp1, g8, k01, k23, g, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(r0, r1);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    if (t_in == 0u) {
        const uint32_t e0 = (uint32_t)h2_to_e2m6_u16<5>(mh0);
        w11_atom_min_u32(s_mq_off + (g << 2), e0 & 0xFFu);
        if constexpr (!IS_8T) {
            if (g < 4u) w11_atom_min_u32(s_mq_off + ((g + 8u) << 2), (e0 >> 8) & 0xFFu);
        }
    }
}

template <bool IS_8T, bool IS_GSS>
__device__ __noinline__ void w12_b5_conc_qmma_fwd_worker(
    uint16_t* __restrict__ dp_bank0,
    uint2* __restrict__ s_dyn_smem,
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ tile_cuts,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* __restrict__ bp_slice_base,
    uint32_t tile_base,
    uint32_t cur_n_tiles,
    uint32_t my_id,
    uint32_t my_grid)
{
    constexpr uint32_t M_SLICE  = IS_8T ? 8u : 12u;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<5>() : v15_ov<5>();
    constexpr int      TF_N     = IS_GSS ? (32 + OV) : v15_tf<5>();
    constexpr int      F_OFFSET = 64 - OV;
    constexpr size_t   STRIDE   = v16_b5_tail_step_stride<M_SLICE>();
    constexpr size_t   BANK_U16 = 32768u * 8u;

    const uint32_t  tid       = threadIdx.x;
    uint16_t* const dp_bank1  = dp_bank0 + BANK_U16;
    uint2* const    s_a_loc   = s_dyn_smem + 8192u;                                // +64 KiB (512 B)
    uint32_t* const s_sh_loc  = reinterpret_cast<uint32_t*>(s_dyn_smem + 8256u);   // +64.5 KiB (64 B)
    const uint32_t  s_dyn_off = (uint32_t)__cvta_generic_to_shared(s_dyn_smem);
    const uint32_t  s_b0_off  = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t  s_mq_off  = (uint32_t)__cvta_generic_to_shared(s_mq_tmp);

    uint32_t sub_exp = 0u, dp_bk = 0u;
    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

    #pragma unroll 1
    for (int t = 0; t + 1 < TF_N; t += 2) {
        if (tid < 64u) {
            const uint32_t st_o  = tid >> 5;
            const uint32_t l_id  = tid & 31u;
            const uint32_t q_idx = (uint32_t)(t + (int)st_o + F_OFFSET) & 63u;
            s_a_loc[tid] = w11_build_a_scaled_e4(X_quads, tile_base, cur_n_tiles, q_idx, l_id, tile_cuts);
        } else if (tid >= 64u && tid < 80u) {
            const uint32_t idx  = tid - 64u;
            const uint32_t st_o = idx >> 3;
            const uint32_t g_i  = idx & 7u;
            w12_build_b5_tail_shifts_pair<M_SLICE>(
                s_sh_loc, X_quads, g_e2m6_mq[mq_in], tile_base, 0u, cur_n_tiles,
                (uint32_t)(t + F_OFFSET) & 63u, (uint32_t)(t + 1 + F_OFFSET) & 63u,
                t, st_o, idx, 0u, g_i, tile_cuts);
        }
        if (my_id == 0u && tid < 16u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
        if (tid < 16u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        const uint16_t* din  = (dp_bk == 0u) ? dp_bank0 : dp_bank1;
        uint16_t*       dout = (dp_bk == 0u) ? dp_bank1 : dp_bank0;
        uint8_t* const  bp0  = bp_slice_base + (size_t)t * STRIDE;
        uint8_t* const  bp1  = bp0 + STRIDE;

        #pragma unroll 1
        for (uint32_t x_lo = my_id; x_lo < 32u; x_lo += my_grid) {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_conc_qmma_fwd_st0<IS_8T>(din, bp0, s_dyn_off, s_b0_off, (x_lo << 2) | sub);
            }
            __syncthreads();
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_conc_qmma_fwd_st1<IS_8T>(dout, bp1, s_dyn_off, s_b0_off, s_mq_off, (x_lo << 2) | sub);
            }
            if (x_lo + my_grid < 32u) __syncthreads();
        }
        __syncthreads();
        if (tid < M_SLICE) atomicMin(&g_e2m6_mq[mq_out][tid], s_mq_tmp[tid]);

        v16_sub_barrier(&g_sub_bar[0], sub_exp, my_grid);
        dp_bk ^= 1u;
        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
    }
}

template <bool IS_8T, bool IS_GSS>
__device__ __noinline__ void w12_b5_conc_qmma_bwd_worker(
    uint16_t* __restrict__ dp_bank2,
    uint2* __restrict__ s_dyn_smem,
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ tile_cuts,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* __restrict__ bp_bwd_base,
    uint32_t tile_base,
    uint32_t cur_n_tiles,
    uint32_t my_id,
    uint32_t my_grid)
{
    constexpr uint32_t M_SLICE  = IS_8T ? 8u : 12u;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<5>() : v15_ov<5>();
    constexpr int      TB_N     = IS_GSS ? (32 + OV) : v15_tb<5>();
    constexpr size_t   STRIDE   = v16_b5_tail_step_stride<M_SLICE>();
    constexpr size_t   BANK_U16 = 32768u * 8u;

    const uint32_t  tid       = threadIdx.x;
    uint16_t* const dp_bank3  = dp_bank2 + BANK_U16;
    uint2* const    s_a_loc   = s_dyn_smem + 8192u;
    uint32_t* const s_sh_loc  = reinterpret_cast<uint32_t*>(s_dyn_smem + 8256u);
    const uint32_t  s_dyn_off = (uint32_t)__cvta_generic_to_shared(s_dyn_smem);
    const uint32_t  s_b0_off  = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t  s_mq_off  = (uint32_t)__cvta_generic_to_shared(s_mq_tmp);

    uint32_t sub_exp = 0u, dp_bk = 0u;
    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

    #pragma unroll 1
    for (int kb = 0; kb < TB_N; kb += 2) {
        const uint32_t q0_log = (uint32_t)(64 + OV - 1 - kb) & 63u;
        const uint32_t q1_log = (uint32_t)(64 + OV - 2 - kb) & 63u;
        if (tid < 64u) {
            const uint32_t st_o = tid >> 5;
            const uint32_t l_id = tid & 31u;
            s_a_loc[tid] = w11_build_a_scaled_e4(
                X_quads, tile_base, cur_n_tiles, (st_o == 0u) ? q0_log : q1_log, l_id, tile_cuts);
        } else if (tid >= 64u && tid < 80u) {
            const uint32_t idx  = tid - 64u;
            const uint32_t st_o = idx >> 3;
            const uint32_t g_i  = idx & 7u;
            // Disjoint g_e2m6_mq[slot][64..79] -> zero false sharing with Fwd [0..15]!
            w12_build_b5_tail_shifts_pair<M_SLICE>(
                s_sh_loc, X_quads, g_e2m6_mq[mq_in], tile_base, 64u, cur_n_tiles,
                q0_log, q1_log, kb, st_o, idx, 0u, g_i, tile_cuts);
        }
        if (my_id == 0u && tid < 16u) st_cg_u32(&g_e2m6_mq[mq_clr][64u + tid], 255u);
        if (tid < 16u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        const uint16_t* din  = (dp_bk == 0u) ? dp_bank2 : dp_bank3;
        uint16_t*       dout = (dp_bk == 0u) ? dp_bank3 : dp_bank2;
        uint8_t* const  bp0  = bp_bwd_base + (size_t)kb * STRIDE;
        uint8_t* const  bp1  = bp0 + STRIDE;

        #pragma unroll 1
        for (uint32_t x_mid = my_id; x_mid < 32u; x_mid += my_grid) {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_conc_qmma_bwd_st0<IS_8T>(din, bp0, s_dyn_off, s_b0_off, (x_mid << 2) | sub);
            }
            __syncthreads();
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_conc_qmma_bwd_st1<IS_8T>(dout, bp1, s_dyn_off, s_b0_off, s_mq_off, (x_mid << 2) | sub);
            }
            if (x_mid + my_grid < 32u) __syncthreads();
        }
        __syncthreads();
        if (tid < M_SLICE) atomicMin(&g_e2m6_mq[mq_out][64u + tid], s_mq_tmp[tid]);

        v16_sub_barrier(&g_sub_bar[1], sub_exp, my_grid);
        dp_bk ^= 1u;
        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
    }
}

template <bool IS_8T, bool IS_GSS = false>
__device__ __forceinline__ void w12_b5_12t8t_conc_qmma_2s(
    uint2* __restrict__ dp_buf_base,
    uint2* __restrict__ s_dyn_smem,
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ tile_cuts,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* __restrict__ bp_base,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t tile_base,
    uint32_t cur_n_tiles,
    const void*& out_dp_f,
    const void*& out_dp_b)
{
    constexpr uint32_t M_SLICE  = IS_8T ? 8u : 12u;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<5>() : v15_ov<5>();
    constexpr int      TF_N     = IS_GSS ? (32 + OV) : v15_tf<5>();
    constexpr int      TB_N     = IS_GSS ? (32 + OV) : v15_tb<5>();
    constexpr size_t   BWD_OFF  = v16_b5_tail_bwd_off<M_SLICE, IS_GSS>();
    constexpr size_t   BANK_U16 = 32768u * 8u;
    constexpr size_t   BANK_U2  = 65536u;

    const uint32_t tid     = threadIdx.x;
    const uint32_t gtid    = blockIdx.x * blockDim.x + tid;
    const uint32_t gstride = gridDim.x * blockDim.x;

    // 1. L2-pinned zero of Fwd bank 0 & Bwd bank 2 + reset g_sub_bar[0..1] & mq slots
    w12_zero_dp_u64(dp_buf_base, (uint32_t)BANK_U2, gtid, gstride);
    w12_zero_dp_u64(dp_buf_base + 2u * BANK_U2, (uint32_t)BANK_U2, gtid, gstride);
    if (blockIdx.x == 0u) {
        if (tid < 2u) st_release_gpu_u32(&g_sub_bar[tid], 0u);
        if (tid < 16u) {
            st_cg_u32(&g_e2m6_mq[0][tid],       255u);
            st_cg_u32(&g_e2m6_mq[1][tid],       255u);
            st_cg_u32(&g_e2m6_mq[2][tid],       255u);
            st_cg_u32(&g_e2m6_mq[0][64u + tid], 255u);
            st_cg_u32(&g_e2m6_mq[1][64u + tid], 255u);
            st_cg_u32(&g_e2m6_mq[2][64u + tid], 255u);
        }
    }
    grid_barrier_v13(barrier, barrier_exp);

    uint16_t* const dp_u16     = reinterpret_cast<uint16_t*>(dp_buf_base);
    uint8_t* const  bp_slice   = bp_base + (size_t)tile_base * 64u * 32768u;
    const uint32_t  n_fwd_ctas = (gridDim.x >= 48u) ? 32u : ((gridDim.x > 1u) ? (gridDim.x >> 1) : 1u);
    const uint32_t  n_bwd_ctas = gridDim.x - n_fwd_ctas;

    // 2. Concurrent 32+16 CTA split (fallback to sequential if gridDim.x == 1)
    if (gridDim.x >= 2u) {
        if (blockIdx.x < n_fwd_ctas) {
            w12_b5_conc_qmma_fwd_worker<IS_8T, IS_GSS>(
                dp_u16 + 0u * BANK_U16, s_dyn_smem, X_quads, tile_cuts, s_b0_e4, s_mq_tmp,
                bp_slice, tile_base, cur_n_tiles, blockIdx.x, n_fwd_ctas);
        } else {
            w12_b5_conc_qmma_bwd_worker<IS_8T, IS_GSS>(
                dp_u16 + 2u * BANK_U16, s_dyn_smem, X_quads, tile_cuts, s_b0_e4, s_mq_tmp,
                bp_slice + BWD_OFF, tile_base, cur_n_tiles, blockIdx.x - n_fwd_ctas, n_bwd_ctas);
        }
    } else {
        w12_b5_conc_qmma_fwd_worker<IS_8T, IS_GSS>(
            dp_u16 + 0u * BANK_U16, s_dyn_smem, X_quads, tile_cuts, s_b0_e4, s_mq_tmp,
            bp_slice, tile_base, cur_n_tiles, 0u, 1u);
        w12_b5_conc_qmma_bwd_worker<IS_8T, IS_GSS>(
            dp_u16 + 2u * BANK_U16, s_dyn_smem, X_quads, tile_cuts, s_b0_e4, s_mq_tmp,
            bp_slice + BWD_OFF, tile_base, cur_n_tiles, 0u, 1u);
    }

    // 3. Full-grid rendezvous before collect_cands
    grid_barrier_v13(barrier, barrier_exp);

    const uint32_t f_fin = (uint32_t)((TF_N >> 1) & 1);
    const uint32_t b_fin = 2u + (uint32_t)((TB_N >> 1) & 1);
    out_dp_f = dp_u16 + (size_t)f_fin * BANK_U16;
    out_dp_b = dp_u16 + (size_t)b_fin * BANK_U16;
}


// ============================================================================
// Section 3: L2-Pinned DP Wave Engines (B=3 M=32, B=4 W=1 Wave-6 + M=32,
//            and Shared Zero-Spill uint32_t Collector w12_biwava_collect_cands_u32)
// ============================================================================

// ----------------------------------------------------------------------------
// 3A. B=3 M=32 Zero-PRMT 3-Step QMMA.16816 (dp_mode == 10)
//   - uint32_t DP = 4.0 MiB/bank x 3 = 12.0 MiB = 50% of GB10 24 MiB L2!
//   - 64 KiB pre-splatted uint4 s_mid (swiz_b3_3s) -> ZERO PRMTs on st1 & st2!
//   - 2x K-unrolled (4 pipelined QMMAs/iter) hides 29-cyc QMMA latency!
//   - s_a_3s = s_dyn_smem + 8192 (192 u2 = 1.5 KiB), s_sh = s_a_3s + 192 (32 u32)
//   - s_bp3[0..2] = step pointers for st = 0, 1, 2 (32-tile slice!)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void w12_build_b3_m32_3s_shifts(
    uint32_t* __restrict__ s_sh_3s,
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tb32,
    uint32_t n_tiles,
    uint32_t q0_idx, uint32_t q1_idx, uint32_t q2_idx,
    int t_rel,
    uint32_t pair_idx, // 0..15 = (sub_m << 3) | g
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr float BIAS_F = v13_e2m6_bias_f<3>();
    const uint32_t sub_m = pair_idx >> 3;
    const uint32_t g     = pair_idx & 7u;
    const uint32_t m0    = tb32 + (sub_m << 4) + g;
    const uint32_t m1    = m0 + 8u;
    const uint32_t mq0   = (sub_m << 4) + g;
    const uint32_t mq1   = mq0 + 8u;
    const float pm0  = w11_load_pm<3>(mq_in, m0, mq0, n_tiles, t_rel);
    const float pm1  = w11_load_pm<3>(mq_in, m1, mq1, n_tiles, t_rel);
    const float l0_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q0_idx, tile_cuts);
    const float l0_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q0_idx, tile_cuts);
    const float l1_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q1_idx, tile_cuts);
    const float l1_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q1_idx, tile_cuts);
    const float l2_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q2_idx, tile_cuts);
    const float l2_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q2_idx, tile_cuts);
    s_sh_3s[pair_idx]       = w11_pack_h2_f(-(BIAS_F + pm0 + l0_0) - l1_0 + 0.5078125f,
                                            -(BIAS_F + pm1 + l0_1) - l1_1 + 0.5078125f);
    s_sh_3s[16u | pair_idx] = w11_pack_h2_f(-l2_0 + 0.00390625f,
                                            -l2_1 + 0.00390625f);
}

__device__ __noinline__ void w12_b3_m32_fwd_3s_st0(
    const uint32_t* __restrict__ dp_in,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_bp_off,
    uint32_t pk0_bt0,
    uint32_t x_lo_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t b_w      = warp_id >> 2;
    const uint32_t c_w      = ((warp_id & 3u) << 1) | (x_lo_sub & 1u);
    const uint32_t x_lo     = x_lo_sub >> 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 17>(t_in, D_LO, D_HI);
    constexpr size_t   DP_STEP = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    const uint64_t pol_ld = w12_dp_ld_policy<3>();

    const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));

    const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
    const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    const uint32_t* dp_p = dp_in + (size_t)s0_b * 8u + g;
    uint32_t dpa = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t dpb = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x00060006u; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b, dwa = dpa, dwb = dpb;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpa = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += DP_STEP;
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpb = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += DP_STEP;
        uint32_t c0a = __byte_perm(dwa,0u,0x4040u)*16u+BH2_3, c1a = __byte_perm(dwa,0u,0x4141u)*16u+BH2_3;
        uint32_t c2a = __byte_perm(dwa,0u,0x4242u)*16u+BH2_3, c3a = __byte_perm(dwa,0u,0x4343u)*16u+BH2_3;
        uint32_t c0b = __byte_perm(dwb,0u,0x4040u)*16u+BH2_3, c1b = __byte_perm(dwb,0u,0x4141u)*16u+BH2_3;
        uint32_t c2b = __byte_perm(dwb,0u,0x4242u)*16u+BH2_3, c3b = __byte_perm(dwb,0u,0x4343u)*16u+BH2_3;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
        w11_h2_argmin(c0a, b01_0, k01_0, ks); w11_h2_argmin(c1a, b23_0, k23_0, ks);
        w11_h2_argmin(c2a, b01_1, k01_1, ks); w11_h2_argmin(c3a, b23_1, k23_1, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01_0, k01_0, ks1); w11_h2_argmin(c1b, b23_0, k23_0, ks1);
        w11_h2_argmin(c2b, b01_1, k01_1, ks1); w11_h2_argmin(c3b, b23_1, k23_1, ks1);
    }
    {
        uint32_t c0a = __byte_perm(dpa,0u,0x4040u)*16u+BH2_3, c1a = __byte_perm(dpa,0u,0x4141u)*16u+BH2_3;
        uint32_t c2a = __byte_perm(dpa,0u,0x4242u)*16u+BH2_3, c3a = __byte_perm(dpa,0u,0x4343u)*16u+BH2_3;
        uint32_t c0b = __byte_perm(dpb,0u,0x4040u)*16u+BH2_3, c1b = __byte_perm(dpb,0u,0x4141u)*16u+BH2_3;
        uint32_t c2b = __byte_perm(dpb,0u,0x4242u)*16u+BH2_3, c3b = __byte_perm(dpb,0u,0x4343u)*16u+BH2_3;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
        w11_h2_argmin(c0a, b01_0, k01_0, 0x00060006u); w11_h2_argmin(c1a, b23_0, k23_0, 0x00060006u);
        w11_h2_argmin(c2a, b01_1, k01_1, 0x00060006u); w11_h2_argmin(c3a, b23_1, k23_1, 0x00060006u);
        w11_h2_argmin(c0b, b01_0, k01_0, 0x00070007u); w11_h2_argmin(c1b, b23_0, k23_0, 0x00070007u);
        w11_h2_argmin(c2b, b01_1, k01_1, 0x00070007u); w11_h2_argmin(c3b, b23_1, k23_1, 0x00070007u);
    }
    const uint32_t sh0  = w11_lds_u32(s_sh_off + (g << 2));
    const uint32_t sh1  = w11_lds_u32(s_sh_off + ((8u | g) << 2));
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1);
    const uint32_t sl_base = (b_w << 6) | (c_w << 3);
    // Zero-PRMT pre-splatted 64 KiB uint4 s_mid (swiz_b3_3s 1-way bank-free!)
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n0, g) << 4), make_uint4(
        __byte_perm(h0_0, h0_0, 0x1010u), __byte_perm(h0_0, h0_0, 0x3232u),
        __byte_perm(h0_1, h0_1, 0x1010u), __byte_perm(h0_1, h0_1, 0x3232u)));
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n1, g) << 4), make_uint4(
        __byte_perm(h1_0, h1_0, 0x1010u), __byte_perm(h1_0, h1_0, 0x3232u),
        __byte_perm(h1_1, h1_1, 0x1010u), __byte_perm(h1_1, h1_1, 0x3232u)));
    uint8_t* const sp0 = w11_lds_ptr(s_bp_off);
    if (sp0 != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        if (pk0_bt0 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pef);
        else               flush_bp_v13_planar_tail_n8<3>(sp0, pk0_bt0 & 0xFFFFu, s0_b, k01_0, k23_0, k01_1, k23_1, g, t_in, pef);
    }
}

__device__ __noinline__ void w12_b3_m32_fwd_3s_st12(
    uint32_t* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_off,
    uint32_t pk0_bt0,
    uint32_t x_lo)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t w_hi3    = warp_id >> 2;
    const uint32_t w_lo2_s1 = (warp_id & 3u) << 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 17>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    // st == 1 IN-PLACE: ZERO PRMTs + 2x K-unrolled 4-QMMA + lossless 3-bit stamp!
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));
        const uint32_t c_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t d0_w   = w_lo2_s1 | sub;
            const uint32_t d_base = (c_w << 14) | (x_lo << 6) | (d0_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0a = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            const uint32_t s_cd = s_mid_base + (((c_w << 6) | (d0_w << 3)) << 4);
            const uint32_t gd0  = g ^ d0_w;
            uint4 dpa, dpb;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(s_cd + (gd0 << 4)));
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(s_cd + 8192u + ((gd0 ^ 1u) << 4)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t bi = 0u; bi < 6u; bi += 2u) {
                const uint32_t ks0 = bi | (bi << 16);
                const uint32_t ks1 = ks0 | 0x00010001u;
                const uint32_t nb0 = bi + 2u, nb1 = bi + 3u;
                const uint32_t cb0a = b0a, cb0b = b0b;
                uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
                uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
                b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(s_cd + (nb0 << 13) + ((gd0 ^ nb0) << 4)));
                b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(s_cd + (nb1 << 13) + ((gd0 ^ nb1) << 4)));
                w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
                w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, ks0, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, ks0, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, ks0, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, ks0, M_KEEP3));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, ks1, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, ks1, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, ks1, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, ks1, M_KEEP3));
            }
            {
                uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
                uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
                w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
                w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, 0x00060006u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, 0x00060006u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, 0x00060006u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, 0x00060006u, M_KEEP3));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, 0x00070007u, M_KEEP3));
            }
            __syncwarp();
            const uint32_t sh0  = w11_lds_u32(s_sh_off + ((16u | g) << 2));
            const uint32_t sh1  = w11_lds_u32(s_sh_off + ((24u | g) << 2));
            const uint32_t h0_0 = w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410u) & M_KEEP3) | 0x00040004u, sh0);
            const uint32_t h0_1 = w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410u) & M_KEEP3) | 0x00040004u, sh1);
            const uint32_t h1_0 = w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632u) & M_KEEP3) | 0x00040004u, sh0);
            const uint32_t h1_1 = w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632u) & M_KEEP3) | 0x00040004u, sh1);
            const uint32_t cd_lo = (c_w << 3) | d0_w;
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n0 << 6) | cd_lo, g) << 4), make_uint4(
                __byte_perm(h0_0, h0_0, 0x1010u), __byte_perm(h0_0, h0_0, 0x3232u),
                __byte_perm(h0_1, h0_1, 0x1010u), __byte_perm(h0_1, h0_1, 0x3232u)));
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n1 << 6) | cd_lo, g) << 4), make_uint4(
                __byte_perm(h1_0, h1_0, 0x1010u), __byte_perm(h1_0, h1_0, 0x3232u),
                __byte_perm(h1_1, h1_1, 0x1010u), __byte_perm(h1_1, h1_1, 0x3232u)));
            uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 8u);
            if (sp1 != nullptr) {
                const uint32_t g8  = d_base >> 3;
                const uint64_t pef = v13_l2_policy_evict_first();
                if (pk0_bt0 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                else               flush_bp_v13_planar_tail_n8<3>(sp1, pk0_bt0 & 0xFFFFu, g8, b01_0, b23_0, b01_1, b23_1, g, t_in, pef);
            }
        }
    }
    __syncthreads();

    // st == 2: ZERO PRMTs + constant +1024 B stride + 2x K-unrolled 4-QMMA + 3-bit stamp!
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu;
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((128u | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((160u | lane_id) << 3));
        const uint32_t d0_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t d1_w   = w_lo2_s1 | sub;
            const uint32_t d_base = (x_lo << 9) | (d0_w << 6) | (d1_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0a = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s((d1_w << 6) | d0_w, g) << 4);
            uint4 dpa, dpb;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00060006u; ks += 0x00020002u) {
                const uint32_t ks1 = ks | 0x00010001u;
                const uint32_t cb0a = b0a, cb0b = b0b;
                uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
                uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
                b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
                b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
                sdp_off += 2048u;
                w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
                w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, ks,  M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, ks,  M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, ks,  M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, ks,  M_KEEP3));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, ks1, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, ks1, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, ks1, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, ks1, M_KEEP3));
            }
            {
                uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
                uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
                w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
                w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, 0x00060006u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, 0x00060006u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, 0x00060006u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, 0x00060006u, M_KEEP3));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, 0x00070007u, M_KEEP3));
            }
            const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410u), h0y = __byte_perm(b01_1, b23_1, 0x5410u);
            const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632u), h1y = __byte_perm(b01_1, b23_1, 0x7632u);
            mh0 = w11_h2_min(mh0, w11_h2_min(h0x, h1x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0y, h1y));
            const uint64_t pel = v13_l2_policy_evict_last();
            st_dp_na_el_u32(&dp_out[(size_t)(d_base | n0) * 8u + g], v18_h2pair_halfshift_to_e2m6<3>(h0x, h0y), pel);
            st_dp_na_el_u32(&dp_out[(size_t)(d_base | n1) * 8u + g], v18_h2pair_halfshift_to_e2m6<3>(h1x, h1y), pel);
            uint8_t* const sp2 = w11_lds_ptr(s_bp_off + 16u);
            if (sp2 != nullptr) {
                const uint32_t g8  = d_base >> 3;
                const uint64_t pef = v13_l2_policy_evict_first();
                if (pk0_bt0 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp2) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                else               flush_bp_v13_planar_tail_n8<3>(sp2, pk0_bt0 & 0xFFFFu, g8, b01_0, b23_0, b01_1, b23_1, g, t_in, pef);
            }
        }
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t em = v18_h2pair_halfshift_to_e2m6<3>(mh0, mh1);
        w11_atom_min_u32(s_lm_mq_off + ((g      ) << 2),  em        & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g +  8u) << 2), (em >>  8) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 16u) << 2), (em >> 16) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 24u) << 2), (em >> 24) & 0xFFu);
    }
}

__device__ __forceinline__ void w12_b3_m32_fwd_3s(
    const uint32_t* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_3s,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const* __restrict__ s_bp3,
    uint32_t pk0,
    uint32_t bt0)
{
    const uint32_t s_mid_base  = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t s_a_off     = (uint32_t)__cvta_generic_to_shared(s_a_flat);
    const uint32_t s_sh_off    = (uint32_t)__cvta_generic_to_shared(s_sh_3s);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_lm_mq_off = (uint32_t)__cvta_generic_to_shared(s_lm_mq);
    const uint32_t s_bp_off    = (uint32_t)__cvta_generic_to_shared(s_bp3);
    const uint32_t pk0_bt0     = (pk0 << 16) | (bt0 & 0xFFFFu);

    #pragma unroll 1
    for (uint32_t x_lo = blockIdx.x; x_lo < 256u; x_lo += gridDim.x) {
        w12_b3_m32_fwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, pk0_bt0, x_lo << 1);
        w12_b3_m32_fwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, pk0_bt0, (x_lo << 1) | 1u);
        __syncthreads();
        w12_b3_m32_fwd_3s_st12(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, pk0_bt0, x_lo);
        __syncthreads();
    }
}

__device__ __noinline__ void w12_b3_m32_bwd_3s_st0(
    const uint32_t* __restrict__ dp_in,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_bp_off,
    uint32_t x_mid_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t d0_w     = warp_id >> 2;
    const uint32_t d1_w     = ((warp_id & 3u) << 1) | (x_mid_sub & 1u);
    const uint32_t x_mid    = x_mid_sub >> 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_3 = v13_e2m6_bias_h2<3>();
    const uint64_t pol_ld = w12_dp_ld_policy<3>();

    const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));

    const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0((g << 17) | s_base, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    const uint32_t* dp_p = dp_in + (size_t)s_base * 8u + g;
    uint32_t dpa = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += 8u;
    uint32_t dpb = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x00060006u; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b, dwa = dpa, dwb = dpb;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpa = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += 8u;
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpb = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += 8u;
        uint32_t c0a = __byte_perm(dwa,0u,0x4040u)*16u+BH2_3, c1a = __byte_perm(dwa,0u,0x4141u)*16u+BH2_3;
        uint32_t c2a = __byte_perm(dwa,0u,0x4242u)*16u+BH2_3, c3a = __byte_perm(dwa,0u,0x4343u)*16u+BH2_3;
        uint32_t c0b = __byte_perm(dwb,0u,0x4040u)*16u+BH2_3, c1b = __byte_perm(dwb,0u,0x4141u)*16u+BH2_3;
        uint32_t c2b = __byte_perm(dwb,0u,0x4242u)*16u+BH2_3, c3b = __byte_perm(dwb,0u,0x4343u)*16u+BH2_3;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
        w11_h2_argmin(c0a, b01_0, k01_0, ks); w11_h2_argmin(c1a, b23_0, k23_0, ks);
        w11_h2_argmin(c2a, b01_1, k01_1, ks); w11_h2_argmin(c3a, b23_1, k23_1, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01_0, k01_0, ks1); w11_h2_argmin(c1b, b23_0, k23_0, ks1);
        w11_h2_argmin(c2b, b01_1, k01_1, ks1); w11_h2_argmin(c3b, b23_1, k23_1, ks1);
    }
    {
        uint32_t c0a = __byte_perm(dpa,0u,0x4040u)*16u+BH2_3, c1a = __byte_perm(dpa,0u,0x4141u)*16u+BH2_3;
        uint32_t c2a = __byte_perm(dpa,0u,0x4242u)*16u+BH2_3, c3a = __byte_perm(dpa,0u,0x4343u)*16u+BH2_3;
        uint32_t c0b = __byte_perm(dpb,0u,0x4040u)*16u+BH2_3, c1b = __byte_perm(dpb,0u,0x4141u)*16u+BH2_3;
        uint32_t c2b = __byte_perm(dpb,0u,0x4242u)*16u+BH2_3, c3b = __byte_perm(dpb,0u,0x4343u)*16u+BH2_3;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
        w11_h2_argmin(c0a, b01_0, k01_0, 0x00060006u); w11_h2_argmin(c1a, b23_0, k23_0, 0x00060006u);
        w11_h2_argmin(c2a, b01_1, k01_1, 0x00060006u); w11_h2_argmin(c3a, b23_1, k23_1, 0x00060006u);
        w11_h2_argmin(c0b, b01_0, k01_0, 0x00070007u); w11_h2_argmin(c1b, b23_0, k23_0, 0x00070007u);
        w11_h2_argmin(c2b, b01_1, k01_1, 0x00070007u); w11_h2_argmin(c3b, b23_1, k23_1, 0x00070007u);
    }
    const uint32_t sh0  = w11_lds_u32(s_sh_off + (g << 2));
    const uint32_t sh1  = w11_lds_u32(s_sh_off + ((8u | g) << 2));
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1);
    const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n0, g) << 4), make_uint4(
        __byte_perm(h0_0, h0_0, 0x1010u), __byte_perm(h0_0, h0_0, 0x3232u),
        __byte_perm(h0_1, h0_1, 0x1010u), __byte_perm(h0_1, h0_1, 0x3232u)));
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n1, g) << 4), make_uint4(
        __byte_perm(h1_0, h1_0, 0x1010u), __byte_perm(h1_0, h1_0, 0x3232u),
        __byte_perm(h1_1, h1_1, 0x1010u), __byte_perm(h1_1, h1_1, 0x3232u)));
    uint8_t* const sp0 = w11_lds_ptr(s_bp_off);
    if (sp0 != nullptr) {
        const uint32_t g8  = (x_mid << 6) | (d0_w << 3) | d1_w;
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef);
    }
}

template <bool IS_LAST = false>
__device__ __noinline__ void w12_b3_m32_bwd_3s_st12(
    uint32_t* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_off,
    uint32_t x_mid,
    const uint32_t* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t w_hi3    = warp_id >> 2;
    const uint32_t w_lo2_s1 = (warp_id & 3u) << 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    // st == 1 IN-PLACE: ZERO PRMTs + 2x K-unrolled 4-QMMA + 3-bit stamp!
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));
        const uint32_t d0_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c_w    = w_lo2_s1 | sub;
            const uint32_t e_init = (g << 17) | (c_w << 14) | (x_mid << 6) | (d0_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0a = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            const uint32_t s_dc = s_mid_base + (((d0_w << 6) | (c_w << 3)) << 4);
            const uint32_t gc   = g ^ c_w;
            uint4 dpa, dpb;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(s_dc + (gc << 4)));
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(s_dc + 8192u + ((gc ^ 1u) << 4)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t d1_i = 0u; d1_i < 6u; d1_i += 2u) {
                const uint32_t ks0 = d1_i | (d1_i << 16);
                const uint32_t ks1 = ks0 | 0x00010001u;
                const uint32_t nd0 = d1_i + 2u, nd1 = d1_i + 3u;
                const uint32_t cb0a = b0a, cb0b = b0b;
                uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
                uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
                b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(s_dc + (nd0 << 13) + ((gc ^ nd0) << 4)));
                b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(s_dc + (nd1 << 13) + ((gc ^ nd1) << 4)));
                w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
                w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, ks0, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, ks0, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, ks0, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, ks0, M_KEEP3));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, ks1, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, ks1, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, ks1, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, ks1, M_KEEP3));
            }
            {
                uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
                uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
                w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
                w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, 0x00060006u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, 0x00060006u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, 0x00060006u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, 0x00060006u, M_KEEP3));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, 0x00070007u, M_KEEP3));
            }
            __syncwarp();
            const uint32_t sh0  = w11_lds_u32(s_sh_off + ((16u | g) << 2));
            const uint32_t sh1  = w11_lds_u32(s_sh_off + ((24u | g) << 2));
            const uint32_t h0_0 = w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410u) & M_KEEP3) | 0x00040004u, sh0);
            const uint32_t h0_1 = w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410u) & M_KEEP3) | 0x00040004u, sh1);
            const uint32_t h1_0 = w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632u) & M_KEEP3) | 0x00040004u, sh0);
            const uint32_t h1_1 = w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632u) & M_KEEP3) | 0x00040004u, sh1);
            const uint32_t dc_lo = (d0_w << 3) | c_w;
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n0 << 6) | dc_lo, g) << 4), make_uint4(
                __byte_perm(h0_0, h0_0, 0x1010u), __byte_perm(h0_0, h0_0, 0x3232u),
                __byte_perm(h0_1, h0_1, 0x1010u), __byte_perm(h0_1, h0_1, 0x3232u)));
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n1 << 6) | dc_lo, g) << 4), make_uint4(
                __byte_perm(h1_0, h1_0, 0x1010u), __byte_perm(h1_0, h1_0, 0x3232u),
                __byte_perm(h1_1, h1_1, 0x1010u), __byte_perm(h1_1, h1_1, 0x3232u)));
            uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 8u);
            if (sp1 != nullptr) {
                const uint32_t g8  = (c_w << 11) | (x_mid << 3) | d0_w;
                const uint64_t pef = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            }
        }
    }
    __syncthreads();

    // st == 2: ZERO PRMTs + constant +1024 B stride + 2x K-unrolled 4-QMMA + fused IS_LAST!
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu;
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((128u | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((160u | lane_id) << 3));
        const uint32_t b_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c_w    = w_lo2_s1 | sub;
            const uint32_t e_init = (g << 17) | (b_w << 14) | (c_w << 11) | (x_mid << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0a = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s((b_w << 6) | c_w, g) << 4);
            uint4 dpa, dpb;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00060006u; ks += 0x00020002u) {
                const uint32_t ks1 = ks | 0x00010001u;
                const uint32_t cb0a = b0a, cb0b = b0b;
                uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
                uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
                b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
                b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+1024];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
                sdp_off += 2048u;
                w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
                w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, ks,  M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, ks,  M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, ks,  M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, ks,  M_KEEP3));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, ks1, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, ks1, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, ks1, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, ks1, M_KEEP3));
            }
            {
                uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
                uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
                w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
                w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, 0x00060006u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, 0x00060006u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, 0x00060006u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, 0x00060006u, M_KEEP3));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, 0x00070007u, M_KEEP3));
            }
            const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410u), h0y = __byte_perm(b01_1, b23_1, 0x5410u);
            const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632u), h1y = __byte_perm(b01_1, b23_1, 0x7632u);
            const uint32_t g8  = (b_w << 11) | (c_w << 8) | x_mid;
            const uint32_t st0 = (n0 << 14) | g8;
            const uint32_t st1 = (n1 << 14) | g8;
            const uint64_t pel = v13_l2_policy_evict_last();
            const uint64_t pef = v13_l2_policy_evict_first();
            if constexpr (IS_LAST) {
                const uint32_t dpf0 = w12_ld_dp_last_u32(&dp_f_in[(size_t)st0 * 8u + g], pef);
                const uint32_t dpf1 = w12_ld_dp_last_u32(&dp_f_in[(size_t)st1 * 8u + g], pef);
                uint32_t t0x, t0y, t1x, t1y;
                st_dp_na_el_u32(&dp_out[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u2<3>(h0x, h0y, dpf0, t0x, t0y), pel);
                st_dp_na_el_u32(&dp_out[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u2<3>(h1x, h1y, dpf1, t1x, t1y), pel);
                mh0 = w11_h2_min(mh0, w11_h2_min(t0x, t1x)); mh1 = w11_h2_min(mh1, w11_h2_min(t0y, t1y));
            } else {
                st_dp_na_el_u32(&dp_out[(size_t)st0 * 8u + g], v18_h2pair_halfshift_to_e2m6<3>(h0x, h0y), pel);
                st_dp_na_el_u32(&dp_out[(size_t)st1 * 8u + g], v18_h2pair_halfshift_to_e2m6<3>(h1x, h1y), pel);
                mh0 = w11_h2_min(mh0, w11_h2_min(h0x, h1x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0y, h1y));
            }
            uint8_t* const sp2 = w11_lds_ptr(s_bp_off + 16u);
            if (sp2 != nullptr) {
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp2) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            }
        }
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t em = IS_LAST ? v16_tot2b_h2pair_to_e2m6<3>(mh0, mh1)
                                    : v18_h2pair_halfshift_to_e2m6<3>(mh0, mh1);
        w11_atom_min_u32(s_lm_mq_off + ((g      ) << 2),  em        & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g +  8u) << 2), (em >>  8) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 16u) << 2), (em >> 16) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 24u) << 2), (em >> 24) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __forceinline__ void w12_b3_m32_bwd_3s(
    const uint32_t* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_3s,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const* __restrict__ s_bp3,
    const uint32_t* __restrict__ dp_f_in = nullptr)
{
    const uint32_t s_mid_base  = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t s_a_off     = (uint32_t)__cvta_generic_to_shared(s_a_flat);
    const uint32_t s_sh_off    = (uint32_t)__cvta_generic_to_shared(s_sh_3s);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_lm_mq_off = (uint32_t)__cvta_generic_to_shared(s_lm_mq);
    const uint32_t s_bp_off    = (uint32_t)__cvta_generic_to_shared(s_bp3);

    #pragma unroll 1
    for (uint32_t x_mid = blockIdx.x; x_mid < 256u; x_mid += gridDim.x) {
        w12_b3_m32_bwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, x_mid << 1);
        w12_b3_m32_bwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, (x_mid << 1) | 1u);
        __syncthreads();
        w12_b3_m32_bwd_3s_st12<IS_LAST>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, x_mid, dp_f_in);
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 3B. B=4 M=32 / Wave-6 M-Split Zero-PRMT 2-Step QMMA.16816
//   - IS_W6_SPLIT == true : Wave-6 M-split (32 CTAs x 32t) inside W=1 M=64
//                           (uint32_t view of uint2 DP: stride 16 u32/state)
//   - IS_W6_SPLIT == false: Standalone rem==32 dp_mode==10 (2.0 MiB/bank x 3 = 6 MiB!)
//   - 32 KiB pre-splatted uint4 s_mid (swiz_col) -> ZERO PRMTs on st1!
//   - 2x K-unrolled (4 pipelined QMMAs/iter) hides 29-cyc QMMA latency!
// ----------------------------------------------------------------------------

template <bool IS_W6_SPLIT>
__device__ __noinline__ void w12_b4_m32_fwd_st0(
    const uint32_t* __restrict__ dp_in,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_bp_sp_off,
    uint32_t s_bp_pk_off,
    uint32_t s_bp_bt_off,
    uint32_t item_half)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t half     = IS_W6_SPLIT ? (item_half & 1u) : 0u;
    const uint32_t x_lo     = IS_W6_SPLIT ? (item_half >> 1) : item_half;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 16>(t_in, D_LO, D_HI);
    constexpr size_t   DP_STEP = (size_t)(1u << 12) * (IS_W6_SPLIT ? 16u : 8u);
    constexpr uint32_t BH2_4   = v13_e2m6_bias_h2<4>();
    const uint64_t pol_ld = w12_dp_ld_policy<4>();

    const uint32_t a_h = s_a_off + (half << 9);
    const uint2 af0 = w11_lds_u64(a_h + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_h + ((32u | lane_id) << 3));
    const uint32_t db = (w_e << 12) | (x_lo << 4) | (hn_e << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(db | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    const uint32_t s0_b = (w_e << 8) | x_lo;
    const uint32_t* dp_p = IS_W6_SPLIT
        ? (dp_in + (size_t)s0_b * 16u + (g << 1) + half)
        : (dp_in + (size_t)s0_b * 8u  + g);
    uint32_t dpa = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t dpb = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000E000Eu; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b, dwa = dpa, dwb = dpb;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpa = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpb = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
        uint32_t c0a = __byte_perm(dwa,0u,0x4040u)*16u+BH2_4, c1a = __byte_perm(dwa,0u,0x4141u)*16u+BH2_4;
        uint32_t c2a = __byte_perm(dwa,0u,0x4242u)*16u+BH2_4, c3a = __byte_perm(dwa,0u,0x4343u)*16u+BH2_4;
        uint32_t c0b = __byte_perm(dwb,0u,0x4040u)*16u+BH2_4, c1b = __byte_perm(dwb,0u,0x4141u)*16u+BH2_4;
        uint32_t c2b = __byte_perm(dwb,0u,0x4242u)*16u+BH2_4, c3b = __byte_perm(dwb,0u,0x4343u)*16u+BH2_4;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
        w11_h2_argmin(c0a, b01_0, k01_0, ks); w11_h2_argmin(c1a, b23_0, k23_0, ks);
        w11_h2_argmin(c2a, b01_1, k01_1, ks); w11_h2_argmin(c3a, b23_1, k23_1, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01_0, k01_0, ks1); w11_h2_argmin(c1b, b23_0, k23_0, ks1);
        w11_h2_argmin(c2b, b01_1, k01_1, ks1); w11_h2_argmin(c3b, b23_1, k23_1, ks1);
    }
    {
        uint32_t c0a = __byte_perm(dpa,0u,0x4040u)*16u+BH2_4, c1a = __byte_perm(dpa,0u,0x4141u)*16u+BH2_4;
        uint32_t c2a = __byte_perm(dpa,0u,0x4242u)*16u+BH2_4, c3a = __byte_perm(dpa,0u,0x4343u)*16u+BH2_4;
        uint32_t c0b = __byte_perm(dpb,0u,0x4040u)*16u+BH2_4, c1b = __byte_perm(dpb,0u,0x4141u)*16u+BH2_4;
        uint32_t c2b = __byte_perm(dpb,0u,0x4242u)*16u+BH2_4, c3b = __byte_perm(dpb,0u,0x4343u)*16u+BH2_4;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
        w11_h2_argmin(c0a, b01_0, k01_0, 0x000E000Eu); w11_h2_argmin(c1a, b23_0, k23_0, 0x000E000Eu);
        w11_h2_argmin(c2a, b01_1, k01_1, 0x000E000Eu); w11_h2_argmin(c3a, b23_1, k23_1, 0x000E000Eu);
        w11_h2_argmin(c0b, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(c1b, b23_0, k23_0, 0x000F000Fu);
        w11_h2_argmin(c2b, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(c3b, b23_1, k23_1, 0x000F000Fu);
    }
    const uint32_t sh_h = s_sh_off + (half << 6);
    const uint32_t sh0  = w11_lds_u32(sh_h + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_h + ((8u | g) << 2));
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1);
    const uint32_t mb   = (w_e << 4) | (hn_e << 3);
    // 32 KiB Zero-PRMT pre-splatted uint4 s_mid (single STS.128 / single LDS.128!)
    w11_sts_u128(s_mid_base + (swiz_col(mb + n0, g) << 4), make_uint4(
        __byte_perm(h0_0, h0_0, 0x1010u), __byte_perm(h0_0, h0_0, 0x3232u),
        __byte_perm(h0_1, h0_1, 0x1010u), __byte_perm(h0_1, h0_1, 0x3232u)));
    w11_sts_u128(s_mid_base + (swiz_col(mb + n1, g) << 4), make_uint4(
        __byte_perm(h1_0, h1_0, 0x1010u), __byte_perm(h1_0, h1_0, 0x3232u),
        __byte_perm(h1_1, h1_1, 0x1010u), __byte_perm(h1_1, h1_1, 0x3232u)));
    uint8_t* const sp = w11_lds_ptr(s_bp_sp_off + (half << 3));
    if (sp != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        uint32_t pk; asm("ld.shared.u8 %0, [%1];" : "=r"(pk) : "r"(s_bp_pk_off + half));
        if (pk) flush_bp_v13_pack32_n8_b4_cs(sp, db >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
        else    flush_bp_v13_planar_tail_n8<4>(sp, w11_lds_u32(s_bp_bt_off + (half << 2)), db >> 3, k01_0, k23_0, k01_1, k23_1, g, t_in, pef);
    }
}

template <bool IS_W6_SPLIT>
__device__ __noinline__ void w12_b4_m32_fwd_st1(
    uint32_t* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_sp_off,
    uint32_t s_bp_pk_off,
    uint32_t s_bp_bt_off,
    uint32_t item_half)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t half     = IS_W6_SPLIT ? (item_half & 1u) : 0u;
    const uint32_t x_lo     = IS_W6_SPLIT ? (item_half >> 1) : item_half;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 16>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP4 = 0xFFF0FFF0u;

    const uint32_t a_h = s_a_off + 1024u + (half << 9);
    const uint2 af0 = w11_lds_u64(a_h + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_h + ((32u | lane_id) << 3));
    const uint32_t db = (x_lo << 8) | (w_e << 4) | (hn_e << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(db | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    uint32_t sdp_off = s_mid_base + (swiz_col(w_e, g) << 4);
    uint4 dpa, dpb;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2048];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
    sdp_off += 4096u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000E000Eu; ks += 0x00020002u) {
        const uint32_t ks1 = ks | 0x00010001u;
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
        uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2048];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
        sdp_off += 4096u;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
        if constexpr (W11_B4_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, ks,  M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, ks,  M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, ks,  M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, ks,  M_KEEP4));
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, ks1, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, ks1, M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, ks1, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, ks1, M_KEEP4));
        } else {
            w11_h2_argmin(c0a, b01_0, k01_0, ks);  w11_h2_argmin(c1a, b23_0, k23_0, ks);
            w11_h2_argmin(c2a, b01_1, k01_1, ks);  w11_h2_argmin(c3a, b23_1, k23_1, ks);
            w11_h2_argmin(c0b, b01_0, k01_0, ks1); w11_h2_argmin(c1b, b23_0, k23_0, ks1);
            w11_h2_argmin(c2b, b01_1, k01_1, ks1); w11_h2_argmin(c3b, b23_1, k23_1, ks1);
        }
    }
    {
        uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
        uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
        if constexpr (W11_B4_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, 0x000E000Eu, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, 0x000E000Eu, M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, 0x000E000Eu, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, 0x000E000Eu, M_KEEP4));
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, 0x000F000Fu, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, 0x000F000Fu, M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, 0x000F000Fu, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, 0x000F000Fu, M_KEEP4));
        } else {
            w11_h2_argmin(c0a, b01_0, k01_0, 0x000E000Eu); w11_h2_argmin(c1a, b23_0, k23_0, 0x000E000Eu);
            w11_h2_argmin(c2a, b01_1, k01_1, 0x000E000Eu); w11_h2_argmin(c3a, b23_1, k23_1, 0x000E000Eu);
            w11_h2_argmin(c0b, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(c1b, b23_0, k23_0, 0x000F000Fu);
            w11_h2_argmin(c2b, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(c3b, b23_1, k23_1, 0x000F000Fu);
        }
    }
    uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410u), h0y = __byte_perm(b01_1, b23_1, 0x5410u);
    uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632u), h1y = __byte_perm(b01_1, b23_1, 0x7632u);
    if constexpr (W11_B4_ST1_STAMP == 0) {
        const uint32_t sh_h = s_sh_off + 128u + (half << 6);
        const uint32_t sh0  = w11_lds_u32(sh_h + (g << 2));
        const uint32_t sh1  = w11_lds_u32(sh_h + ((8u | g) << 2));
        h0x = w11_h2_add(h0x, sh0); h0y = w11_h2_add(h0y, sh1);
        h1x = w11_h2_add(h1x, sh0); h1y = w11_h2_add(h1y, sh1);
    }
    const size_t idx0 = IS_W6_SPLIT ? ((size_t)(db + n0) * 16u + (g << 1) + half) : ((size_t)(db + n0) * 8u + g);
    const size_t idx1 = IS_W6_SPLIT ? ((size_t)(db + n1) * 16u + (g << 1) + half) : ((size_t)(db + n1) * 8u + g);
    const uint64_t pel = v13_l2_policy_evict_last();
    if constexpr (W11_B4_ST1_STAMP != 0) {
        st_dp_na_el_u32(&dp_out[idx0], v18_h2pair_halfshift_to_e2m6<4>(h0x, h0y), pel);
        st_dp_na_el_u32(&dp_out[idx1], v18_h2pair_halfshift_to_e2m6<4>(h1x, h1y), pel);
    } else {
        st_dp_na_el_u32(&dp_out[idx0], h2pair_to_e2m6<4>(h0x, h0y), pel);
        st_dp_na_el_u32(&dp_out[idx1], h2pair_to_e2m6<4>(h1x, h1y), pel);
    }
    uint8_t* const sp = w11_lds_ptr(s_bp_sp_off + 32u + (half << 3));
    if (sp != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        const uint32_t rk01_0 = (W11_B4_ST1_STAMP != 0) ? b01_0 : k01_0;
        const uint32_t rk23_0 = (W11_B4_ST1_STAMP != 0) ? b23_0 : k23_0;
        const uint32_t rk01_1 = (W11_B4_ST1_STAMP != 0) ? b01_1 : k01_1;
        const uint32_t rk23_1 = (W11_B4_ST1_STAMP != 0) ? b23_1 : k23_1;
        uint32_t pk; asm("ld.shared.u8 %0, [%1];" : "=r"(pk) : "r"(s_bp_pk_off + half));
        if (pk) flush_bp_v13_pack32_n8_b4_cs(sp, db >> 3, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
        else    flush_bp_v13_planar_tail_n8<4>(sp, w11_lds_u32(s_bp_bt_off + (half << 2)), db >> 3, rk01_0, rk23_0, rk01_1, rk23_1, g, t_in, pef);
    }
    uint32_t mh0 = w11_h2_min(h0x, h1x), mh1 = w11_h2_min(h0y, h1y);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t em  = (W11_B4_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<4>(mh0, mh1) : h2pair_to_e2m6<4>(mh0, mh1);
        const uint32_t off = s_lm_mq_off + (half << 7);
        w11_atom_min_u32(off + ((g      ) << 2),  em        & 0xFFu);
        w11_atom_min_u32(off + ((g +  8u) << 2), (em >>  8) & 0xFFu);
        w11_atom_min_u32(off + ((g + 16u) << 2), (em >> 16) & 0xFFu);
        w11_atom_min_u32(off + ((g + 24u) << 2), (em >> 24) & 0xFFu);
    }
}

__device__ __forceinline__ void w12_b4_m32_fwd_2s(
    const uint32_t* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_b4,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint8_t* __restrict__ s_bp_pack,
    const uint32_t* __restrict__ s_bp_bt)
{
    const uint32_t s_mid_base  = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t s_a_off     = (uint32_t)__cvta_generic_to_shared(s_a_flat);
    const uint32_t s_sh_off    = (uint32_t)__cvta_generic_to_shared(s_sh_b4);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_lm_mq_off = (uint32_t)__cvta_generic_to_shared(s_lm_mq);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t s_bp_pk_off = (uint32_t)__cvta_generic_to_shared(s_bp_pack);
    const uint32_t s_bp_bt_off = (uint32_t)__cvta_generic_to_shared(s_bp_bt);
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < 256u; item += gridDim.x) {
        w12_b4_m32_fwd_st0<false>(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item);
        __syncthreads();
        w12_b4_m32_fwd_st1<false>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item);
        __syncthreads();
    }
}

template <bool IS_W6_SPLIT>
__device__ __noinline__ void w12_b4_m32_bwd_st0(
    const uint32_t* __restrict__ dp_in,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_bp_sp_off,
    uint32_t item_half)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t half     = IS_W6_SPLIT ? (item_half & 1u) : 0u;
    const uint32_t x_mid    = IS_W6_SPLIT ? (item_half >> 1) : item_half;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr size_t   DP_STEP = IS_W6_SPLIT ? 16u : 8u;
    constexpr uint32_t BH2_4   = v13_e2m6_bias_h2<4>();
    const uint64_t pol_ld = w12_dp_ld_policy<4>();

    const uint32_t a_h = s_a_off + (half << 9);
    const uint2 af0 = w11_lds_u64(a_h + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_h + ((32u | lane_id) << 3));
    const uint32_t s_base = (x_mid << 8) | (w_e << 4);
    const uint32_t e_init = (((hn_e << 3) | g) << 16) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    const uint32_t* dp_p = IS_W6_SPLIT
        ? (dp_in + (size_t)s_base * 16u + (g << 1) + half)
        : (dp_in + (size_t)s_base * 8u  + g);
    uint32_t dpa = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t dpb = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000E000Eu; ks += 0x00020002u) {
        const uint32_t cb0a = b0a, cb0b = b0b, dwa = dpa, dwb = dpb;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpa = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dpb = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
        uint32_t c0a = __byte_perm(dwa,0u,0x4040u)*16u+BH2_4, c1a = __byte_perm(dwa,0u,0x4141u)*16u+BH2_4;
        uint32_t c2a = __byte_perm(dwa,0u,0x4242u)*16u+BH2_4, c3a = __byte_perm(dwa,0u,0x4343u)*16u+BH2_4;
        uint32_t c0b = __byte_perm(dwb,0u,0x4040u)*16u+BH2_4, c1b = __byte_perm(dwb,0u,0x4141u)*16u+BH2_4;
        uint32_t c2b = __byte_perm(dwb,0u,0x4242u)*16u+BH2_4, c3b = __byte_perm(dwb,0u,0x4343u)*16u+BH2_4;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
        w11_h2_argmin(c0a, b01_0, k01_0, ks); w11_h2_argmin(c1a, b23_0, k23_0, ks);
        w11_h2_argmin(c2a, b01_1, k01_1, ks); w11_h2_argmin(c3a, b23_1, k23_1, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01_0, k01_0, ks1); w11_h2_argmin(c1b, b23_0, k23_0, ks1);
        w11_h2_argmin(c2b, b01_1, k01_1, ks1); w11_h2_argmin(c3b, b23_1, k23_1, ks1);
    }
    {
        uint32_t c0a = __byte_perm(dpa,0u,0x4040u)*16u+BH2_4, c1a = __byte_perm(dpa,0u,0x4141u)*16u+BH2_4;
        uint32_t c2a = __byte_perm(dpa,0u,0x4242u)*16u+BH2_4, c3a = __byte_perm(dpa,0u,0x4343u)*16u+BH2_4;
        uint32_t c0b = __byte_perm(dpb,0u,0x4040u)*16u+BH2_4, c1b = __byte_perm(dpb,0u,0x4141u)*16u+BH2_4;
        uint32_t c2b = __byte_perm(dpb,0u,0x4242u)*16u+BH2_4, c3b = __byte_perm(dpb,0u,0x4343u)*16u+BH2_4;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
        w11_h2_argmin(c0a, b01_0, k01_0, 0x000E000Eu); w11_h2_argmin(c1a, b23_0, k23_0, 0x000E000Eu);
        w11_h2_argmin(c2a, b01_1, k01_1, 0x000E000Eu); w11_h2_argmin(c3a, b23_1, k23_1, 0x000E000Eu);
        w11_h2_argmin(c0b, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(c1b, b23_0, k23_0, 0x000F000Fu);
        w11_h2_argmin(c2b, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(c3b, b23_1, k23_1, 0x000F000Fu);
    }
    const uint32_t sh_h = s_sh_off + (half << 6);
    const uint32_t sh0  = w11_lds_u32(sh_h + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_h + ((8u | g) << 2));
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1);
    const uint32_t r0   = (w_e << 4) | (hn_e << 3) | n0;
    const uint32_t r1   = (w_e << 4) | (hn_e << 3) | n1;
    w11_sts_u128(s_mid_base + (swiz_col(r0, g) << 4), make_uint4(
        __byte_perm(h0_0, h0_0, 0x1010u), __byte_perm(h0_0, h0_0, 0x3232u),
        __byte_perm(h0_1, h0_1, 0x1010u), __byte_perm(h0_1, h0_1, 0x3232u)));
    w11_sts_u128(s_mid_base + (swiz_col(r1, g) << 4), make_uint4(
        __byte_perm(h1_0, h1_0, 0x1010u), __byte_perm(h1_0, h1_0, 0x3232u),
        __byte_perm(h1_1, h1_1, 0x1010u), __byte_perm(h1_1, h1_1, 0x3232u)));
    uint8_t* const bp0 = w11_lds_ptr(s_bp_sp_off + (half << 3));
    if (bp0 != nullptr) {
        const uint32_t g8  = (((x_mid << 4) | w_e) << 1) | hn_e;
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v13_pack32_n8_b4_cs(bp0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
    }
}

template <bool IS_LAST, bool IS_W6_SPLIT>
__device__ __noinline__ void w12_b4_m32_bwd_st1(
    uint32_t* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_sp_off,
    uint32_t item_half,
    const uint32_t* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t half     = IS_W6_SPLIT ? (item_half & 1u) : 0u;
    const uint32_t x_mid    = IS_W6_SPLIT ? (item_half >> 1) : item_half;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP4 = 0xFFF0FFF0u;

    const uint32_t a_h = s_a_off + 1024u + (half << 9);
    const uint2 af0 = w11_lds_u64(a_h + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_h + ((32u | lane_id) << 3));
    const uint32_t e_init = (((hn_e << 3) | g) << 16) | (w_e << 12) | (x_mid << 4);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
    uint32_t sdp_off = s_mid_base + (swiz_col(w_e, g) << 4);
    uint4 dpa, dpb;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2048];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
    sdp_off += 4096u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000E000Eu; ks += 0x00020002u) {
        const uint32_t ks1 = ks | 0x00010001u;
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
        uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
        b0a = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
        b0b = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2048];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
        sdp_off += 4096u;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
        if constexpr (W11_B4_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, ks,  M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, ks,  M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, ks,  M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, ks,  M_KEEP4));
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, ks1, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, ks1, M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, ks1, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, ks1, M_KEEP4));
        } else {
            w11_h2_argmin(c0a, b01_0, k01_0, ks);  w11_h2_argmin(c1a, b23_0, k23_0, ks);
            w11_h2_argmin(c2a, b01_1, k01_1, ks);  w11_h2_argmin(c3a, b23_1, k23_1, ks);
            w11_h2_argmin(c0b, b01_0, k01_0, ks1); w11_h2_argmin(c1b, b23_0, k23_0, ks1);
            w11_h2_argmin(c2b, b01_1, k01_1, ks1); w11_h2_argmin(c3b, b23_1, k23_1, ks1);
        }
    }
    {
        uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
        uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, b0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, b0b);
        if constexpr (W11_B4_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0a, 0x000E000Eu, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1a, 0x000E000Eu, M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2a, 0x000E000Eu, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3a, 0x000E000Eu, M_KEEP4));
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0b, 0x000F000Fu, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1b, 0x000F000Fu, M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2b, 0x000F000Fu, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3b, 0x000F000Fu, M_KEEP4));
        } else {
            w11_h2_argmin(c0a, b01_0, k01_0, 0x000E000Eu); w11_h2_argmin(c1a, b23_0, k23_0, 0x000E000Eu);
            w11_h2_argmin(c2a, b01_1, k01_1, 0x000E000Eu); w11_h2_argmin(c3a, b23_1, k23_1, 0x000E000Eu);
            w11_h2_argmin(c0b, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(c1b, b23_0, k23_0, 0x000F000Fu);
            w11_h2_argmin(c2b, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(c3b, b23_1, k23_1, 0x000F000Fu);
        }
    }
    uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410u), h0y = __byte_perm(b01_1, b23_1, 0x5410u);
    uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632u), h1y = __byte_perm(b01_1, b23_1, 0x7632u);
    if constexpr (W11_B4_ST1_STAMP == 0) {
        const uint32_t sh_h = s_sh_off + 128u + (half << 6);
        const uint32_t sh0  = w11_lds_u32(sh_h + (g << 2));
        const uint32_t sh1  = w11_lds_u32(sh_h + ((8u | g) << 2));
        h0x = w11_h2_add(h0x, sh0); h0y = w11_h2_add(h0y, sh1);
        h1x = w11_h2_add(h1x, sh0); h1y = w11_h2_add(h1y, sh1);
    }
    const uint32_t u0  = (hn_e << 3) | n0, u1 = (hn_e << 3) | n1;
    const uint32_t st0 = (u0 << 12) | (w_e << 8) | x_mid;
    const uint32_t st1 = (u1 << 12) | (w_e << 8) | x_mid;
    const size_t idx0  = IS_W6_SPLIT ? ((size_t)st0 * 16u + (g << 1) + half) : ((size_t)st0 * 8u + g);
    const size_t idx1  = IS_W6_SPLIT ? ((size_t)st1 * 16u + (g << 1) + half) : ((size_t)st1 * 8u + g);
    const uint64_t pel = v13_l2_policy_evict_last();
    const uint64_t pef = v13_l2_policy_evict_first();
    uint32_t mh0, mh1;
    if constexpr (IS_LAST) {
        const uint32_t dpf0 = w12_ld_dp_last_u32(&dp_f_in[idx0], pef);
        const uint32_t dpf1 = w12_ld_dp_last_u32(&dp_f_in[idx1], pef);
        uint32_t t0x, t0y, t1x, t1y;
        if constexpr (W11_B4_ST1_STAMP != 0) {
            st_dp_na_el_u32(&dp_out[idx0], v18_bwd_fuse_last_dp_tot_halfshift_u2<4>(h0x, h0y, dpf0, t0x, t0y), pel);
            st_dp_na_el_u32(&dp_out[idx1], v18_bwd_fuse_last_dp_tot_halfshift_u2<4>(h1x, h1y, dpf1, t1x, t1y), pel);
        } else {
            st_dp_na_el_u32(&dp_out[idx0], v16_bwd_fuse_last_dp_tot_u2<4, false>(h0x, h0y, dpf0, t0x, t0y), pel);
            st_dp_na_el_u32(&dp_out[idx1], v16_bwd_fuse_last_dp_tot_u2<4, false>(h1x, h1y, dpf1, t1x, t1y), pel);
        }
        mh0 = w11_h2_min(t0x, t1x); mh1 = w11_h2_min(t0y, t1y);
    } else {
        if constexpr (W11_B4_ST1_STAMP != 0) {
            st_dp_na_el_u32(&dp_out[idx0], v18_h2pair_halfshift_to_e2m6<4>(h0x, h0y), pel);
            st_dp_na_el_u32(&dp_out[idx1], v18_h2pair_halfshift_to_e2m6<4>(h1x, h1y), pel);
        } else {
            st_dp_na_el_u32(&dp_out[idx0], h2pair_to_e2m6<4>(h0x, h0y), pel);
            st_dp_na_el_u32(&dp_out[idx1], h2pair_to_e2m6<4>(h1x, h1y), pel);
        }
        mh0 = w11_h2_min(h0x, h1x); mh1 = w11_h2_min(h0y, h1y);
    }
    uint8_t* const bp1 = w11_lds_ptr(s_bp_sp_off + 32u + (half << 3));
    if (bp1 != nullptr) {
        const uint32_t g8     = (((w_e << 8) | x_mid) << 1) | hn_e;
        const uint32_t rk01_0 = (W11_B4_ST1_STAMP != 0) ? b01_0 : k01_0;
        const uint32_t rk23_0 = (W11_B4_ST1_STAMP != 0) ? b23_0 : k23_0;
        const uint32_t rk01_1 = (W11_B4_ST1_STAMP != 0) ? b01_1 : k01_1;
        const uint32_t rk23_1 = (W11_B4_ST1_STAMP != 0) ? b23_1 : k23_1;
        flush_bp_v13_pack32_n8_b4_cs(bp1, g8, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t em  = IS_LAST
            ? v16_tot2b_h2pair_to_e2m6<4>(mh0, mh1)
            : ((W11_B4_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<4>(mh0, mh1) : h2pair_to_e2m6<4>(mh0, mh1));
        const uint32_t off = s_lm_mq_off + (half << 7);
        w11_atom_min_u32(off + ((g      ) << 2),  em        & 0xFFu);
        w11_atom_min_u32(off + ((g +  8u) << 2), (em >>  8) & 0xFFu);
        w11_atom_min_u32(off + ((g + 16u) << 2), (em >> 16) & 0xFFu);
        w11_atom_min_u32(off + ((g + 24u) << 2), (em >> 24) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __forceinline__ void w12_b4_m32_bwd_2s(
    const uint32_t* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_b4,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint32_t* __restrict__ dp_f_in = nullptr)
{
    const uint32_t s_mid_base  = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t s_a_off     = (uint32_t)__cvta_generic_to_shared(s_a_flat);
    const uint32_t s_sh_off    = (uint32_t)__cvta_generic_to_shared(s_sh_b4);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_lm_mq_off = (uint32_t)__cvta_generic_to_shared(s_lm_mq);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < 256u; item += gridDim.x) {
        w12_b4_m32_bwd_st0<false>(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, item);
        __syncthreads();
        w12_b4_m32_bwd_st1<IS_LAST, false>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, item, dp_f_in);
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 3C. Shared Zero-Spill uint32_t Collector for M=32 dp_mode==10 (B=3 & B=4)
//   - Exact drop-in counterpart of w11_biwava_collect_cands<B> (writes
//     g_bi_cand, g_v16_tot64, g_w10_k1_exact, g_w11_t2_dmin identically so
//     w11_biwava_eval_dedup<B> runs 100% unchanged!)
//   - Pass 1 reads DP_tot with L2::evict_last; Pass 2 consumes with evict_first!
// ----------------------------------------------------------------------------

template <int B>
__device__ __noinline__ void w12_biwava_collect_cands_u32_impl(uint2* __restrict__ s_dyn_smem)
{
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr uint32_t T_PER_W  = 32u;
    constexpr uint32_t B_PER_T  = 4u;
    constexpr uint32_t SMEM_LIM = (B == 3) ? 81920u : (uint32_t)V13_SMEM_B4;
    constexpr uint32_t META_OFF = SMEM_LIM - 128u;
    constexpr uint32_t STR_OFFB = 18688u;
    constexpr uint32_t STR_CAP  = (META_OFF - STR_OFFB) >> 2;

    W11ColMeta* const s_cm         = reinterpret_cast<W11ColMeta*>(reinterpret_cast<uint8_t*>(s_dyn_smem) + META_OFF);
    const uint32_t* const dpt_w    = reinterpret_cast<const uint32_t*>(s_cm->dp_tot_bank);
    const uint32_t* const g_mn_q   = s_cm->g_mn_q;
    uint32_t* const barrier        = s_cm->barrier;
    const uint32_t wave_n_tiles    = s_cm->wave_n_tiles;
    const uint32_t k_use           = s_cm->k_use;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t g       = lane_id & 7u;

    auto sync_col = [&]() {
        uint32_t be = s_cm->bexp;
        grid_barrier_v13(barrier, be);
        if (tid == 0u) s_cm->bexp = be;
        __syncthreads();
    };

    const uint32_t q4   = (N_STATES >> 2) / gridDim.x;
    const uint32_t r4   = (N_STATES >> 2) - q4 * gridDim.x;
    const uint32_t s_lo = ((blockIdx.x < r4) ? (blockIdx.x * (q4 + 1u)) : (r4 * (q4 + 1u) + (blockIdx.x - r4) * q4)) << 2;
    const uint32_t s_hi = s_lo + (((blockIdx.x < r4) ? (q4 + 1u) : q4) << 2);
    const uint32_t n_cta = s_hi - s_lo;

    // Pass 1: Coalesced 64-bin SMEM Histogram (32 tiles x 64 bins = 8 KiB!)
    {
        uint32_t* s_hist = reinterpret_cast<uint32_t*>(s_dyn_smem); // 2048 u32 = 8 KiB
        uint32_t* s_mn_q = s_hist + 2048u;                          // 32 u32
        #pragma unroll 1
        for (uint32_t i = tid; i < 2048u; i += 1024u) s_hist[i] = 0u;
        if (tid < 32u) s_mn_q[tid] = (tid < wave_n_tiles) ? ld_cg_u32(&g_mn_q[tid]) : 0u;
        __syncthreads();

        uint32_t mn_r[B_PER_T];
        #pragma unroll
        for (uint32_t bi = 0u; bi < B_PER_T; ++bi) mn_r[bi] = s_mn_q[(bi << 3) | g];

        const uint64_t pol_el = v13_l2_policy_evict_last();
        #pragma unroll 1
        for (uint32_t sb = s_lo; sb < s_hi; sb += 128u) {
            const uint32_t s = sb + (tid >> 3);
            if (s < s_hi) {
                const uint32_t u = ld_dp_na_el_u32(&dpt_w[((size_t)s << 3) | (size_t)g], pol_el);
                #pragma unroll
                for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                    const uint32_t q = (u >> (bi << 3)) & 0xFFu;
                    const uint32_t d = (q > mn_r[bi]) ? (q - mn_r[bi]) : 0u;
                    if (d < 63u) {
                        const uint32_t tl = (bi << 3) | g;
                        atomicAdd(&s_hist[(tl << 6) | d], 1u);
                    }
                }
            }
        }
        __syncthreads();

        // 1 warp per tile (32 warps == 32 tiles!)
        {
            const uint32_t tl = warp_id;
            uint32_t v = s_hist[(tl << 6) | lane_id]
                       + ((lane_id < 31u) ? s_hist[(tl << 6) | (lane_id + 32u)] : 0u);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane_id == 0u) s_hist[(tl << 6) | 63u] = (n_cta > v) ? (n_cta - v) : 0u;
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t i = tid; i < 2048u; i += 1024u) {
            const uint32_t ts = i >> 6;
            if (ts < wave_n_tiles) {
                const uint32_t v = s_hist[i];
                w10_st_na_u16(&g_v16_h64[ts][blockIdx.x][i & 63u], (uint16_t)(v < 65535u ? v : 65535u));
            }
        }
        __syncthreads();
    }
    if (blockIdx.x == 0u && tid == 0u) w10_st_na_u32(&g_w10_t2_cnt, 0u);
    sync_col();

    // Cooperative 1024-Thread In-SMEM Prefix Sum
    {
        uint16_t* s_hmat   = reinterpret_cast<uint16_t*>(s_dyn_smem);
        uint16_t* s_omat   = s_hmat + 4096u;
        uint32_t* s_btot   = reinterpret_cast<uint32_t*>(s_omat + 4096u);
        uint32_t* s_bbase  = s_btot + 64u;
        uint32_t* s_bcut_s = s_bbase + 64u;
        const uint32_t n_blk   = gridDim.x;
        const uint32_t tot_mat = n_blk << 6;

        #pragma unroll 1
        for (uint32_t ts = blockIdx.x; ts < wave_n_tiles; ts += gridDim.x) {
            #pragma unroll 1
            for (uint32_t i = tid; i < tot_mat; i += 1024u) {
                s_hmat[i] = w10_ld_na_u16(&g_v16_h64[ts][i >> 6][i & 63u]);
                s_omat[i] = 0u;
            }
            __syncthreads();

            if (tid < 64u) {
                uint32_t sum = 0u;
                #pragma unroll 1
                for (uint32_t blk = 0u; blk < n_blk; ++blk) sum += (uint32_t)s_hmat[(blk << 6) | tid];
                s_btot[tid] = sum;
            }
            __syncthreads();

            if (tid == 0u) {
                uint32_t cum = 0u, bcut = 63u, k1_ex = 0u, t2_dmin = 63u;
                bool t2_set = false;
                #pragma unroll 1
                for (uint32_t b = 0u; b < 64u; ++b) {
                    s_bbase[b] = cum;
                    const uint32_t hb  = s_btot[b];
                    const uint32_t nxt = cum + hb;
                    if (nxt <= (uint32_t)W11_T1_K) {
                        k1_ex = nxt;
                    } else if (!t2_set && hb > 0u) {
                        t2_dmin = b;
                        t2_set  = true;
                    }
                    if (nxt >= k_use) { bcut = b; break; }
                    cum = nxt;
                }
                const uint32_t tot_take = (cum + s_btot[bcut] < k_use) ? (cum + s_btot[bcut]) : k_use;
                if (k1_ex > tot_take) k1_ex = tot_take;
                s_bcut_s[0] = bcut;
                w10_st_na_u32(&g_v16_bcut64[ts],  bcut);
                w10_st_na_u32(&g_v16_tot64[ts],   tot_take);
                w10_st_na_u32(&g_w10_k1_exact[ts], k1_ex);
                w10_st_na_u32(&g_w11_t2_dmin[ts],  t2_dmin);
            }
            __syncthreads();

            const uint32_t bcut = s_bcut_s[0];
            if (tid <= bcut) {
                const uint32_t b = tid;
                uint32_t pos = s_bbase[b];
                #pragma unroll 1
                for (uint32_t blk = 0u; blk < n_blk; ++blk) {
                    const uint32_t c = (uint32_t)s_hmat[(blk << 6) | b];
                    if (b < bcut) {
                        s_omat[(blk << 6) | b] = (uint16_t)pos;
                        pos += c;
                    } else {
                        const uint32_t rem  = (pos < k_use) ? (k_use - pos) : 0u;
                        const uint32_t take = (c < rem) ? c : rem;
                        s_omat[(blk << 6) | b] = (uint16_t)pos;
                        w10_st_na_u16(&g_v16_lim64[ts][blk], (uint16_t)take);
                        pos += take;
                    }
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t i = tid; i < tot_mat; i += 1024u) {
                w10_st_na_u16(&g_v16_off64[ts][i >> 6][i & 63u], s_omat[i]);
            }
            __syncthreads();
        }
    }
    sync_col();

    // Pass 2: 0-Spill Coalesced Scatter + Post-Loop Straddle Sort (evict_first DP_tot!)
    {
        uint8_t*  sm_u8      = reinterpret_cast<uint8_t*>(s_dyn_smem);
        uint32_t* s_loc_off  = reinterpret_cast<uint32_t*>(sm_u8 +     0u); // 2048 u32 used
        uint32_t* s_meta_p   = reinterpret_cast<uint32_t*>(sm_u8 + 16384u); // 64 u32
        uint32_t* s_str_tl   = reinterpret_cast<uint32_t*>(sm_u8 + 16640u);
        uint32_t* s_str_off  = reinterpret_cast<uint32_t*>(sm_u8 + 16896u);
        uint32_t* s_str_hc   = reinterpret_cast<uint32_t*>(sm_u8 + 17152u);
        uint32_t* s_str_lm   = reinterpret_cast<uint32_t*>(sm_u8 + 17408u);
        uint32_t* s_str_cnt  = reinterpret_cast<uint32_t*>(sm_u8 + 17664u);
        uint32_t* s_str_out  = reinterpret_cast<uint32_t*>(sm_u8 + 17920u);
        uint32_t* s_str_ovf  = reinterpret_cast<uint32_t*>(sm_u8 + 18176u);
        uint32_t* s_str_meta = reinterpret_cast<uint32_t*>(sm_u8 + 18432u);
        uint32_t* s_str_buf  = reinterpret_cast<uint32_t*>(sm_u8 + STR_OFFB);

        if (tid == 0u) {
            s_str_meta[2] = wave_n_tiles;
            s_str_meta[3] = k_use;
            s_str_meta[4] = s_lo;
            s_str_meta[5] = s_hi;
        }
        __syncthreads();

        const uint32_t wn_l  = s_str_meta[2];
        const uint32_t ku_l  = s_str_meta[3];
        const uint32_t slo_l = s_str_meta[4];
        const uint32_t shi_l = s_str_meta[5];

        if (tid < T_PER_W) {
            const uint32_t ts = tid;
            const bool     ok = (ts < wn_l);
            const uint32_t mn = ok ? ld_cg_u32(&g_mn_q[ts]) : 0u;
            const uint32_t bc = ok ? w10_ld_na_u32(&g_v16_bcut64[ts]) : 0u;
            const uint32_t lm = ok ? (uint32_t)w10_ld_na_u16(&g_v16_lim64[ts][blockIdx.x]) : 0u;
            const uint32_t hc = ok ? (uint32_t)w10_ld_na_u16(&g_v16_h64[ts][blockIdx.x][bc]) : 0u;
            const uint32_t ob = ok ? (uint32_t)w10_ld_na_u16(&g_v16_off64[ts][blockIdx.x][bc]) : 0u;
            const uint32_t has_lim = (lm > 0u) ? 1u : 0u;
            const uint32_t is_str  = (lm > 0u && lm < hc) ? 1u : 0u;
            s_meta_p[tid]  = (mn & 0xFFu) | ((bc & 0x3Fu) << 8) | (has_lim << 14) | (is_str << 15);
            s_str_hc[tid]  = hc;
            s_str_lm[tid]  = lm;
            s_str_out[tid] = ob;
        }
        #pragma unroll 1
        for (uint32_t i = tid; i < 2048u; i += 1024u) {
            const uint32_t ts = i >> 6;
            s_loc_off[i] = (ts < wn_l) ? (uint32_t)w10_ld_na_u16(&g_v16_off64[ts][blockIdx.x][i & 63u]) : 0u;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t n_str = 0u, n_ovf = 0u, buf_used = 0u;
            #pragma unroll 1
            for (uint32_t tl = 0u; tl < T_PER_W; ++tl) {
                const uint32_t mp = s_meta_p[tl];
                if ((mp & (1u << 15)) != 0u) {
                    const uint32_t hc = s_str_hc[tl];
                    const uint32_t lm = s_str_lm[tl];
                    const uint32_t ob = s_str_out[tl];
                    if (n_str < 63u && (buf_used + hc) <= STR_CAP) {
                        const uint32_t sl = n_str++;
                        s_str_tl[sl]  = tl;
                        s_str_off[sl] = buf_used;
                        s_str_hc[sl]  = hc;
                        s_str_lm[sl]  = lm;
                        s_str_out[sl] = ob;
                        s_str_cnt[sl] = 0u;
                        s_meta_p[tl]  = mp | (sl << 16);
                        buf_used     += hc;
                    } else {
                        s_meta_p[tl]       = mp | (63u << 16);
                        s_str_ovf[n_ovf++] = tl;
                    }
                }
            }
            s_str_meta[0] = n_str;
            s_str_meta[1] = n_ovf;
        }
        __syncthreads();

        uint32_t meta_r[B_PER_T];
        #pragma unroll
        for (uint32_t bi = 0u; bi < B_PER_T; ++bi) meta_r[bi] = s_meta_p[(bi << 3) | g];

        const uint64_t pol_ef = v13_l2_policy_evict_first();
        #pragma unroll 1
        for (uint32_t sb = slo_l; sb < shi_l; sb += 128u) {
            const uint32_t s = sb + (tid >> 3);
            if (s < shi_l) {
                const uint32_t u = w12_ld_dp_last_u32(&dpt_w[((size_t)s << 3) | (size_t)g], pol_ef);
                #pragma unroll
                for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                    const uint32_t tl = (bi << 3) | g;
                    if (tl < wn_l) {
                        const uint32_t m  = meta_r[bi];
                        const uint32_t mn = m & 0xFFu;
                        const uint32_t bc = (m >> 8) & 0x3Fu;
                        const uint32_t q  = (u >> (bi << 3)) & 0xFFu;
                        const uint32_t d  = (q > mn) ? (q - mn) : 0u;
                        const uint32_t b  = (d < 63u) ? d : 63u;
                        if (b < bc) {
                            const uint32_t pos = atomicAdd(&s_loc_off[(tl << 6) | b], 1u);
                            if (pos < ku_l) w10_st_na_u32(&g_bi_cand[tl][pos], (d << 20) | s);
                        } else if (b == bc && ((m >> 14) & 1u) != 0u) {
                            if (((m >> 15) & 1u) == 0u) {
                                const uint32_t pos = atomicAdd(&s_loc_off[(tl << 6) | bc], 1u);
                                if (pos < ku_l) w10_st_na_u32(&g_bi_cand[tl][pos], (d << 20) | s);
                            } else {
                                const uint32_t sl = (m >> 16) & 0x3Fu;
                                if (sl < 63u) {
                                    const uint32_t idx = atomicAdd(&s_str_cnt[sl], 1u);
                                    s_str_buf[s_str_off[sl] + idx] = ((s - slo_l) << 8) | d;
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t n_str = s_str_meta[0];
        uint32_t* s_sort = s_loc_off;
        #pragma unroll 1
        for (uint32_t k = 0u; k < n_str; ++k) {
            const uint32_t hc = s_str_hc[k];
            const uint32_t lm = s_str_lm[k];
            const uint32_t bo = s_str_off[k];
            const uint32_t ob = s_str_out[k];
            const uint32_t ts = s_str_tl[k];
            uint32_t n_pow2 = 2u;
            while (n_pow2 < hc) n_pow2 <<= 1;
            #pragma unroll 1
            for (uint32_t i = tid; i < n_pow2; i += 1024u) {
                s_sort[i] = (i < hc) ? s_str_buf[bo + i] : 0xFFFFFFFFu;
            }
            __syncthreads();
            w10_smem_bitonic_sort(s_sort, n_pow2, tid);
            #pragma unroll 1
            for (uint32_t i = tid; i < lm; i += 1024u) {
                const uint32_t v = s_sort[i];
                w10_st_na_u32(&g_bi_cand[ts][ob + i], ((v & 0xFFu) << 20) | (slo_l + (v >> 8)));
            }
            __syncthreads();
        }

        const uint32_t n_ovf = s_str_meta[1];
        if (n_ovf > 0u) {
            uint32_t* s_wcnt = s_sort;
            #pragma unroll 1
            for (uint32_t oi = 0u; oi < n_ovf; ++oi) {
                const uint32_t tl = s_str_ovf[oi];
                const uint32_t mp = s_meta_p[tl];
                const uint32_t mn = mp & 0xFFu;
                const uint32_t bc = (mp >> 8) & 0x3Fu;
                const uint32_t lm = (uint32_t)w10_ld_na_u16(&g_v16_lim64[tl][blockIdx.x]);
                const uint32_t ob = (uint32_t)w10_ld_na_u16(&g_v16_off64[tl][blockIdx.x][bc]);
                const uint32_t g_t = tl & 7u;
                const uint32_t sh_t = (tl >> 3) << 3;
                uint32_t emitted = 0u;
                #pragma unroll 1
                for (uint32_t sb = slo_l; sb < shi_l && emitted < lm; sb += 1024u) {
                    const uint32_t s = sb + tid;
                    uint32_t hit = 0u, d_v = 0u;
                    if (s < shi_l) {
                        const uint32_t u = w12_ld_dp_last_u32(&dpt_w[((size_t)s << 3) | (size_t)g_t], pol_ef);
                        const uint32_t q = (u >> sh_t) & 0xFFu;
                        d_v = (q > mn) ? (q - mn) : 0u;
                        if (((d_v < 63u) ? d_v : 63u) == bc) hit = 1u;
                    }
                    const uint32_t bm = __ballot_sync(0xFFFFFFFFu, hit);
                    const uint32_t rk = (uint32_t)__popc(bm & ((1u << lane_id) - 1u));
                    if (lane_id == 0u) s_wcnt[warp_id] = (uint32_t)__popc(bm);
                    __syncthreads();
                    if (tid == 0u) {
                        uint32_t acc = 0u;
                        for (uint32_t w = 0u; w < 32u; ++w) { uint32_t c = s_wcnt[w]; s_wcnt[w] = acc; acc += c; }
                        s_wcnt[32] = acc;
                    }
                    __syncthreads();
                    if (hit != 0u) {
                        const uint32_t loc = emitted + s_wcnt[warp_id] + rk;
                        if (loc < lm) w10_st_na_u32(&g_bi_cand[tl][ob + loc], (d_v << 20) | s);
                    }
                    emitted += s_wcnt[32];
                    __syncthreads();
                }
            }
        }
    }
    sync_col();
}

template <int B>
__device__ __forceinline__ void w12_biwava_collect_cands_u32(
    const void* __restrict__ dp_tot_bank,
    const uint32_t* __restrict__ g_mn_q,
    uint2* __restrict__ s_dyn_smem,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t wave_n_tiles,
    uint32_t k_use)
{
    constexpr uint32_t SMEM_LIM = (B == 3) ? 81920u : (uint32_t)V13_SMEM_B4;
    constexpr uint32_t META_OFF = SMEM_LIM - 128u;
    W11ColMeta* const s_cm = reinterpret_cast<W11ColMeta*>(reinterpret_cast<uint8_t*>(s_dyn_smem) + META_OFF);
    if (threadIdx.x == 0u) {
        s_cm->dp_tot_bank  = dp_tot_bank;
        s_cm->g_mn_q       = g_mn_q;
        s_cm->barrier      = barrier;
        s_cm->bexp         = barrier_exp;
        s_cm->wave_n_tiles = wave_n_tiles;
        s_cm->k_use        = k_use;
    }
    __syncthreads();
    w12_biwava_collect_cands_u32_impl<B>(s_dyn_smem);
    if (threadIdx.x == 0u) barrier_exp = s_cm->bexp;
    __syncthreads();
}


// ============================================================================
// Section 4: Cache-Policy-Fixed + Stall-Fixed Main Sweep Engines
//   - Fixes V20.0 dropped L2::evict_last on ALL DP_in loads (B=3, B=4, B=5)
//   - Streaming-consume L2::evict_first on IS_LAST DP_f reads (frees 8 MiB L2!)
//   - Eliminates 28-cyc st=15 + NOP st=13 stall in B=5 st1 (grouped 3-QMMA +
//     shadow-scheduled OTF/LDS!)
//   - Eliminates 4-insn MOV+SEL remat + NOP in B=3 bwd_3s_st0
//   - Adds Wave-6 M-split (32 CTAs x 32t) to B=4 W=1 M=64 (0% compute overhead
//     vs V20.0 W=2 while halving B=4 L2 DP footprint from 24 MiB -> 12 MiB!)
// ============================================================================

// ----------------------------------------------------------------------------
// 4A. B=3 M=64 3-Step Cache-Policy + Remat-Fixed Engines
// ----------------------------------------------------------------------------

__device__ __noinline__ void w12_b3_qmma_fwd_3s_st0(
    const uint2* __restrict__ dp_in,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_bp_off,
    uint32_t pk1_bt1,
    uint32_t x_lo_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t b_w      = warp_id >> 2;
    const uint32_t c_w      = ((warp_id & 3u) << 1) | (x_lo_sub & 1u);
    const uint32_t x_lo     = x_lo_sub >> 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 17>(t_in, D_LO, D_HI);
    constexpr size_t   DP_STEP = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    const uint64_t pol_ld = w12_dp_ld_policy<3>();

    const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));

    const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
    const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_p = dp_in + (size_t)s0_b * 8u + g;
    uint2 dp = w12_ld_dp_u64<3>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dp = w12_ld_dp_u64<3>(dp_p, pol_ld); dp_p += DP_STEP;
        const uint32_t c0 = __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, c1 = __byte_perm(dpx,0u,0x4141u)*16u+BH2_3;
        const uint32_t c2 = __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, c3 = __byte_perm(dpx,0u,0x4343u)*16u+BH2_3;
        const uint32_t c4 = __byte_perm(dpy,0u,0x4040u)*16u+BH2_3, c5 = __byte_perm(dpy,0u,0x4141u)*16u+BH2_3;
        const uint32_t c6 = __byte_perm(dpy,0u,0x4242u)*16u+BH2_3, c7 = __byte_perm(dpy,0u,0x4343u)*16u+BH2_3;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, c6, c7);
        w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
        w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        w11_h2_argmin(d0d, b01_3, k01_3, ks); w11_h2_argmin(d1d, b23_3, k23_3, ks);
    }
    {
        const uint32_t c0 = __byte_perm(dp.x,0u,0x4040u)*16u+BH2_3, c1 = __byte_perm(dp.x,0u,0x4141u)*16u+BH2_3;
        const uint32_t c2 = __byte_perm(dp.x,0u,0x4242u)*16u+BH2_3, c3 = __byte_perm(dp.x,0u,0x4343u)*16u+BH2_3;
        const uint32_t c4 = __byte_perm(dp.y,0u,0x4040u)*16u+BH2_3, c5 = __byte_perm(dp.y,0u,0x4141u)*16u+BH2_3;
        const uint32_t c6 = __byte_perm(dp.y,0u,0x4242u)*16u+BH2_3, c7 = __byte_perm(dp.y,0u,0x4343u)*16u+BH2_3;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, 0x00070007u); w11_h2_argmin(d1a, b23_0, k23_0, 0x00070007u);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, c6, c7);
        w11_h2_argmin(d0b, b01_1, k01_1, 0x00070007u); w11_h2_argmin(d1b, b23_1, k23_1, 0x00070007u);
        w11_h2_argmin(d0c, b01_2, k01_2, 0x00070007u); w11_h2_argmin(d1c, b23_2, k23_2, 0x00070007u);
        w11_h2_argmin(d0d, b01_3, k01_3, 0x00070007u); w11_h2_argmin(d1d, b23_3, k23_3, 0x00070007u);
    }
    const uint32_t sh0 = w11_lds_u32(s_sh_off + (g << 2));
    const uint32_t sh1 = w11_lds_u32(s_sh_off + ((8u  | g) << 2));
    const uint32_t sh2 = w11_lds_u32(s_sh_off + ((16u | g) << 2));
    const uint32_t sh3 = w11_lds_u32(s_sh_off + ((24u | g) << 2));
    const uint32_t sl_base = (b_w << 6) | (c_w << 3);
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n0, g) << 4), make_uint4(
        w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0),
        w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1),
        w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410u), sh2),
        w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410u), sh3)));
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n1, g) << 4), make_uint4(
        w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0),
        w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1),
        w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632u), sh2),
        w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632u), sh3)));
    uint8_t* const sp0 = w11_lds_ptr(s_bp_off);
    if (sp0 != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pef);
        uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 8u);
        if (sp1 != nullptr) {
            if (pk1_bt1 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, s0_b, k01_2, k23_2, k01_3, k23_3, t_in, pef);
            else               flush_bp_v13_planar_tail_n8<3>(sp1, pk1_bt1 & 0xFFFFu, s0_b, k01_2, k23_2, k01_3, k23_3, g, t_in, pef);
        }
    }
}

__device__ __noinline__ void w12_b3_qmma_fwd_3s_w6(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_off,
    uint32_t pk1_bt1)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t w_hi3    = warp_id >> 2;
    const uint32_t w_lo2_s1 = (warp_id & 3u) << 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 17>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;
    const uint64_t pol_ld = w12_dp_ld_policy<3>();

    const uint32_t full_end = 256u - (256u % gridDim.x);
    const uint32_t x_lo     = full_end + (blockIdx.x >> 1);
    const uint32_t half     = blockIdx.x & 1u;
    const uint32_t a_half   = half << 6;
    const uint32_t sh_half  = half << 4;
    const uint32_t* dp_in_u32  = reinterpret_cast<const uint32_t*>(dp_in);
    uint32_t*       dp_out_u32 = reinterpret_cast<uint32_t*>(dp_out);
    const uint32_t  g2_bit     = (g & 2u) << 2;
    constexpr size_t DP_STEP_U32 = (size_t)(1u << 14) * 16u;

    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((a_half | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((a_half | 32u | lane_id) << 3));
        const uint32_t b_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c_w    = w_lo2_s1 | sub;
            const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
            const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            const uint32_t* dp_p = dp_in_u32 + (size_t)s0_b * 16u + (g << 1) + half;
            uint32_t dpx = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += DP_STEP_U32;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dw = dpx;
                b0  = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                dpx = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += DP_STEP_U32;
                uint32_t c0 = __byte_perm(dw,0u,0x4040u)*16u+BH2_3, c1 = __byte_perm(dw,0u,0x4141u)*16u+BH2_3;
                uint32_t c2 = __byte_perm(dw,0u,0x4242u)*16u+BH2_3, c3 = __byte_perm(dw,0u,0x4343u)*16u+BH2_3;
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
                w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
            }
            {
                uint32_t c0 = __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, c1 = __byte_perm(dpx,0u,0x4141u)*16u+BH2_3;
                uint32_t c2 = __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, c3 = __byte_perm(dpx,0u,0x4343u)*16u+BH2_3;
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
                w11_h2_argmin(c0, b01_0, k01_0, 0x00070007u); w11_h2_argmin(c1, b23_0, k23_0, 0x00070007u);
                w11_h2_argmin(c2, b01_1, k01_1, 0x00070007u); w11_h2_argmin(c3, b23_1, k23_1, 0x00070007u);
            }
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((sh_half | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((sh_half | 8u | g) << 2));
            const uint32_t sl_base = (b_w << 6) | (c_w << 3);
            const uint32_t o0 = s_mid_base + (swiz_b3_3s_u2(sl_base | n0, g) << 3);
            const uint32_t o1 = s_mid_base + (swiz_b3_3s_u2(sl_base | n1, g) << 3);
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0),
                "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0)),
                "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1)) : "memory");
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1),
                "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0)),
                "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1)) : "memory");
            uint8_t* const sp = w11_lds_ptr(s_bp_off + (half << 3));
            if (sp != nullptr) {
                const uint64_t pef = v13_l2_policy_evict_first();
                if (half == 0u || (pk1_bt1 >> 16)) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pef);
                else                               flush_bp_v13_planar_tail_n8<3>(sp, pk1_bt1 & 0xFFFFu, s0_b, k01_0, k23_0, k01_1, k23_1, g, t_in, pef);
            }
        }
    }
    __syncthreads();
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((128u | a_half | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((128u | a_half | 32u | lane_id) << 3));
        const uint32_t c_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t d0_w   = w_lo2_s1 | sub;
            const uint32_t d_base = (c_w << 14) | (x_lo << 6) | (d0_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            const uint32_t s_cd = s_mid_base + (((c_w << 7) | (d0_w << 4) | g2_bit) << 3);
            const uint32_t gd0  = g ^ d0_w;
            uint2 dp;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + (gd0 << 3)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t bi = 0u; bi < 7u; ++bi) {
                const uint32_t ks = bi | (bi << 16), nxt = bi + 1u;
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + (nxt << 13) + ((gd0 ^ nxt) << 3)));
                uint32_t c0 = __byte_perm(dpx,dpx,0x1010u), c1 = __byte_perm(dpx,dpx,0x3232u);
                uint32_t c2 = __byte_perm(dpy,dpy,0x1010u), c3 = __byte_perm(dpy,dpy,0x3232u);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
            }
            {
                uint32_t c0 = __byte_perm(dp.x,dp.x,0x1010u), c1 = __byte_perm(dp.x,dp.x,0x3232u);
                uint32_t c2 = __byte_perm(dp.y,dp.y,0x1010u), c3 = __byte_perm(dp.y,dp.y,0x3232u);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, 0x00070007u, M_KEEP3));
            }
            __syncwarp();
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((32u | sh_half | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((32u | sh_half | 8u | g) << 2));
            const uint32_t cd_lo = (c_w << 3) | d0_w;
            const uint32_t o0 = s_mid_base + (swiz_b3_3s_u2((n0 << 6) | cd_lo, g) << 3);
            const uint32_t o1 = s_mid_base + (swiz_b3_3s_u2((n1 << 6) | cd_lo, g) << 3);
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0),
                "r"(w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410u) & M_KEEP3) | 0x00040004u, sh0)),
                "r"(w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410u) & M_KEEP3) | 0x00040004u, sh1)) : "memory");
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1),
                "r"(w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632u) & M_KEEP3) | 0x00040004u, sh0)),
                "r"(w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632u) & M_KEEP3) | 0x00040004u, sh1)) : "memory");
            uint8_t* const sp = w11_lds_ptr(s_bp_off + ((2u + half) << 3));
            if (sp != nullptr) {
                const uint32_t g8  = d_base >> 3;
                const uint64_t pef = v13_l2_policy_evict_first();
                if (half == 0u || (pk1_bt1 >> 16)) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                else                               flush_bp_v13_planar_tail_n8<3>(sp, pk1_bt1 & 0xFFFFu, g8, b01_0, b23_0, b01_1, b23_1, g, t_in, pef);
            }
        }
    }
    __syncthreads();
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu;
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((256u | a_half | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((256u | a_half | 32u | lane_id) << 3));
        const uint32_t d0_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t d1_w   = w_lo2_s1 | sub;
            const uint32_t d_base = (x_lo << 9) | (d0_w << 6) | (d1_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s_u2((d1_w << 6) | d0_w, g) << 3);
            uint2 dp;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t c0 = __byte_perm(dpx,dpx,0x1010u), c1 = __byte_perm(dpx,dpx,0x3232u);
                uint32_t c2 = __byte_perm(dpy,dpy,0x1010u), c3 = __byte_perm(dpy,dpy,0x3232u);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
            }
            {
                uint32_t c0 = __byte_perm(dp.x,dp.x,0x1010u), c1 = __byte_perm(dp.x,dp.x,0x3232u);
                uint32_t c2 = __byte_perm(dp.y,dp.y,0x1010u), c3 = __byte_perm(dp.y,dp.y,0x3232u);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, 0x00070007u, M_KEEP3));
            }
            const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410u), h0y = __byte_perm(b01_1, b23_1, 0x5410u);
            const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632u), h1y = __byte_perm(b01_1, b23_1, 0x7632u);
            mh0 = w11_h2_min(mh0, w11_h2_min(h0x, h1x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0y, h1y));
            const uint64_t pel = v13_l2_policy_evict_last();
            st_dp_na_el_u32(&dp_out_u32[(size_t)(d_base | n0) * 16u + (g << 1) + half], v18_h2pair_halfshift_to_e2m6<3>(h0x, h0y), pel);
            st_dp_na_el_u32(&dp_out_u32[(size_t)(d_base | n1) * 16u + (g << 1) + half], v18_h2pair_halfshift_to_e2m6<3>(h1x, h1y), pel);
            uint8_t* const sp = w11_lds_ptr(s_bp_off + ((4u + half) << 3));
            if (sp != nullptr) {
                const uint32_t g8  = d_base >> 3;
                const uint64_t pef = v13_l2_policy_evict_first();
                if (half == 0u || (pk1_bt1 >> 16)) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                else                               flush_bp_v13_planar_tail_n8<3>(sp, pk1_bt1 & 0xFFFFu, g8, b01_0, b23_0, b01_1, b23_1, g, t_in, pef);
            }
        }
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t em  = v18_h2pair_halfshift_to_e2m6<3>(mh0, mh1);
        const uint32_t off = s_lm_mq_off + ((half << 5) << 2);
        w11_atom_min_u32(off + ((g      ) << 2),  em        & 0xFFu);
        w11_atom_min_u32(off + ((g +  8u) << 2), (em >>  8) & 0xFFu);
        w11_atom_min_u32(off + ((g + 16u) << 2), (em >> 16) & 0xFFu);
        w11_atom_min_u32(off + ((g + 24u) << 2), (em >> 24) & 0xFFu);
    }
}

__device__ __forceinline__ void w12_b3_qmma_fwd_3s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_3s,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const* __restrict__ s_bp_flat,
    uint32_t pk1,
    uint32_t bt1)
{
    const uint32_t s_mid_base  = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t s_a_off     = (uint32_t)__cvta_generic_to_shared(s_a_flat);
    const uint32_t s_sh_off    = (uint32_t)__cvta_generic_to_shared(s_sh_3s);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_lm_mq_off = (uint32_t)__cvta_generic_to_shared(s_lm_mq);
    const uint32_t s_bp_off    = (uint32_t)__cvta_generic_to_shared(s_bp_flat);
    const uint32_t pk1_bt1     = (pk1 << 16) | (bt1 & 0xFFFFu);
    const uint32_t rem_items   = 256u % gridDim.x;
    const bool     do_msplit   = (rem_items > 0u) && ((rem_items << 1) <= gridDim.x);
    const uint32_t full_end    = do_msplit ? (256u - rem_items) : 256u;

    #pragma unroll 1
    for (uint32_t x_lo = blockIdx.x; x_lo < full_end; x_lo += gridDim.x) {
        w12_b3_qmma_fwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, pk1_bt1, x_lo << 1);
        w12_b3_qmma_fwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, pk1_bt1, (x_lo << 1) | 1u);
        __syncthreads();
        w11_b3_qmma_fwd_3s_st12(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, pk1_bt1, x_lo);
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        w12_b3_qmma_fwd_3s_w6(dp_in, dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, pk1_bt1);
        __syncthreads();
    }
}

__device__ __noinline__ void w12_b3_qmma_bwd_3s_st0(
    const uint2* __restrict__ dp_in,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_bp_off,
    uint32_t x_mid_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t d0_w     = warp_id >> 2;
    const uint32_t d1_w     = ((warp_id & 3u) << 1) | (x_mid_sub & 1u);
    const uint32_t x_mid    = x_mid_sub >> 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_3 = v13_e2m6_bias_h2<3>();
    const uint64_t pol_ld = w12_dp_ld_policy<3>();

    const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));

    const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0((g << 17) | s_base, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_p = dp_in + (size_t)s_base * 8u + g;
    uint2 dp = w12_ld_dp_u64<3>(dp_p, pol_ld); dp_p += 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dp = w12_ld_dp_u64<3>(dp_p, pol_ld); dp_p += 8u;
        const uint32_t c0 = __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, c1 = __byte_perm(dpx,0u,0x4141u)*16u+BH2_3;
        const uint32_t c2 = __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, c3 = __byte_perm(dpx,0u,0x4343u)*16u+BH2_3;
        const uint32_t c4 = __byte_perm(dpy,0u,0x4040u)*16u+BH2_3, c5 = __byte_perm(dpy,0u,0x4141u)*16u+BH2_3;
        const uint32_t c6 = __byte_perm(dpy,0u,0x4242u)*16u+BH2_3, c7 = __byte_perm(dpy,0u,0x4343u)*16u+BH2_3;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, c6, c7);
        w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
        w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        w11_h2_argmin(d0d, b01_3, k01_3, ks); w11_h2_argmin(d1d, b23_3, k23_3, ks);
    }
    {
        const uint32_t c0 = __byte_perm(dp.x,0u,0x4040u)*16u+BH2_3, c1 = __byte_perm(dp.x,0u,0x4141u)*16u+BH2_3;
        const uint32_t c2 = __byte_perm(dp.x,0u,0x4242u)*16u+BH2_3, c3 = __byte_perm(dp.x,0u,0x4343u)*16u+BH2_3;
        const uint32_t c4 = __byte_perm(dp.y,0u,0x4040u)*16u+BH2_3, c5 = __byte_perm(dp.y,0u,0x4141u)*16u+BH2_3;
        const uint32_t c6 = __byte_perm(dp.y,0u,0x4242u)*16u+BH2_3, c7 = __byte_perm(dp.y,0u,0x4343u)*16u+BH2_3;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, 0x00070007u); w11_h2_argmin(d1a, b23_0, k23_0, 0x00070007u);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, c6, c7);
        w11_h2_argmin(d0b, b01_1, k01_1, 0x00070007u); w11_h2_argmin(d1b, b23_1, k23_1, 0x00070007u);
        w11_h2_argmin(d0c, b01_2, k01_2, 0x00070007u); w11_h2_argmin(d1c, b23_2, k23_2, 0x00070007u);
        w11_h2_argmin(d0d, b01_3, k01_3, 0x00070007u); w11_h2_argmin(d1d, b23_3, k23_3, 0x00070007u);
    }
    const uint32_t sh0 = w11_lds_u32(s_sh_off + (g << 2));
    const uint32_t sh1 = w11_lds_u32(s_sh_off + ((8u  | g) << 2));
    const uint32_t sh2 = w11_lds_u32(s_sh_off + ((16u | g) << 2));
    const uint32_t sh3 = w11_lds_u32(s_sh_off + ((24u | g) << 2));
    const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n0, g) << 4), make_uint4(
        w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0),
        w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1),
        w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410u), sh2),
        w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410u), sh3)));
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n1, g) << 4), make_uint4(
        w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0),
        w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1),
        w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632u), sh2),
        w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632u), sh3)));
    const uint32_t g8  = (x_mid << 6) | (d0_w << 3) | d1_w;
    const uint64_t pef = v13_l2_policy_evict_first();
    uint8_t* const sp0 = w11_lds_ptr(s_bp_off);
    uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 8u);
    if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef);
    if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pef);
}

// Streaming-consume DP_f (L2::evict_first) for IS_LAST == true on B=3 3-step!
__device__ __noinline__ void w12_b3_qmma_bwd_3s_st12_last(
    uint2* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_off,
    uint32_t x_mid,
    const uint2* __restrict__ dp_f_in)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t w_hi3    = warp_id >> 2;
    const uint32_t w_lo2_s1 = (warp_id & 3u) << 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((128u | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((160u | lane_id) << 3));
        const uint2 af2 = w11_lds_u64(s_a_off + ((192u | lane_id) << 3));
        const uint2 af3 = w11_lds_u64(s_a_off + ((224u | lane_id) << 3));
        const uint32_t d0_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c_w    = w_lo2_s1 | sub;
            const uint32_t e_init = (g << 17) | (c_w << 14) | (x_mid << 6) | (d0_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            const uint32_t s_dc = s_mid_base + (((d0_w << 6) | (c_w << 3)) << 4);
            const uint32_t gc   = g ^ c_w;
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(s_dc + (gc << 4)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t d1_i = 0u; d1_i < 7u; ++d1_i) {
                const uint32_t ks = d1_i | (d1_i << 16), nxt = d1_i + 1u;
                const uint32_t cb0 = b0, cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(s_dc + (nxt << 13) + ((gc ^ nxt) << 4)));
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(cx, cx, 0x1010u), __byte_perm(cx, cx, 0x3232u));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(cy, cy, 0x1010u), __byte_perm(cy, cy, 0x3232u));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(cz, cz, 0x1010u), __byte_perm(cz, cz, 0x3232u));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(cw, cw, 0x1010u), __byte_perm(cw, cw, 0x3232u));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010u), __byte_perm(cur.x, cur.x, 0x3232u));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010u), __byte_perm(cur.y, cur.y, 0x3232u));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010u), __byte_perm(cur.z, cur.z, 0x3232u));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010u), __byte_perm(cur.w, cur.w, 0x3232u));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            __syncwarp();
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((32u | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((40u | g) << 2));
            const uint32_t sh2 = w11_lds_u32(s_sh_off + ((48u | g) << 2));
            const uint32_t sh3 = w11_lds_u32(s_sh_off + ((56u | g) << 2));
            const uint32_t dc_lo = (d0_w << 3) | c_w;
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n0 << 6) | dc_lo, g) << 4), make_uint4(
                w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410u) & M_KEEP3) | 0x00040004u, sh0),
                w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410u) & M_KEEP3) | 0x00040004u, sh1),
                w11_h2_add((__byte_perm(b01_2, b23_2, 0x5410u) & M_KEEP3) | 0x00040004u, sh2),
                w11_h2_add((__byte_perm(b01_3, b23_3, 0x5410u) & M_KEEP3) | 0x00040004u, sh3)));
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n1 << 6) | dc_lo, g) << 4), make_uint4(
                w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632u) & M_KEEP3) | 0x00040004u, sh0),
                w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632u) & M_KEEP3) | 0x00040004u, sh1),
                w11_h2_add((__byte_perm(b01_2, b23_2, 0x7632u) & M_KEEP3) | 0x00040004u, sh2),
                w11_h2_add((__byte_perm(b01_3, b23_3, 0x7632u) & M_KEEP3) | 0x00040004u, sh3)));
            const uint32_t g8  = (c_w << 11) | (x_mid << 3) | d0_w;
            const uint64_t pef = v13_l2_policy_evict_first();
            uint8_t* const sp0 = w11_lds_ptr(s_bp_off + 16u);
            uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 24u);
            if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
        }
    }
    __syncthreads();

    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((256u | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((288u | lane_id) << 3));
        const uint2 af2 = w11_lds_u64(s_a_off + ((320u | lane_id) << 3));
        const uint2 af3 = w11_lds_u64(s_a_off + ((352u | lane_id) << 3));
        const uint32_t b_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c_w    = w_lo2_s1 | sub;
            const uint32_t e_init = (g << 17) | (b_w << 14) | (c_w << 11) | (x_mid << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s((b_w << 6) | c_w, g) << 4);
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(cx, cx, 0x1010u), __byte_perm(cx, cx, 0x3232u));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(cy, cy, 0x1010u), __byte_perm(cy, cy, 0x3232u));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(cz, cz, 0x1010u), __byte_perm(cz, cz, 0x3232u));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(cw, cw, 0x1010u), __byte_perm(cw, cw, 0x3232u));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010u), __byte_perm(cur.x, cur.x, 0x3232u));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010u), __byte_perm(cur.y, cur.y, 0x3232u));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010u), __byte_perm(cur.z, cur.z, 0x3232u));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010u), __byte_perm(cur.w, cur.w, 0x3232u));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            const uint32_t g8  = (b_w << 11) | (c_w << 8) | x_mid;
            const uint32_t st0 = (n0 << 14) | g8;
            const uint32_t st1 = (n1 << 14) | g8;
            const uint64_t pel = v13_l2_policy_evict_last();
            const uint64_t pef = v13_l2_policy_evict_first();
            const uint2 dpf0 = w12_ld_dp_last_u64(&dp_f_in[(size_t)st0 * 8u + g], pef);
            const uint2 dpf1 = w12_ld_dp_last_u64(&dp_f_in[(size_t)st1 * 8u + g], pef);
            uint4 t0, t1;
            st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h0, dpf0, t0), pel);
            st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h1, dpf1, t1), pel);
            mh0 = w11_h2_min(mh0, w11_h2_min(t0.x, t1.x)); mh1 = w11_h2_min(mh1, w11_h2_min(t0.y, t1.y));
            mh2 = w11_h2_min(mh2, w11_h2_min(t0.z, t1.z)); mh3 = w11_h2_min(mh3, w11_h2_min(t0.w, t1.w));
            uint8_t* const sp0 = w11_lds_ptr(s_bp_off + 32u);
            uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 40u);
            if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
        }
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = v16_tot2b_h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        w11_atom_min_u32(s_lm_mq_off + ((g      ) << 2),  em.x        & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g +  8u) << 2), (em.x >>  8) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 16u) << 2), (em.x >> 16) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 24u) << 2), (em.x >> 24) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 32u) << 2),  em.y        & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 40u) << 2), (em.y >>  8) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 48u) << 2), (em.y >> 16) & 0xFFu);
        w11_atom_min_u32(s_lm_mq_off + ((g + 56u) << 2), (em.y >> 24) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __noinline__ void w12_b3_qmma_bwd_3s_w6(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_off,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t w_hi3    = warp_id >> 2;
    const uint32_t w_lo2_s1 = (warp_id & 3u) << 1;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;
    const uint64_t pol_ld = w12_dp_ld_policy<3>();

    const uint32_t full_end = 256u - (256u % gridDim.x);
    const uint32_t x_mid    = full_end + (blockIdx.x >> 1);
    const uint32_t half     = blockIdx.x & 1u;
    const uint32_t a_half   = half << 6;
    const uint32_t sh_half  = half << 4;
    const uint32_t* dp_in_u32  = reinterpret_cast<const uint32_t*>(dp_in);
    const uint32_t* dp_f_u32   = reinterpret_cast<const uint32_t*>(dp_f_in);
    uint32_t*       dp_out_u32 = reinterpret_cast<uint32_t*>(dp_out);
    const uint32_t  g2_bit     = (g & 2u) << 2;

    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((a_half | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((a_half | 32u | lane_id) << 3));
        const uint32_t d0_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t d1_w   = w_lo2_s1 | sub;
            const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0((g << 17) | s_base, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            const uint32_t* dp_p = dp_in_u32 + (size_t)s_base * 16u + (g << 1) + half;
            uint32_t dpx = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += 16u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dw = dpx;
                b0  = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                dpx = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += 16u;
                uint32_t c0 = __byte_perm(dw,0u,0x4040u)*16u+BH2_3, c1 = __byte_perm(dw,0u,0x4141u)*16u+BH2_3;
                uint32_t c2 = __byte_perm(dw,0u,0x4242u)*16u+BH2_3, c3 = __byte_perm(dw,0u,0x4343u)*16u+BH2_3;
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
                w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
            }
            {
                uint32_t c0 = __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, c1 = __byte_perm(dpx,0u,0x4141u)*16u+BH2_3;
                uint32_t c2 = __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, c3 = __byte_perm(dpx,0u,0x4343u)*16u+BH2_3;
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
                w11_h2_argmin(c0, b01_0, k01_0, 0x00070007u); w11_h2_argmin(c1, b23_0, k23_0, 0x00070007u);
                w11_h2_argmin(c2, b01_1, k01_1, 0x00070007u); w11_h2_argmin(c3, b23_1, k23_1, 0x00070007u);
            }
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((sh_half | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((sh_half | 8u | g) << 2));
            const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
            const uint32_t o0 = s_mid_base + (swiz_b3_3s_u2(sl_base | n0, g) << 3);
            const uint32_t o1 = s_mid_base + (swiz_b3_3s_u2(sl_base | n1, g) << 3);
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0),
                "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0)),
                "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1)) : "memory");
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1),
                "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0)),
                "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1)) : "memory");
            uint8_t* const sp = w11_lds_ptr(s_bp_off + (half << 3));
            if (sp != nullptr) {
                const uint32_t g8  = (x_mid << 6) | (d0_w << 3) | d1_w;
                const uint64_t pef = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef);
            }
        }
    }
    __syncthreads();
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((128u | a_half | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((128u | a_half | 32u | lane_id) << 3));
        const uint32_t d0_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c_w    = w_lo2_s1 | sub;
            const uint32_t e_init = (g << 17) | (c_w << 14) | (x_mid << 6) | (d0_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            const uint32_t s_dc = s_mid_base + (((d0_w << 7) | (c_w << 4) | g2_bit) << 3);
            const uint32_t gc   = g ^ c_w;
            uint2 cur;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + (gc << 3)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t d1_i = 0u; d1_i < 7u; ++d1_i) {
                const uint32_t ks = d1_i | (d1_i << 16), nxt = d1_i + 1u;
                const uint32_t cb0 = b0, cx = cur.x, cy = cur.y;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + (nxt << 13) + ((gc ^ nxt) << 3)));
                uint32_t c0 = __byte_perm(cx,cx,0x1010u), c1 = __byte_perm(cx,cx,0x3232u);
                uint32_t c2 = __byte_perm(cy,cy,0x1010u), c3 = __byte_perm(cy,cy,0x3232u);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
            }
            {
                uint32_t c0 = __byte_perm(cur.x,cur.x,0x1010u), c1 = __byte_perm(cur.x,cur.x,0x3232u);
                uint32_t c2 = __byte_perm(cur.y,cur.y,0x1010u), c3 = __byte_perm(cur.y,cur.y,0x3232u);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, 0x00070007u, M_KEEP3));
            }
            __syncwarp();
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((32u | sh_half | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((32u | sh_half | 8u | g) << 2));
            const uint32_t dc_lo = (d0_w << 3) | c_w;
            const uint32_t o0 = s_mid_base + (swiz_b3_3s_u2((n0 << 6) | dc_lo, g) << 3);
            const uint32_t o1 = s_mid_base + (swiz_b3_3s_u2((n1 << 6) | dc_lo, g) << 3);
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0),
                "r"(w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410u) & M_KEEP3) | 0x00040004u, sh0)),
                "r"(w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410u) & M_KEEP3) | 0x00040004u, sh1)) : "memory");
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1),
                "r"(w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632u) & M_KEEP3) | 0x00040004u, sh0)),
                "r"(w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632u) & M_KEEP3) | 0x00040004u, sh1)) : "memory");
            uint8_t* const sp = w11_lds_ptr(s_bp_off + ((2u + half) << 3));
            if (sp != nullptr) {
                const uint32_t g8  = (c_w << 11) | (x_mid << 3) | d0_w;
                const uint64_t pef = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            }
        }
    }
    __syncthreads();
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu;
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((256u | a_half | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((256u | a_half | 32u | lane_id) << 3));
        const uint32_t b_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t c_w    = w_lo2_s1 | sub;
            const uint32_t e_init = (g << 17) | (b_w << 14) | (c_w << 11) | (x_mid << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s_u2((b_w << 6) | c_w, g) << 3);
            uint2 cur;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, cx = cur.x, cy = cur.y;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t c0 = __byte_perm(cx,cx,0x1010u), c1 = __byte_perm(cx,cx,0x3232u);
                uint32_t c2 = __byte_perm(cy,cy,0x1010u), c3 = __byte_perm(cy,cy,0x3232u);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
            }
            {
                uint32_t c0 = __byte_perm(cur.x,cur.x,0x1010u), c1 = __byte_perm(cur.x,cur.x,0x3232u);
                uint32_t c2 = __byte_perm(cur.y,cur.y,0x1010u), c3 = __byte_perm(cur.y,cur.y,0x3232u);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, 0x00070007u, M_KEEP3));
            }
            const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410u), h0y = __byte_perm(b01_1, b23_1, 0x5410u);
            const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632u), h1y = __byte_perm(b01_1, b23_1, 0x7632u);
            const uint32_t g8  = (b_w << 11) | (c_w << 8) | x_mid;
            const uint32_t st0 = (n0 << 14) | g8;
            const uint32_t st1 = (n1 << 14) | g8;
            const size_t idx0  = (size_t)st0 * 16u + (g << 1) + half;
            const size_t idx1  = (size_t)st1 * 16u + (g << 1) + half;
            const uint64_t pel = v13_l2_policy_evict_last();
            const uint64_t pef = v13_l2_policy_evict_first();
            if constexpr (IS_LAST) {
                const uint32_t dpf0 = w12_ld_dp_last_u32(&dp_f_u32[idx0], pef);
                const uint32_t dpf1 = w12_ld_dp_last_u32(&dp_f_u32[idx1], pef);
                uint32_t t0x, t0y, t1x, t1y;
                st_dp_na_el_u32(&dp_out_u32[idx0], v18_bwd_fuse_last_dp_tot_halfshift_u2<3>(h0x, h0y, dpf0, t0x, t0y), pel);
                st_dp_na_el_u32(&dp_out_u32[idx1], v18_bwd_fuse_last_dp_tot_halfshift_u2<3>(h1x, h1y, dpf1, t1x, t1y), pel);
                mh0 = w11_h2_min(mh0, w11_h2_min(t0x, t1x)); mh1 = w11_h2_min(mh1, w11_h2_min(t0y, t1y));
            } else {
                st_dp_na_el_u32(&dp_out_u32[idx0], v18_h2pair_halfshift_to_e2m6<3>(h0x, h0y), pel);
                st_dp_na_el_u32(&dp_out_u32[idx1], v18_h2pair_halfshift_to_e2m6<3>(h1x, h1y), pel);
                mh0 = w11_h2_min(mh0, w11_h2_min(h0x, h1x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0y, h1y));
            }
            uint8_t* const sp = w11_lds_ptr(s_bp_off + ((4u + half) << 3));
            if (sp != nullptr) {
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            }
        }
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t em  = IS_LAST ? v16_tot2b_h2pair_to_e2m6<3>(mh0, mh1)
                                     : v18_h2pair_halfshift_to_e2m6<3>(mh0, mh1);
        const uint32_t off = s_lm_mq_off + ((half << 5) << 2);
        w11_atom_min_u32(off + ((g      ) << 2),  em        & 0xFFu);
        w11_atom_min_u32(off + ((g +  8u) << 2), (em >>  8) & 0xFFu);
        w11_atom_min_u32(off + ((g + 16u) << 2), (em >> 16) & 0xFFu);
        w11_atom_min_u32(off + ((g + 24u) << 2), (em >> 24) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __forceinline__ void w12_b3_qmma_bwd_3s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_3s,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const* __restrict__ s_bp_flat,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t s_mid_base  = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t s_a_off     = (uint32_t)__cvta_generic_to_shared(s_a_flat);
    const uint32_t s_sh_off    = (uint32_t)__cvta_generic_to_shared(s_sh_3s);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_lm_mq_off = (uint32_t)__cvta_generic_to_shared(s_lm_mq);
    const uint32_t s_bp_off    = (uint32_t)__cvta_generic_to_shared(s_bp_flat);
    const uint32_t rem_items   = 256u % gridDim.x;
    const bool     do_msplit   = (rem_items > 0u) && ((rem_items << 1) <= gridDim.x);
    const uint32_t full_end    = do_msplit ? (256u - rem_items) : 256u;

    #pragma unroll 1
    for (uint32_t x_mid = blockIdx.x; x_mid < full_end; x_mid += gridDim.x) {
        w12_b3_qmma_bwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, x_mid << 1);
        w12_b3_qmma_bwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, (x_mid << 1) | 1u);
        __syncthreads();
        if constexpr (IS_LAST) {
            w12_b3_qmma_bwd_3s_st12_last(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, x_mid, dp_f_in);
        } else {
            w11_b3_qmma_bwd_3s_st12<false>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, x_mid, nullptr);
        }
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        w12_b3_qmma_bwd_3s_w6<IS_LAST>(dp_in, dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, dp_f_in);
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 4B. B=4 M=64 2-Step Cache-Policy-Fixed + Wave-6 M-Split (W_loc == 1)
// ----------------------------------------------------------------------------

__device__ __noinline__ void w12_b4_qmma_fwd_st0(
    const uint2* __restrict__ dp_in,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_bp_sp_off,
    uint32_t s_bp_pk_off,
    uint32_t s_bp_bt_off,
    uint32_t item)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t w_l      = item >> 8;
    const uint32_t x_lo     = item & 255u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 16>(t_in, D_LO, D_HI);
    constexpr size_t   DP_STEP = (size_t)(1u << 12) * 8u;
    constexpr uint32_t BH2_4   = v13_e2m6_bias_h2<4>();
    const uint64_t pol_ld = w12_dp_ld_policy<4>();

    const uint2* din_w = dp_in + (size_t)w_l * 65536u * 8u;
    const uint32_t a_w = s_a_off + (w_l << 11);
    const uint2 af0 = w11_lds_u64(a_w + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_w + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(a_w + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(a_w + ((96u | lane_id) << 3));
    const uint32_t db = (w_e << 12) | (x_lo << 4) | (hn_e << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(db | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_p = din_w + (size_t)(((w_e << 8) | x_lo) * 8u + g);
    uint2 dp = w12_ld_dp_u64<4>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dp = w12_ld_dp_u64<4>(dp_p, pol_ld); dp_p += DP_STEP;
        const uint32_t c0 = __byte_perm(dpx,0u,0x4040u)*16u+BH2_4, c1 = __byte_perm(dpx,0u,0x4141u)*16u+BH2_4;
        const uint32_t c2 = __byte_perm(dpx,0u,0x4242u)*16u+BH2_4, c3 = __byte_perm(dpx,0u,0x4343u)*16u+BH2_4;
        const uint32_t c4 = __byte_perm(dpy,0u,0x4040u)*16u+BH2_4, c5 = __byte_perm(dpy,0u,0x4141u)*16u+BH2_4;
        const uint32_t c6 = __byte_perm(dpy,0u,0x4242u)*16u+BH2_4, c7 = __byte_perm(dpy,0u,0x4343u)*16u+BH2_4;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, c6, c7);
        w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
        w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        w11_h2_argmin(d0d, b01_3, k01_3, ks); w11_h2_argmin(d1d, b23_3, k23_3, ks);
    }
    {
        const uint32_t c0 = __byte_perm(dp.x,0u,0x4040u)*16u+BH2_4, c1 = __byte_perm(dp.x,0u,0x4141u)*16u+BH2_4;
        const uint32_t c2 = __byte_perm(dp.x,0u,0x4242u)*16u+BH2_4, c3 = __byte_perm(dp.x,0u,0x4343u)*16u+BH2_4;
        const uint32_t c4 = __byte_perm(dp.y,0u,0x4040u)*16u+BH2_4, c5 = __byte_perm(dp.y,0u,0x4141u)*16u+BH2_4;
        const uint32_t c6 = __byte_perm(dp.y,0u,0x4242u)*16u+BH2_4, c7 = __byte_perm(dp.y,0u,0x4343u)*16u+BH2_4;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(d1a, b23_0, k23_0, 0x000F000Fu);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, c6, c7);
        w11_h2_argmin(d0b, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(d1b, b23_1, k23_1, 0x000F000Fu);
        w11_h2_argmin(d0c, b01_2, k01_2, 0x000F000Fu); w11_h2_argmin(d1c, b23_2, k23_2, 0x000F000Fu);
        w11_h2_argmin(d0d, b01_3, k01_3, 0x000F000Fu); w11_h2_argmin(d1d, b23_3, k23_3, 0x000F000Fu);
    }
    const uint32_t sh_w = s_sh_off + (w_l << 8);
    const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
    const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
    const uint32_t sh3 = w11_lds_u32(sh_w + ((24u | g) << 2));
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1);
    const uint32_t h0_2 = w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410u), sh2);
    const uint32_t h0_3 = w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410u), sh3);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1);
    const uint32_t h1_2 = w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632u), sh2);
    const uint32_t h1_3 = w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632u), sh3);
    const uint32_t mb = (w_e << 4) | (hn_e << 3);
    const uint32_t o0 = s_mid_base + (swiz_col(mb + n0, g) << 4);
    const uint32_t o1 = s_mid_base + (swiz_col(mb + n1, g) << 4);
    if constexpr (W11_B4_ZERO_PRMT != 0) {
        w11_sts_u128(o0,          make_uint4(__byte_perm(h0_0,h0_0,0x1010u), __byte_perm(h0_0,h0_0,0x3232u), __byte_perm(h0_1,h0_1,0x1010u), __byte_perm(h0_1,h0_1,0x3232u)));
        w11_sts_u128(o0 + 32768u, make_uint4(__byte_perm(h0_2,h0_2,0x1010u), __byte_perm(h0_2,h0_2,0x3232u), __byte_perm(h0_3,h0_3,0x1010u), __byte_perm(h0_3,h0_3,0x3232u)));
        w11_sts_u128(o1,          make_uint4(__byte_perm(h1_0,h1_0,0x1010u), __byte_perm(h1_0,h1_0,0x3232u), __byte_perm(h1_1,h1_1,0x1010u), __byte_perm(h1_1,h1_1,0x3232u)));
        w11_sts_u128(o1 + 32768u, make_uint4(__byte_perm(h1_2,h1_2,0x1010u), __byte_perm(h1_2,h1_2,0x3232u), __byte_perm(h1_3,h1_3,0x1010u), __byte_perm(h1_3,h1_3,0x3232u)));
    } else {
        w11_sts_u128(o0, make_uint4(h0_0, h0_1, h0_2, h0_3));
        w11_sts_u128(o1, make_uint4(h1_0, h1_1, h1_2, h1_3));
    }
    const uint32_t sl0 = w_l << 1;
    const uint64_t pef = v13_l2_policy_evict_first();
    uint8_t* const sp0 = w11_lds_ptr(s_bp_sp_off + (sl0 << 3));
    if (sp0 != nullptr) {
        uint32_t pk0; asm("ld.shared.u8 %0, [%1];" : "=r"(pk0) : "r"(s_bp_pk_off + sl0));
        if (pk0) flush_bp_v13_pack32_n8_b4_cs(sp0, db >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
        else     flush_bp_v13_planar_tail_n8<4>(sp0, w11_lds_u32(s_bp_bt_off + (sl0 << 2)), db >> 3, k01_0, k23_0, k01_1, k23_1, g, t_in, pef);
    }
    uint8_t* const sp1 = w11_lds_ptr(s_bp_sp_off + ((sl0 | 1u) << 3));
    if (sp1 != nullptr) {
        uint32_t pk1; asm("ld.shared.u8 %0, [%1];" : "=r"(pk1) : "r"(s_bp_pk_off + (sl0 | 1u)));
        if (pk1) flush_bp_v13_pack32_n8_b4_cs(sp1, db >> 3, k01_2, k23_2, k01_3, k23_3, lane_id, pef);
        else     flush_bp_v13_planar_tail_n8<4>(sp1, w11_lds_u32(s_bp_bt_off + ((sl0 | 1u) << 2)), db >> 3, k01_2, k23_2, k01_3, k23_3, g, t_in, pef);
    }
}

__device__ __forceinline__ void w12_b4_qmma_fwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_b4,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint8_t* __restrict__ s_bp_pack,
    const uint32_t* __restrict__ s_bp_bt,
    uint32_t W_loc)
{
    const uint32_t s_mid_base  = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t s_a_off     = (uint32_t)__cvta_generic_to_shared(s_a_flat);
    const uint32_t s_sh_off    = (uint32_t)__cvta_generic_to_shared(s_sh_b4);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_lm_mq_off = (uint32_t)__cvta_generic_to_shared(s_lm_mq);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t s_bp_pk_off = (uint32_t)__cvta_generic_to_shared(s_bp_pack);
    const uint32_t s_bp_bt_off = (uint32_t)__cvta_generic_to_shared(s_bp_bt);
    const uint32_t total_items = W_loc * 256u;
    const uint32_t rem_items   = (W_loc == 1u && W12_L2_PIN_B4 != 0) ? (256u % gridDim.x) : 0u;
    const bool     do_msplit   = (rem_items > 0u) && ((rem_items << 1) <= gridDim.x);
    const uint32_t full_end    = do_msplit ? (256u - rem_items) : total_items;

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < full_end; item += gridDim.x) {
        w12_b4_qmma_fwd_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item);
        __syncthreads();
        w11_b4_qmma_fwd_st1(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item);
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        const uint32_t item_half = ((full_end + (blockIdx.x >> 1)) << 1) | (blockIdx.x & 1u);
        w12_b4_m32_fwd_st0<true>(reinterpret_cast<const uint32_t*>(dp_in), s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item_half);
        __syncthreads();
        w12_b4_m32_fwd_st1<true>(reinterpret_cast<uint32_t*>(dp_out), s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item_half);
        __syncthreads();
    }
}

__device__ __noinline__ void w12_b4_qmma_bwd_st0(
    const uint2* __restrict__ dp_in,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_bp_sp_off,
    uint32_t item)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t w_l      = item >> 8;
    const uint32_t x_mid    = item & 255u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_4 = v13_e2m6_bias_h2<4>();
    const uint64_t pol_ld = w12_dp_ld_policy<4>();

    const uint2* din_w = dp_in + (size_t)w_l * 65536u * 8u;
    const uint32_t a_w = s_a_off + (w_l << 11);
    const uint2 af0 = w11_lds_u64(a_w + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_w + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(a_w + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(a_w + ((96u | lane_id) << 3));
    const uint32_t s_base = (x_mid << 8) | (w_e << 4);
    const uint32_t e_init = (((hn_e << 3) | g) << 16) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_p = din_w + (size_t)s_base * 8u + g;
    uint2 dp = w12_ld_dp_u64<4>(dp_p, pol_ld); dp_p += 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dp = w12_ld_dp_u64<4>(dp_p, pol_ld); dp_p += 8u;
        const uint32_t c0 = __byte_perm(dpx,0u,0x4040u)*16u+BH2_4, c1 = __byte_perm(dpx,0u,0x4141u)*16u+BH2_4;
        const uint32_t c2 = __byte_perm(dpx,0u,0x4242u)*16u+BH2_4, c3 = __byte_perm(dpx,0u,0x4343u)*16u+BH2_4;
        const uint32_t c4 = __byte_perm(dpy,0u,0x4040u)*16u+BH2_4, c5 = __byte_perm(dpy,0u,0x4141u)*16u+BH2_4;
        const uint32_t c6 = __byte_perm(dpy,0u,0x4242u)*16u+BH2_4, c7 = __byte_perm(dpy,0u,0x4343u)*16u+BH2_4;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, c6, c7);
        w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
        w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        w11_h2_argmin(d0d, b01_3, k01_3, ks); w11_h2_argmin(d1d, b23_3, k23_3, ks);
    }
    {
        const uint32_t c0 = __byte_perm(dp.x,0u,0x4040u)*16u+BH2_4, c1 = __byte_perm(dp.x,0u,0x4141u)*16u+BH2_4;
        const uint32_t c2 = __byte_perm(dp.x,0u,0x4242u)*16u+BH2_4, c3 = __byte_perm(dp.x,0u,0x4343u)*16u+BH2_4;
        const uint32_t c4 = __byte_perm(dp.y,0u,0x4040u)*16u+BH2_4, c5 = __byte_perm(dp.y,0u,0x4141u)*16u+BH2_4;
        const uint32_t c6 = __byte_perm(dp.y,0u,0x4242u)*16u+BH2_4, c7 = __byte_perm(dp.y,0u,0x4343u)*16u+BH2_4;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(d1a, b23_0, k23_0, 0x000F000Fu);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, c6, c7);
        w11_h2_argmin(d0b, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(d1b, b23_1, k23_1, 0x000F000Fu);
        w11_h2_argmin(d0c, b01_2, k01_2, 0x000F000Fu); w11_h2_argmin(d1c, b23_2, k23_2, 0x000F000Fu);
        w11_h2_argmin(d0d, b01_3, k01_3, 0x000F000Fu); w11_h2_argmin(d1d, b23_3, k23_3, 0x000F000Fu);
    }
    const uint32_t sh_w = s_sh_off + (w_l << 8);
    const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
    const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
    const uint32_t sh3 = w11_lds_u32(sh_w + ((24u | g) << 2));
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1);
    const uint32_t h0_2 = w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410u), sh2);
    const uint32_t h0_3 = w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410u), sh3);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1);
    const uint32_t h1_2 = w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632u), sh2);
    const uint32_t h1_3 = w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632u), sh3);
    const uint32_t r0 = (w_e << 4) | (hn_e << 3) | n0;
    const uint32_t r1 = (w_e << 4) | (hn_e << 3) | n1;
    const uint32_t o0 = s_mid_base + (swiz_col(r0, g) << 4);
    const uint32_t o1 = s_mid_base + (swiz_col(r1, g) << 4);
    if constexpr (W11_B4_ZERO_PRMT != 0) {
        w11_sts_u128(o0,          make_uint4(__byte_perm(h0_0,h0_0,0x1010u), __byte_perm(h0_0,h0_0,0x3232u), __byte_perm(h0_1,h0_1,0x1010u), __byte_perm(h0_1,h0_1,0x3232u)));
        w11_sts_u128(o0 + 32768u, make_uint4(__byte_perm(h0_2,h0_2,0x1010u), __byte_perm(h0_2,h0_2,0x3232u), __byte_perm(h0_3,h0_3,0x1010u), __byte_perm(h0_3,h0_3,0x3232u)));
        w11_sts_u128(o1,          make_uint4(__byte_perm(h1_0,h1_0,0x1010u), __byte_perm(h1_0,h1_0,0x3232u), __byte_perm(h1_1,h1_1,0x1010u), __byte_perm(h1_1,h1_1,0x3232u)));
        w11_sts_u128(o1 + 32768u, make_uint4(__byte_perm(h1_2,h1_2,0x1010u), __byte_perm(h1_2,h1_2,0x3232u), __byte_perm(h1_3,h1_3,0x1010u), __byte_perm(h1_3,h1_3,0x3232u)));
    } else {
        w11_sts_u128(o0, make_uint4(h0_0, h0_1, h0_2, h0_3));
        w11_sts_u128(o1, make_uint4(h1_0, h1_1, h1_2, h1_3));
    }
    const uint32_t g8  = (((x_mid << 4) | w_e) << 1) | hn_e;
    const uint64_t pef = v13_l2_policy_evict_first();
    uint8_t* const bp0_0 = w11_lds_ptr(s_bp_sp_off + ((w_l << 1) << 3));
    uint8_t* const bp0_1 = w11_lds_ptr(s_bp_sp_off + (((w_l << 1) | 1u) << 3));
    if (bp0_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
    if (bp0_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_1, g8, k01_2, k23_2, k01_3, k23_3, lane_id, pef);
}

__device__ __noinline__ void w12_b4_qmma_bwd_st1_last(
    uint2* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_sp_off,
    uint32_t item,
    const uint2* __restrict__ dp_f_in)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t w_l      = item >> 8;
    const uint32_t x_mid    = item & 255u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w11_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP4 = 0xFFF0FFF0u;

    const uint32_t a_w = s_a_off + (w_l << 11) + 1024u;
    const uint2 af0 = w11_lds_u64(a_w + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_w + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(a_w + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(a_w + ((96u | lane_id) << 3));
    const uint32_t e_init = (((hn_e << 3) | g) << 16) | (w_e << 12) | (x_mid << 4);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t sdp_off = s_mid_base + (swiz_col(w_e, g) << 4);
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    uint4 dpa, dpb;
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"       : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+32768];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
    sdp_off += 2048u;
    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, dpa.x, dpa.y);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, dpa.z, dpa.w);
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, dpb.x, dpb.y);
        if constexpr (W11_B4_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP4));
        } else {
            w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        }
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, dpb.z, dpb.w);
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+32768];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
        sdp_off += 2048u;
        if constexpr (W11_B4_ST1_STAMP != 0) {
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP4));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP4)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP4));
            b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP4)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP4));
        } else {
            w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
            w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
            w11_h2_argmin(d0d, b01_3, k01_3, ks); w11_h2_argmin(d1d, b23_3, k23_3, ks);
        }
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, dpa.x, dpa.y);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, dpa.z, dpa.w);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, dpb.x, dpb.y);
        w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, dpb.z, dpb.w);
        if constexpr (W11_B4_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x000F000Fu, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x000F000Fu, M_KEEP4));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x000F000Fu, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x000F000Fu, M_KEEP4));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x000F000Fu, M_KEEP4)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x000F000Fu, M_KEEP4));
            b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, 0x000F000Fu, M_KEEP4)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, 0x000F000Fu, M_KEEP4));
        } else {
            w11_h2_argmin(d0a, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(d1a, b23_0, k23_0, 0x000F000Fu);
            w11_h2_argmin(d0b, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(d1b, b23_1, k23_1, 0x000F000Fu);
            w11_h2_argmin(d0c, b01_2, k01_2, 0x000F000Fu); w11_h2_argmin(d1c, b23_2, k23_2, 0x000F000Fu);
            w11_h2_argmin(d0d, b01_3, k01_3, 0x000F000Fu); w11_h2_argmin(d1d, b23_3, k23_3, 0x000F000Fu);
        }
    }
    uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
    uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
    if constexpr (W11_B4_ST1_STAMP == 0) {
        const uint32_t sh_w = s_sh_off + (w_l << 8) + 128u;
        const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
        const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
        const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
        const uint32_t sh3 = w11_lds_u32(sh_w + ((24u | g) << 2));
        h0.x = w11_h2_add(h0.x, sh0); h0.y = w11_h2_add(h0.y, sh1); h0.z = w11_h2_add(h0.z, sh2); h0.w = w11_h2_add(h0.w, sh3);
        h1.x = w11_h2_add(h1.x, sh0); h1.y = w11_h2_add(h1.y, sh1); h1.z = w11_h2_add(h1.z, sh2); h1.w = w11_h2_add(h1.w, sh3);
    }
    const uint32_t u0  = (hn_e << 3) | n0, u1 = (hn_e << 3) | n1;
    const uint32_t st0 = (u0 << 12) | (w_e << 8) | x_mid;
    const uint32_t st1 = (u1 << 12) | (w_e << 8) | x_mid;
    uint2* const dout_w = dp_out + (size_t)w_l * 65536u * 8u;
    const uint2* dpf_w  = dp_f_in + (size_t)w_l * 65536u * 8u;
    const uint64_t pel  = v13_l2_policy_evict_last();
    const uint64_t pef  = v13_l2_policy_evict_first();
    const uint2 dpf0 = w12_ld_dp_last_u64(&dpf_w[(size_t)st0 * 8u + g], pef);
    const uint2 dpf1 = w12_ld_dp_last_u64(&dpf_w[(size_t)st1 * 8u + g], pef);
    uint4 t0, t1;
    if constexpr (W11_B4_ST1_STAMP != 0) {
        st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<4>(h0, dpf0, t0), pel);
        st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<4>(h1, dpf1, t1), pel);
    } else {
        st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<4, false>(h0, dpf0, t0), pel);
        st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<4, false>(h1, dpf1, t1), pel);
    }
    const uint32_t g8 = (((w_e << 8) | x_mid) << 1) | hn_e;
    const uint32_t rk01_0 = (W11_B4_ST1_STAMP != 0) ? b01_0 : k01_0;
    const uint32_t rk23_0 = (W11_B4_ST1_STAMP != 0) ? b23_0 : k23_0;
    const uint32_t rk01_1 = (W11_B4_ST1_STAMP != 0) ? b01_1 : k01_1;
    const uint32_t rk23_1 = (W11_B4_ST1_STAMP != 0) ? b23_1 : k23_1;
    const uint32_t rk01_2 = (W11_B4_ST1_STAMP != 0) ? b01_2 : k01_2;
    const uint32_t rk23_2 = (W11_B4_ST1_STAMP != 0) ? b23_2 : k23_2;
    const uint32_t rk01_3 = (W11_B4_ST1_STAMP != 0) ? b01_3 : k01_3;
    const uint32_t rk23_3 = (W11_B4_ST1_STAMP != 0) ? b23_3 : k23_3;
    uint8_t* const bp1_0 = w11_lds_ptr(s_bp_sp_off + 32u + ((w_l << 1) << 3));
    uint8_t* const bp1_1 = w11_lds_ptr(s_bp_sp_off + 32u + (((w_l << 1) | 1u) << 3));
    if (bp1_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_0, g8, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
    if (bp1_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_1, g8, rk01_2, rk23_2, rk01_3, rk23_3, lane_id, pef);
    uint32_t mh0 = w11_h2_min(t0.x, t1.x), mh1 = w11_h2_min(t0.y, t1.y);
    uint32_t mh2 = w11_h2_min(t0.z, t1.z), mh3 = w11_h2_min(t0.w, t1.w);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = v16_tot2b_h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
        const uint32_t off = s_lm_mq_off + (w_l << 8);
        w11_atom_min_u32(off + ((g      ) << 2),  em.x        & 0xFFu);
        w11_atom_min_u32(off + ((g +  8u) << 2), (em.x >>  8) & 0xFFu);
        w11_atom_min_u32(off + ((g + 16u) << 2), (em.x >> 16) & 0xFFu);
        w11_atom_min_u32(off + ((g + 24u) << 2), (em.x >> 24) & 0xFFu);
        w11_atom_min_u32(off + ((g + 32u) << 2),  em.y        & 0xFFu);
        w11_atom_min_u32(off + ((g + 40u) << 2), (em.y >>  8) & 0xFFu);
        w11_atom_min_u32(off + ((g + 48u) << 2), (em.y >> 16) & 0xFFu);
        w11_atom_min_u32(off + ((g + 56u) << 2), (em.y >> 24) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __forceinline__ void w12_b4_qmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_b4,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    uint32_t W_loc,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t s_mid_base  = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t s_a_off     = (uint32_t)__cvta_generic_to_shared(s_a_flat);
    const uint32_t s_sh_off    = (uint32_t)__cvta_generic_to_shared(s_sh_b4);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_lm_mq_off = (uint32_t)__cvta_generic_to_shared(s_lm_mq);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t total_items = W_loc * 256u;
    const uint32_t rem_items   = (W_loc == 1u && W12_L2_PIN_B4 != 0) ? (256u % gridDim.x) : 0u;
    const bool     do_msplit   = (rem_items > 0u) && ((rem_items << 1) <= gridDim.x);
    const uint32_t full_end    = do_msplit ? (256u - rem_items) : total_items;

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < full_end; item += gridDim.x) {
        w12_b4_qmma_bwd_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, item);
        __syncthreads();
        if constexpr (IS_LAST) {
            w12_b4_qmma_bwd_st1_last(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, item, dp_f_in);
        } else {
            w11_b4_qmma_bwd_st1<false>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, item, nullptr);
        }
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        const uint32_t item_half = ((full_end + (blockIdx.x >> 1)) << 1) | (blockIdx.x & 1u);
        w12_b4_m32_bwd_st0<true>(reinterpret_cast<const uint32_t*>(dp_in), s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, item_half);
        __syncthreads();
        w12_b4_m32_bwd_st1<IS_LAST, true>(reinterpret_cast<uint32_t*>(dp_out), s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, item_half, reinterpret_cast<const uint32_t*>(dp_f_in));
        __syncthreads();
    }
}

// ----------------------------------------------------------------------------
// 4C. B=5 M=48 2-Step Cache-Policy-Fixed + Grouped 3-QMMA Shadow-Scheduled st1
//   - Fixes dropped L2::evict_last on DP_in & evict_first on IS_LAST DP_f!
//   - Eliminates 28-cycle st=15 + NOP st=13 stall in Fwd/Bwd st1 via
//     w12_qmma_16816_x3_inplace + shadow-scheduled OTF/LDS!
// ----------------------------------------------------------------------------

__device__ __noinline__ void w12_b5_qmma_fwd_st0(
    const uint2* __restrict__ dp_in,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld = w12_dp_ld_policy<5>();

    const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
    const uint32_t db0 = (warp_id << 10) | (x_lo << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_lp = dp_in + ((size_t)w_l * 32768u + (size_t)((warp_id << 5) | x_lo)) * 8u + g;
    uint2 dlo = w12_ld_dp_u64<5>(dp_lp, pol_ld); dp_lp += 1024u * 8u;
    uint32_t c0 = __byte_perm(dlo.x,0u,0x4040u)*16u+BH2_5, c1 = __byte_perm(dlo.x,0u,0x4141u)*16u+BH2_5;
    uint32_t c2 = __byte_perm(dlo.x,0u,0x4242u)*16u+BH2_5, c3 = __byte_perm(dlo.x,0u,0x4343u)*16u+BH2_5;
    uint32_t c4 = __byte_perm(dlo.y,0u,0x4040u)*16u+BH2_5, c5 = __byte_perm(dlo.y,0u,0x4141u)*16u+BH2_5;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
    uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        dlo = w12_ld_dp_u64<5>(dp_lp, pol_ld); dp_lp += 1024u * 8u;
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
        w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        c0 = __byte_perm(dlo.x,0u,0x4040u)*16u+BH2_5; c1 = __byte_perm(dlo.x,0u,0x4141u)*16u+BH2_5;
        c2 = __byte_perm(dlo.x,0u,0x4242u)*16u+BH2_5; c3 = __byte_perm(dlo.x,0u,0x4343u)*16u+BH2_5;
        c4 = __byte_perm(dlo.y,0u,0x4040u)*16u+BH2_5; c5 = __byte_perm(dlo.y,0u,0x4141u)*16u+BH2_5;
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, 0x001F001Fu); w11_h2_argmin(d1a, b23_0, k23_0, 0x001F001Fu);
        w11_h2_argmin(d0b, b01_1, k01_1, 0x001F001Fu); w11_h2_argmin(d1b, b23_1, k23_1, 0x001F001Fu);
        w11_h2_argmin(d0c, b01_2, k01_2, 0x001F001Fu); w11_h2_argmin(d1c, b23_2, k23_2, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u) * 4u;
    const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
    const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
    const uint32_t mb  = (warp_id << 5) | (sub << 3);
    const uint32_t sw0 = swiz_col(mb + (t_in << 1), g), sw1 = swiz_col(mb + ((t_in << 1) | 1u), g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0 << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0 << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410u), sh2)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1 << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632u), sh2)) : "memory");
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v13_pack40_n8_b5_cs(bp0_w, db0 >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
        flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, db0 >> 3, k01_2, k23_2, g, t_in, lane_id, pef);
    }
}

__device__ __noinline__ void w12_b5_qmma_fwd_st1(
    uint2* __restrict__ dp_out,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP5 = 0xFFE0FFE0u;

    const uint2 af0 = g_a_cta[w_l * 192u + 96u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 128u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 160u + lane_id];
    const uint32_t sw_st1 = swiz_col(warp_id, g);
    uint32_t slo_off = s_dyn_off + (sw_st1 << 3);
    uint32_t shi_off = s_dyn_off + 65536u + (sw_st1 << 2);
    const uint32_t db0 = (x_lo << 10) | (warp_id << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint2 dlo; uint32_t dhi;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
    uint32_t c0 = __byte_perm(dlo.x,dlo.x,0x1010u), c1 = __byte_perm(dlo.x,dlo.x,0x3232u);
    uint32_t c2 = __byte_perm(dlo.y,dlo.y,0x1010u), c3 = __byte_perm(dlo.y,dlo.y,0x3232u);
    uint32_t c4 = __byte_perm(dhi,dhi,0x1010u),     c5 = __byte_perm(dhi,dhi,0x3232u);
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
    uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        // Software-pipelined c0..c5: ALL 3 QMMAs overlap (0 reg aliasing, 0 NOP, st=97 vs V20 121!)
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
        if constexpr (W11_B5_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP5)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP5));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP5)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP5));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP5)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
            w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
            w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        }
        c0 = __byte_perm(dlo.x,dlo.x,0x1010u); c1 = __byte_perm(dlo.x,dlo.x,0x3232u);
        c2 = __byte_perm(dlo.y,dlo.y,0x1010u); c3 = __byte_perm(dlo.y,dlo.y,0x3232u);
        c4 = __byte_perm(dhi,dhi,0x1010u);     c5 = __byte_perm(dhi,dhi,0x3232u);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, c4, c5);
        if constexpr (W11_B5_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x001F001Fu, M_KEEP5)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x001F001Fu, M_KEEP5));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x001F001Fu, M_KEEP5)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x001F001Fu, M_KEEP5));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x001F001Fu, M_KEEP5)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x001F001Fu, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0, k01_0, 0x001F001Fu); w11_h2_argmin(d1a, b23_0, k23_0, 0x001F001Fu);
            w11_h2_argmin(d0b, b01_1, k01_1, 0x001F001Fu); w11_h2_argmin(d1b, b23_1, k23_1, 0x001F001Fu);
            w11_h2_argmin(d0c, b01_2, k01_2, 0x001F001Fu); w11_h2_argmin(d1c, b23_2, k23_2, 0x001F001Fu);
        }
    }
    uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410u), r0y = __byte_perm(b01_1, b23_1, 0x5410u), h0z = __byte_perm(b01_2, b23_2, 0x5410u);
    uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632u), r1y = __byte_perm(b01_1, b23_1, 0x7632u), h1z = __byte_perm(b01_2, b23_2, 0x7632u);
    if constexpr (W11_B5_ST1_STAMP == 0) {
        const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u + 24u) * 4u;
        const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
        const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
        const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
        r0x = w11_h2_add(r0x, sh0); r0y = w11_h2_add(r0y, sh1); h0z = w11_h2_add(h0z, sh2);
        r1x = w11_h2_add(r1x, sh0); r1y = w11_h2_add(r1y, sh1); h1z = w11_h2_add(h1z, sh2);
    }
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    uint2* const dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel   = v13_l2_policy_evict_last();
    if constexpr (W11_B5_ST1_STAMP != 0) {
        st_dp_na_el_u64(&dout_lo[(size_t)(db0 + n0_l) * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r0x, r0y), v18_h2pair_halfshift_to_e2m6<5>(h0z, 0x38003800u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0 + n1_l) * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r1x, r1y), v18_h2pair_halfshift_to_e2m6<5>(h1z, 0x38003800u)), pel);
    } else {
        st_dp_na_el_u64(&dout_lo[(size_t)(db0 + n0_l) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0x, r0y), h2pair_to_e2m6<5>(h0z, 0u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0 + n1_l) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1x, r1y), h2pair_to_e2m6<5>(h1z, 0u)), pel);
    }
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        const uint32_t rk01_0 = (W11_B5_ST1_STAMP != 0) ? b01_0 : k01_0;
        const uint32_t rk23_0 = (W11_B5_ST1_STAMP != 0) ? b23_0 : k23_0;
        const uint32_t rk01_1 = (W11_B5_ST1_STAMP != 0) ? b01_1 : k01_1;
        const uint32_t rk23_1 = (W11_B5_ST1_STAMP != 0) ? b23_1 : k23_1;
        const uint32_t rk01_2 = (W11_B5_ST1_STAMP != 0) ? b01_2 : k01_2;
        const uint32_t rk23_2 = (W11_B5_ST1_STAMP != 0) ? b23_2 : k23_2;
        flush_bp_v13_pack40_n8_b5_cs(bp1_w, db0 >> 3, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
        flush_bp_v13_pack20_n8_b5_ef(bp1_w + 655360u, db0 >> 3, rk01_2, rk23_2, g, t_in, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(r0x, r1x), mh1 = w11_h2_min(r0y, r1y), mh2 = w11_h2_min(h0z, h1z);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    if (t_in == 0u) {
        const uint32_t e0 = (W11_B5_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<5>(mh0, mh1) : h2pair_to_e2m6<5>(mh0, mh1);
        const uint32_t e1 = (W11_B5_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<5>(mh2, 0x38003800u) : h2pair_to_e2m6<5>(mh2, 0u);
        w11_atom_min_u32(s_mq_sh_off + ((g      ) << 2),  e0        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g +  8u) << 2), (e0 >>  8) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 16u) << 2), (e0 >> 16) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 24u) << 2), (e0 >> 24) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 32u) << 2),  e1        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 40u) << 2), (e1 >>  8) & 0xFFu);
    }
}

__device__ __forceinline__ void w12_b5_qmma_fwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_sh,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc)
{
    const uint32_t s_dyn_off   = (uint32_t)__cvta_generic_to_shared(s_dyn_smem);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_mq_sh_off = (uint32_t)__cvta_generic_to_shared(s_mq_sh);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t total_items = W_loc << 5;
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_qmma_fwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        if (threadIdx.x < 48u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_qmma_fwd_st1(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        __syncthreads();
        if (threadIdx.x < 48u) atomicMin(&g_mq_out[(item >> 5) * 48u + threadIdx.x], s_mq_sh[threadIdx.x]);
        __syncthreads();
    }
}

__device__ __noinline__ void w12_b5_qmma_bwd_st0(
    const uint2* __restrict__ dp_in,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld = w12_dp_ld_policy<5>();

    const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
    const uint32_t s_base = (x_mid << 10) | (warp_id << 5);
    const uint32_t e_init = (((sub << 3) | g) << 15) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_lp = dp_in + ((size_t)w_l * 32768u + (size_t)s_base) * 8u + g;
    uint2 dlo = w12_ld_dp_u64<5>(dp_lp, pol_ld); dp_lp += 8u;
    uint32_t c0 = __byte_perm(dlo.x,0u,0x4040u)*16u+BH2_5, c1 = __byte_perm(dlo.x,0u,0x4141u)*16u+BH2_5;
    uint32_t c2 = __byte_perm(dlo.x,0u,0x4242u)*16u+BH2_5, c3 = __byte_perm(dlo.x,0u,0x4343u)*16u+BH2_5;
    uint32_t c4 = __byte_perm(dlo.y,0u,0x4040u)*16u+BH2_5, c5 = __byte_perm(dlo.y,0u,0x4141u)*16u+BH2_5;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
    uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        dlo = w12_ld_dp_u64<5>(dp_lp, pol_ld); dp_lp += 8u;
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
        w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        c0 = __byte_perm(dlo.x,0u,0x4040u)*16u+BH2_5; c1 = __byte_perm(dlo.x,0u,0x4141u)*16u+BH2_5;
        c2 = __byte_perm(dlo.x,0u,0x4242u)*16u+BH2_5; c3 = __byte_perm(dlo.x,0u,0x4343u)*16u+BH2_5;
        c4 = __byte_perm(dlo.y,0u,0x4040u)*16u+BH2_5; c5 = __byte_perm(dlo.y,0u,0x4141u)*16u+BH2_5;
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, 0x001F001Fu); w11_h2_argmin(d1a, b23_0, k23_0, 0x001F001Fu);
        w11_h2_argmin(d0b, b01_1, k01_1, 0x001F001Fu); w11_h2_argmin(d1b, b23_1, k23_1, 0x001F001Fu);
        w11_h2_argmin(d0c, b01_2, k01_2, 0x001F001Fu); w11_h2_argmin(d1c, b23_2, k23_2, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u) * 4u;
    const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
    const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
    const uint32_t r0 = (warp_id << 5) | (sub << 3) | (t_in << 1);
    const uint32_t r1 = r0 | 1u;
    const uint32_t sw0 = swiz_col(r0, g), sw1 = swiz_col(r1, g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0 << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0 << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410u), sh2)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1 << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632u), sh2)) : "memory");
    const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v13_pack40_n8_b5_cs(bp0_w, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
        flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, g8, k01_2, k23_2, g, t_in, lane_id, pef);
    }
}

template <bool IS_LAST = false>
__device__ __noinline__ void w12_b5_qmma_bwd_st1(
    uint2* __restrict__ dp_out,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_sub,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub      = item_sub & 3u;
    const uint32_t item     = item_sub >> 2;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP5 = 0xFFE0FFE0u;

    const uint2 af0 = g_a_cta[w_l * 192u + 96u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 128u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 160u + lane_id];
    const uint32_t sw_st1 = swiz_col(warp_id, g);
    uint32_t slo_off = s_dyn_off + (sw_st1 << 3);
    uint32_t shi_off = s_dyn_off + 65536u + (sw_st1 << 2);
    const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint2 dlo; uint32_t dhi;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
    uint32_t c0 = __byte_perm(dlo.x,dlo.x,0x1010u), c1 = __byte_perm(dlo.x,dlo.x,0x3232u);
    uint32_t c2 = __byte_perm(dlo.y,dlo.y,0x1010u), c3 = __byte_perm(dlo.y,dlo.y,0x3232u);
    uint32_t c4 = __byte_perm(dhi,dhi,0x1010u),     c5 = __byte_perm(dhi,dhi,0x3232u);
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
    uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
        if constexpr (W11_B5_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP5)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP5));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP5)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP5));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP5)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
            w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
            w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        }
        c0 = __byte_perm(dlo.x,dlo.x,0x1010u); c1 = __byte_perm(dlo.x,dlo.x,0x3232u);
        c2 = __byte_perm(dlo.y,dlo.y,0x1010u); c3 = __byte_perm(dlo.y,dlo.y,0x3232u);
        c4 = __byte_perm(dhi,dhi,0x1010u);     c5 = __byte_perm(dhi,dhi,0x3232u);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, c4, c5);
        if constexpr (W11_B5_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x001F001Fu, M_KEEP5)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x001F001Fu, M_KEEP5));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x001F001Fu, M_KEEP5)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x001F001Fu, M_KEEP5));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x001F001Fu, M_KEEP5)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x001F001Fu, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0, k01_0, 0x001F001Fu); w11_h2_argmin(d1a, b23_0, k23_0, 0x001F001Fu);
            w11_h2_argmin(d0b, b01_1, k01_1, 0x001F001Fu); w11_h2_argmin(d1b, b23_1, k23_1, 0x001F001Fu);
            w11_h2_argmin(d0c, b01_2, k01_2, 0x001F001Fu); w11_h2_argmin(d1c, b23_2, k23_2, 0x001F001Fu);
        }
    }
    uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410u), r0y = __byte_perm(b01_1, b23_1, 0x5410u), h0z = __byte_perm(b01_2, b23_2, 0x5410u);
    uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632u), r1y = __byte_perm(b01_1, b23_1, 0x7632u), h1z = __byte_perm(b01_2, b23_2, 0x7632u);
    if constexpr (W11_B5_ST1_STAMP == 0) {
        const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u + 24u) * 4u;
        const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
        const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
        const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
        r0x = w11_h2_add(r0x, sh0); r0y = w11_h2_add(r0y, sh1); h0z = w11_h2_add(h0z, sh2);
        r1x = w11_h2_add(r1x, sh0); r1y = w11_h2_add(r1y, sh1); h1z = w11_h2_add(h1z, sh2);
    }
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    const uint32_t st0  = (((sub << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1  = (((sub << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    uint2* const dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel   = v13_l2_policy_evict_last();
    const uint64_t pef   = v13_l2_policy_evict_first();
    uint32_t mh0, mh1, mh2;
    if constexpr (IS_LAST) {
        const uint2* dpf_lo = dp_f_in + (size_t)w_l * 32768u * 8u;
        const uint2  dpf0   = w12_ld_dp_last_u64(&dpf_lo[(size_t)st0 * 8u + g], pef);
        const uint2  dpf1   = w12_ld_dp_last_u64(&dpf_lo[(size_t)st1 * 8u + g], pef);
        uint32_t t0x, t0y, t0z, t1x, t1y, t1z;
        if constexpr (W11_B5_ST1_STAMP != 0) {
            uint32_t dummy_z;
            const uint32_t qx0 = v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(r0x, r0y, dpf0.x, t0x, t0y);
            const uint32_t qy0 = v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(h0z, 0x38003800u, dpf0.y, t0z, dummy_z);
            st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], make_uint2(qx0, qy0 & 0xFFFFu), pel);
            const uint32_t qx1 = v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(r1x, r1y, dpf1.x, t1x, t1y);
            const uint32_t qy1 = v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(h1z, 0x38003800u, dpf1.y, t1z, dummy_z);
            st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], make_uint2(qx1, qy1 & 0xFFFFu), pel);
        } else {
            st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r0x, r0y, h0z, dpf0, t0x, t0y, t0z), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r1x, r1y, h1z, dpf1, t1x, t1y, t1z), pel);
        }
        mh0 = w11_h2_min(t0x, t1x); mh1 = w11_h2_min(t0y, t1y); mh2 = w11_h2_min(t0z, t1z);
    } else {
        if constexpr (W11_B5_ST1_STAMP != 0) {
            st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r0x, r0y), v18_h2pair_halfshift_to_e2m6<5>(h0z, 0x38003800u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r1x, r1y), v18_h2pair_halfshift_to_e2m6<5>(h1z, 0x38003800u)), pel);
        } else {
            st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0x, r0y), h2pair_to_e2m6<5>(h0z, 0u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1x, r1y), h2pair_to_e2m6<5>(h1z, 0u)), pel);
        }
        mh0 = w11_h2_min(r0x, r1x); mh1 = w11_h2_min(r0y, r1y); mh2 = w11_h2_min(h0z, h1z);
    }
    const uint32_t g8 = (((warp_id << 5) | x_mid) << 2) | sub;
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint32_t rk01_0 = (W11_B5_ST1_STAMP != 0) ? b01_0 : k01_0;
        const uint32_t rk23_0 = (W11_B5_ST1_STAMP != 0) ? b23_0 : k23_0;
        const uint32_t rk01_1 = (W11_B5_ST1_STAMP != 0) ? b01_1 : k01_1;
        const uint32_t rk23_1 = (W11_B5_ST1_STAMP != 0) ? b23_1 : k23_1;
        const uint32_t rk01_2 = (W11_B5_ST1_STAMP != 0) ? b01_2 : k01_2;
        const uint32_t rk23_2 = (W11_B5_ST1_STAMP != 0) ? b23_2 : k23_2;
        flush_bp_v13_pack40_n8_b5_cs(bp1_w, g8, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
        flush_bp_v13_pack20_n8_b5_ef(bp1_w + 655360u, g8, rk01_2, rk23_2, g, t_in, lane_id, pef);
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    if (t_in == 0u) {
        const uint32_t e0 = IS_LAST ? v16_tot2b_h2pair_to_e2m6<5>(mh0, mh1)
                                    : ((W11_B5_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<5>(mh0, mh1) : h2pair_to_e2m6<5>(mh0, mh1));
        const uint32_t e1 = IS_LAST ? v16_tot2b_h2pair_to_e2m6<5>(mh2, 0x7BFF7BFFu)
                                    : ((W11_B5_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<5>(mh2, 0x38003800u) : h2pair_to_e2m6<5>(mh2, 0u));
        w11_atom_min_u32(s_mq_sh_off + ((g      ) << 2),  e0        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g +  8u) << 2), (e0 >>  8) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 16u) << 2), (e0 >> 16) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 24u) << 2), (e0 >> 24) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 32u) << 2),  e1        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 40u) << 2), (e1 >>  8) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __forceinline__ void w12_b5_qmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_mq_sh,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t s_dyn_off   = (uint32_t)__cvta_generic_to_shared(s_dyn_smem);
    const uint32_t s_b0_off    = (uint32_t)__cvta_generic_to_shared(s_b0_e4);
    const uint32_t s_mq_sh_off = (uint32_t)__cvta_generic_to_shared(s_mq_sh);
    const uint32_t s_bp_sp_off = (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]);
    const uint32_t total_items = W_loc << 5;
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_qmma_bwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        if (threadIdx.x < 48u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w12_b5_qmma_bwd_st1<IS_LAST>(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub, dp_f_in);
        }
        __syncthreads();
        if (threadIdx.x < 48u) atomicMin(&g_mq_out[(item >> 5) * 48u + threadIdx.x], s_mq_sh[threadIdx.x]);
        __syncthreads();
    }
}
