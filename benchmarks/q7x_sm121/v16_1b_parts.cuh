#pragma once
// ============================================================================
// v16_1b_parts.cuh — V16.1b Verified Modular Kernel Upgrades (GB10 sm_121a)
//   Include inside q7x_hotswap_v16_1.cu after v16_b4_hmma_fwd_2s() and before
//   k_pair_fwd_g_w().
//
// Contents:
//   1. Target 1: B=5 Tail BI-WAVA (72t / 36t / 12t / 8t) + Concurrent 32+16
//      CTA Fwd/Bwd (12t & 8t -> Backward Pass 100% Free!):
//        - flush_bp_v16_pack15_b5 / read_bp_v16_pack15_b5    (12t:  8*N5/step)
//        - flush_bp_v16_pack10_b5 / read_bp_v16_pack10_b5    ( 8t:  5*N5/step)
//        - flush_bp_v16_pack20_10_b5 / read_bp_v16_pack20_10_b5 (24t: 15*N5/step)
//        - v16_b5_72t_fwd_2s / v16_b5_72t_bwd_2s             (W=3 x M=24, uint32 DP)
//        - v16_b5_36t_fwd_2s / v16_b5_36t_bwd_2s             (W=3 x M=12, uint16 DP)
//        - v16_b5_12t8t_conc_2s<IS_8T, IS_GSS>               (Conc 32+16 CTAs)
//        - v16_b5_tail_collect_cands<M_SLICE>
//        - v16_b5_tail_eval<M_SLICE, IS_GSS>
//        - v16_b5_tail_collect_and_eval<M_SLICE, IS_GSS>
//   2. Target 2A Item 5: st==1 Lossless LSB-Stamping in B=3/4 Fwd & Bwd
//      (0 local spills, 0 k-leakage, 100% bit-exact B=3, 0 active-band diff B=4):
//        - make_v16_a_e2m6_st1bias<B>
//        - h2pair_pos_to_e2m6_b3<B> / h2pair_pos_to_e2m6_b4<B> / h2u4_pos_to_e2m6<B>
//        - v16b_b3_hmma_fwd_2s / v16b_b3_hmma_bwd_2s
//        - v16b_b4_hmma_fwd_2s / v16b_b4_hmma_bwd_2s
// ============================================================================

// Private sub-grid barriers for Concurrent 32+16 CTA Fwd+Bwd (reset before entry grid_barrier_v13)
__device__ uint32_t g_sub_bar[2];

// ============================================================================
// Low-Level PTX Helpers (L1::no_allocate + L2::cache_hint, Sub-Grid Barrier)
// ============================================================================

__device__ __forceinline__ void v16_sub_barrier(
    uint32_t* __restrict__ bar_ptr,
    uint32_t& expected,
    uint32_t group_size)
{
    __syncthreads();
    if (threadIdx.x == 0u) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                     :: "l"(bar_ptr) : "memory");
        expected += group_size;
        while (ld_relaxed_gpu_u32(bar_ptr) < expected) {
            __nanosleep(32);
        }
        asm volatile("fence.acquire.gpu;" ::: "memory");
    }
    __syncthreads();
}

__device__ __forceinline__ uint16_t ld_dp_na_el_u16(const uint16_t* ptr, uint64_t pol_el) {
    uint16_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol_el));
    return v;
}

__device__ __forceinline__ void st_dp_na_el_u16(uint16_t* ptr, uint16_t v, uint64_t pol_el) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u16 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v), "l"(pol_el));
}

__device__ __forceinline__ void st_bp_na_ef_u8_pred(
    uint8_t* ptr, uint8_t val, uint64_t pol_ef, uint32_t pred)
{
    uint32_t vv = (uint32_t)val;
    asm volatile("{\n\t.reg .pred %%p;\n\tsetp.ne.u32 %%p, %3, 0;\n\t"
                 "@%%p st.global.L1::no_allocate.L2::cache_hint.u8 [%0], %1, %2;\n\t}\n"
                 :: "l"(ptr), "r"(vv), "l"(pol_ef), "r"(pred) : "memory");
}

// ============================================================================
// E2M6 Positive-Shifted (st==1 LSB-Stamped) & Single-u16 Conversion Helpers
// ============================================================================

template <int B>
__device__ __forceinline__ uint16_t h2_to_e2m6_u16(uint32_t h0) {
    constexpr uint32_t HMAX2  = v13_e2m6_hmax_h2<B>();
    constexpr uint32_t HBIAS2 = v13_e2m6_bias_h2<B>();
    constexpr uint32_t SUB2   = v13_e2m6_sub_h2<B>();
    uint32_t a;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(h0), "r"(0u));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HMAX2));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HBIAS2));
    return (uint16_t)__byte_perm((a - SUB2) >> 4, 0u, 0x4420u);
}

template <int B>
__device__ __forceinline__ constexpr uint32_t v16_e2m6_hmax_pos_h2() {
    return (v13_e2m6_mode<B>() == 2) ? 0x4BF04BF0u
         : ((v13_e2m6_mode<B>() == 1) ? 0x4FF04FF0u : 0x53F053F0u);
}

// B=3 st==1 3-bit stamped (bits [2:0] hold k in 0..7; bit 3 is exact round bit -> 100% bit-exact!)
template <int B>
__device__ __forceinline__ uint32_t h2pair_pos_to_e2m6_b3(uint32_t h0, uint32_t h1) {
    constexpr uint32_t HMAX2 = v16_e2m6_hmax_pos_h2<B>();
    constexpr uint32_t HMIN2 = v13_e2m6_bias_h2<B>();
    constexpr uint32_t SUB2  = v13_e2m6_sub_h2<B>();
    uint32_t a, b;
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(h0), "r"(HMAX2));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(h1), "r"(HMAX2));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HMIN2));
    return __byte_perm((a - SUB2) >> 4, (b - SUB2) >> 4, 0x6420u);
}

// B=4 st==1 4-bit stamped (bits [3:0] hold k in 0..15; subtract exact HMIN2 so >>4 discards [3:0] with 0 k-leakage!)
template <int B>
__device__ __forceinline__ uint32_t h2pair_pos_to_e2m6_b4(uint32_t h0, uint32_t h1) {
    constexpr uint32_t HMAX2 = v16_e2m6_hmax_pos_h2<B>();
    constexpr uint32_t HMIN2 = v13_e2m6_bias_h2<B>();
    uint32_t a, b;
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(h0), "r"(HMAX2));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(h1), "r"(HMAX2));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HMIN2));
    return __byte_perm((a - HMIN2) >> 4, (b - HMIN2) >> 4, 0x6420u);
}

template <int B>
__device__ __forceinline__ uint2 h2u4_pos_to_e2m6(uint4 h) {
    if constexpr (B == 3) {
        return make_uint2(h2pair_pos_to_e2m6_b3<3>(h.x, h.y), h2pair_pos_to_e2m6_b3<3>(h.z, h.w));
    } else {
        return make_uint2(h2pair_pos_to_e2m6_b4<B>(h.x, h.y), h2pair_pos_to_e2m6_b4<B>(h.z, h.w));
    }
}

// A-fragment builder with +BIAS shift in st==1 for lossless LSB-stamping in B=3/4:
//   - is_step0 == true  : identical to make_v13_a_e2m6<B> (s_mid centered at >= 0, full FP16 precision)
//   - is_step0 == false : shifts output by +BIAS_F (B=3, bit-exact) or +(BIAS_F + 0.5*BIAS_F/64) (B=4, exact rounding in [0, BIAS_F))
template <int B>
__device__ __forceinline__ uint2 make_v16_a_e2m6_st1bias(
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tile_base16,
    uint32_t mq_base16,
    uint32_t n_tiles,
    uint32_t q_idx,
    int t_rel,
    uint32_t l_id,
    bool is_step0,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr uint32_t BIAS_U16 = v13_e2m6_bias_u16<B>();
    constexpr float    BIAS_F   = v13_e2m6_bias_f<B>();
    constexpr float    ST1_ADD  = (B == 3) ? BIAS_F
                                : ((B == 4) ? (BIAS_F + 0.5f * (BIAS_F / 64.0f)) : 0.0f);
    const uint32_t g    = l_id >> 2;
    const uint32_t t_in = l_id & 3u;
    const uint32_t m0_i = tile_base16 + g;
    const uint32_t m1_i = tile_base16 + g + 8u;
    const uint32_t q0_e = (tile_cuts != nullptr && m0_i < n_tiles) ? ((q_idx + (uint32_t)ld_cg_u8(&tile_cuts[m0_i])) & 63u) : q_idx;
    const uint32_t q1_e = (tile_cuts != nullptr && m1_i < n_tiles) ? ((q_idx + (uint32_t)ld_cg_u8(&tile_cuts[m1_i])) & 63u) : q_idx;
    const float4 q0 = (m0_i < n_tiles)
        ? ld_cg_f4(&X_quads[(size_t)m0_i * 64u + q0_e]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 q1 = (m1_i < n_tiles)
        ? ld_cg_f4(&X_quads[(size_t)m1_i * 64u + q1_e]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    uint2 out;
    if (t_in == 0u) {
        out.x = pack_h2(__float2half_rn(-2.0f * q0.x), __float2half_rn(-2.0f * q0.y));
        out.y = pack_h2(__float2half_rn(-2.0f * q1.x), __float2half_rn(-2.0f * q1.y));
    } else if (t_in == 1u) {
        out.x = pack_h2(__float2half_rn(-2.0f * q0.z), __float2half_rn(-2.0f * q0.w));
        out.y = pack_h2(__float2half_rn(-2.0f * q1.z), __float2half_rn(-2.0f * q1.w));
    } else if (t_in == 2u) {
        float pm0 = 0.0f, pm1 = 0.0f;
        if (is_step0 && t_rel > 0) {
            const uint32_t m0 = ld_cg_u32(&mq_in[mq_base16 + g]);
            const uint32_t m1 = ld_cg_u32(&mq_in[mq_base16 + g + 8u]);
            pm0 = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (m0 << 4)))) - BIAS_F;
            pm1 = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (m1 << 4)))) - BIAS_F;
        }
        const float n2_0 = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w;
        const float n2_1 = q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        const float b0_s = is_step0 ? (BIAS_F + pm0) : (-ST1_ADD);
        const float b1_s = is_step0 ? (BIAS_F + pm1) : (-ST1_ADD);
        const float s0   = b0_s + (v13_quad_lb(q0) - n2_0);
        const float s1   = b1_s + (v13_quad_lb(q1) - n2_1);
        out.x = pack_h2(__float2half_rn(1.0f), __hneg(__float2half_rn(s0)));
        out.y = pack_h2(__float2half_rn(1.0f), __hneg(__float2half_rn(s1)));
    } else {
        out.x = 0u;
        out.y = 0u;
    }
    return out;
}

// ============================================================================
// TARGET 1A: Zero-Branch Coalesced B=5 Tail BP Pack / Unpack
//   - PACK15_U16  (12 tiles):  8*N5 = 262,144 B/step (bwd_off 16 MiB / 12 MiB GSS)
//   - PACK10      ( 8 tiles):  5*N5 = 163,840 B/step (bwd_off 10 MiB /  8 MiB GSS)
//   - PACK20+10   (24 tiles): 15*N5 = 491,520 B/step (bwd_off 32 MiB / 24 MiB GSS)
// ============================================================================

template <uint32_t M_SLICE>
__host__ __device__ constexpr size_t v16_b5_tail_step_stride() {
    static_assert(M_SLICE == 24u || M_SLICE == 12u || M_SLICE == 8u, "Invalid B=5 tail M_SLICE");
    constexpr size_t N5 = 32768u;
    if constexpr (M_SLICE == 24u) return 15u * N5; // 491,520 B (PACK20 + PACK10)
    else if constexpr (M_SLICE == 12u) return 8u * N5;  // 262,144 B (PACK15_U16)
    else return 5u * N5;                                 // 163,840 B (PACK10)
}

template <uint32_t M_SLICE, bool IS_GSS = false>
__host__ __device__ constexpr size_t v16_b5_tail_bwd_off() {
    static_assert(M_SLICE == 24u || M_SLICE == 12u || M_SLICE == 8u, "Invalid B=5 tail M_SLICE");
    constexpr size_t MiB = (size_t)1u << 20;
    if constexpr (M_SLICE == 24u) return IS_GSS ? (24u * MiB) : (32u * MiB);
    else if constexpr (M_SLICE == 12u) return IS_GSS ? (12u * MiB) : (16u * MiB);
    else return IS_GSS ? (8u * MiB) : (10u * MiB);
}

// Compile-time Zero-OOB proofs for Search (TF=64, TB=28) and GSS (TF=36, TB=36)
static_assert((size_t)v15_tf<5>() * v16_b5_tail_step_stride<24u>() <= v16_b5_tail_bwd_off<24u, false>(), "B5 72t Fwd OOB");
static_assert(v16_b5_tail_bwd_off<24u, false>() + (size_t)v15_tb<5>() * v16_b5_tail_step_stride<24u>() <= (size_t)24u * 64u * 32768u, "B5 72t Bwd OOB");
static_assert((size_t)v15_tf<5>() * v16_b5_tail_step_stride<12u>() <= v16_b5_tail_bwd_off<12u, false>(), "B5 36t/12t Fwd OOB");
static_assert(v16_b5_tail_bwd_off<12u, false>() + (size_t)v15_tb<5>() * v16_b5_tail_step_stride<12u>() <= (size_t)12u * 64u * 32768u, "B5 36t/12t Bwd OOB");
static_assert((size_t)v15_tf<5>() * v16_b5_tail_step_stride<8u>() <= v16_b5_tail_bwd_off<8u, false>(), "B5 8t Fwd OOB");
static_assert(v16_b5_tail_bwd_off<8u, false>() + (size_t)v15_tb<5>() * v16_b5_tail_step_stride<8u>() <= (size_t)8u * 64u * 32768u, "B5 8t Bwd OOB");

// PACK15_U16: 12 tiles x 8 states -> 32 lanes x 16b = 64B coalesced STG.U16, 0 BRA.DIV!
__device__ __forceinline__ void flush_bp_v16_pack15_b5(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t k01,
    uint32_t k23,
    uint32_t g,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    const uint32_t k_hi_partner = __shfl_xor_sync(0xFFFFFFFFu, (k23 >> 16) & 31u, 16);
    const uint32_t k_ex         = (g < 4u) ? (k23 & 31u) : k_hi_partner;
    const uint16_t w16          = (uint16_t)((k01 & 31u) | (((k01 >> 16) & 31u) << 5) | (k_ex << 10));
    st_bp_na_ef_u16(&reinterpret_cast<uint16_t*>(step_ptr)[((size_t)g8 << 5) | (size_t)lane_id], w16, pol_ef);
}

template <bool USE_CG = false>
__device__ __forceinline__ uint32_t read_bp_v16_pack15_b5(
    const uint8_t* __restrict__ sp, uint32_t ml, uint32_t st)
{
    const uint32_t g8   = st >> 3;
    const uint32_t t_in = (st >> 1) & 3u;
    const uint32_t odd  = st & 1u;
    const uint32_t g_rd = (ml < 8u) ? ml : (ml - 8u + (odd << 2));
    const uint16_t* p   = &reinterpret_cast<const uint16_t*>(sp)[((size_t)g8 << 5) | ((size_t)g_rd << 2) | (size_t)t_in];
    const uint32_t w16  = USE_CG ? (uint32_t)ld_cg_u16(p) : (uint32_t)(*p);
    return (ml < 8u) ? ((w16 >> (odd ? 5u : 0u)) & 31u) : ((w16 >> 10) & 31u);
}

// PACK10: 8 tiles x 8 states -> 32B-aligned lo32[g8*8+g] + 8B-aligned hi8[g8*8+g] (5*N5 = 163,840 B/step)
//   Only 2 SHFL.BFLY (xor 1, xor 2), 0 BRA.DIV (predicated STG), 1.125 avg loads/step in eval!
__device__ __forceinline__ void flush_bp_v16_pack10_b5(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t k01,
    uint32_t g,
    uint32_t t_in,
    uint64_t pol_ef)
{
    const uint32_t w0   = (k01 & 31u) | (((k01 >> 16) & 31u) << 5);
    const uint32_t w1   = __shfl_xor_sync(0xFFFFFFFFu, w0, 1);
    const uint32_t p20  = w0 | (w1 << 10);
    const uint32_t p23  = __shfl_xor_sync(0xFFFFFFFFu, p20, 2);
    const uint32_t lo32 = p20 | (p23 << 20);
    const uint8_t  hi8  = (uint8_t)(p23 >> 12);
    const size_t   idx  = ((size_t)g8 << 3) | (size_t)g;
    const uint32_t is0  = (uint32_t)(t_in == 0u);
    st_bp_na_ef_u32_pred(&reinterpret_cast<uint32_t*>(step_ptr)[idx], lo32, pol_ef, is0);
    st_bp_na_ef_u8_pred(&step_ptr[131072u + idx], hi8, pol_ef, is0);
}

template <bool USE_CG = false>
__device__ __forceinline__ uint32_t read_bp_v16_pack10_b5(
    const uint8_t* __restrict__ sp, uint32_t ml, uint32_t st)
{
    const uint32_t g8  = st >> 3;
    const uint32_t r   = st & 7u;
    const size_t   idx = ((size_t)g8 << 3) | (size_t)ml;
    const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(sp);
    if (r < 6u) {
        const uint32_t lo = USE_CG ? ld_cg_u32(&p_lo[idx]) : p_lo[idx];
        return (lo >> (r * 5u)) & 31u;
    } else if (r == 7u) {
        const uint32_t hi = USE_CG ? (uint32_t)ld_cg_u8(&sp[131072u + idx]) : (uint32_t)sp[131072u + idx];
        return (hi >> 3) & 31u;
    } else {
        const uint32_t lo = USE_CG ? ld_cg_u32(&p_lo[idx]) : p_lo[idx];
        const uint32_t hi = USE_CG ? (uint32_t)ld_cg_u8(&sp[131072u + idx]) : (uint32_t)sp[131072u + idx];
        return ((lo >> 30) & 3u) | ((hi & 7u) << 2);
    }
}

// PACK20 + PACK10: 24 tiles x 8 states -> 10*N5 + 5*N5 = 15*N5 = 491,520 B/step, 0 BRA.DIV!
__device__ __forceinline__ void flush_bp_v16_pack20_10_b5(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t k01_0,
    uint32_t k23_0,
    uint32_t k01_1,
    uint32_t g,
    uint32_t t_in,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    flush_bp_v13_pack20_n8_b5_ef(step_ptr, g8, k01_0, k23_0, g, t_in, lane_id, pol_ef);
    flush_bp_v16_pack10_b5(step_ptr + 327680u, g8, k01_1, g, t_in, pol_ef);
}

template <bool USE_CG = false>
__device__ __forceinline__ uint32_t read_bp_v16_pack20_10_b5(
    const uint8_t* __restrict__ sp, uint32_t ml, uint32_t st)
{
    if (ml < 16u) {
        const uint32_t  g8   = st >> 3, r = st & 7u, t_in = r >> 1, is_n1 = r & 1u;
        const uint32_t  g16  = ml & 7u, qm16 = ml >> 3;
        const uint16_t* p_lo = reinterpret_cast<const uint16_t*>(sp);
        const uint16_t* p_hi = reinterpret_cast<const uint16_t*>(sp + 262144u);
        const uint32_t  lo16 = USE_CG ? (uint32_t)ld_cg_u16(&p_lo[((size_t)g8 << 5) | ((size_t)g16 << 2) | (size_t)t_in])
                                      : (uint32_t)p_lo[((size_t)g8 << 5) | ((size_t)g16 << 2) | (size_t)t_in];
        const uint32_t  hi16 = USE_CG ? (uint32_t)ld_cg_u16(&p_hi[((size_t)g8 << 3) | (size_t)g16])
                                      : (uint32_t)p_hi[((size_t)g8 << 3) | (size_t)g16];
        const uint32_t  w20  = lo16 | (((hi16 >> (t_in << 2)) & 0xFu) << 16);
        return (w20 >> ((qm16 * 2u + is_n1) * 5u)) & 31u;
    }
    return read_bp_v16_pack10_b5<USE_CG>(sp + 327680u, ml - 16u, st);
}

// ============================================================================
// TARGET 1B: B=5 72t (W=3 x M=24) Zero-LUT 1-POPC OTF HMMA.1688 2-Step Fwd & Bwd
//   - 96 items -> 100% SM bal (2 items/SM), uint32_t DP (3.0 MiB/bank)
//   - uint2 s_mid[8192] (64 KiB <= 96 KiB, 1-way bank-free, single LDS.64 +2048 B)
//   - 2 HMMAs/iter (af0 tiles 0..15, af1 tiles 16..23), PACK20+PACK10 BP, 0 spills!
//   - g_a_cta layout: g_a_cta[w_l * 128 + st * 64 + sub_m * 32 + lane_id] (384 u2 <= 576)
// ============================================================================

__device__ __noinline__ void v16_b5_72t_fwd_2s(
    const uint32_t* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x08000000u : 0xC8000000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x009BAAF6u : 0x07C6CDAAu;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    uint2* const   s_mid          = s_dyn_smem; // 8192 uint2 = 64 KiB
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(warp_id, g)]);
    const uint32_t total_items    = W_loc << 5;
    constexpr uint32_t BH2_5      = v13_e2m6_bias_h2<5>();

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t  w_l    = item >> 5;
        const uint32_t  x_lo   = item & 31u;
        const uint32_t* din_w  = dp_in  + (size_t)w_l * 32768u * 8u;
        uint32_t*       dout_w = dp_out + (size_t)w_l * 32768u * 8u;
        uint8_t* const  bp0_w  = s_bp_sp[0][w_l];
        uint8_t* const  bp1_w  = s_bp_sp[1][w_l];

        // st == 0 (peeled p=0 & p=31)
        {
            const uint2 af0 = g_a_cta[(w_l << 7) | lane_id];
            const uint2 af1 = g_a_cta[(w_l << 7) | 32u | lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t  db0   = (warp_id << 10) | (x_lo << 5) | (sub << 3);
                const uint64_t  p0_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint32_t* dp_p  = din_w + (size_t)((warp_id << 5) | x_lo) * 8u + g;
                uint32_t dpv = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 1024u * 8u;
                uint32_t b01_0, b23_0, b01_1, unused_d1;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dv = dpv;
                    dpv = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 1024u * 8u;
                    uint32_t c0, c1;
                    c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                    c1 = __byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(dv, 0u, 0x4242u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(b01_1, unused_d1, af1.x, af1.y, b0, c0, BH2_5);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dv = dpv;
                    dpv = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 1024u * 8u;
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                    c1 = __byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01_0, k01_0, ks);
                    h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(dv, 0u, 0x4242u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, BH2_5);
                    h2_argmin_update(d0, b01_1, k01_1, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
                    c1 = __byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01_0, k01_0, 0x001F001Fu);
                    h2_argmin_update(d1, b23_0, k23_0, 0x001F001Fu);
                    c0 = __byte_perm(dpv, 0u, 0x4242u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, BH2_5);
                    h2_argmin_update(d0, b01_1, k01_1, 0x001F001Fu);
                }
                (void)unused_d1;
                const uint32_t mb = (warp_id << 5) | (sub << 3);
                s_mid[swiz_col(mb + n0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, 0u, 0x4410u));
                s_mid[swiz_col(mb + n1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, 0u, 0x4432u));
                if (bp0_w != nullptr) {
                    flush_bp_v16_pack20_10_b5(bp0_w, db0 >> 3, k01_0, k23_0, k01_1, g, t_in, lane_id, pol_ef);
                }
            }
        }
        if (tid < 24u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        // st == 1 (constant +2048 B single LDS.64, peeled)
        {
            const uint2 af0 = g_a_cta[(w_l << 7) | 64u | lane_id];
            const uint2 af1 = g_a_cta[(w_l << 7) | 96u | lane_id];
            uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t db0   = (x_lo << 10) | (warp_id << 5) | (sub << 3);
                const uint64_t p0_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t sdp_off = s_mid_st1_base;
                uint2 dcur;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dcur.x), "=r"(dcur.y) : "r"(sdp_off));
                sdp_off += 2048u;
                uint32_t b01_0, b23_0, b01_1, unused_d1;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dx = dcur.x, dy = dcur.y;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dcur.x), "=r"(dcur.y) : "r"(sdp_off));
                    sdp_off += 2048u;
                    uint32_t c0, c1;
                    c0 = __byte_perm(dx, dx, 0x1010u); c1 = __byte_perm(dx, dx, 0x3232u);
                    mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(dy, dy, 0x1010u);
                    mma_m16n8k8_f16_f16(b01_1, unused_d1, af1.x, af1.y, b0, c0, 0u);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dx = dcur.x, dy = dcur.y;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dcur.x), "=r"(dcur.y) : "r"(sdp_off));
                    sdp_off += 2048u;
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dx, dx, 0x1010u); c1 = __byte_perm(dx, dx, 0x3232u);
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01_0, k01_0, ks);
                    h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(dy, dy, 0x1010u);
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, 0u);
                    h2_argmin_update(d0, b01_1, k01_1, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dcur.x, dcur.x, 0x1010u); c1 = __byte_perm(dcur.x, dcur.x, 0x3232u);
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01_0, k01_0, 0x001F001Fu);
                    h2_argmin_update(d1, b23_0, k23_0, 0x001F001Fu);
                    c0 = __byte_perm(dcur.y, dcur.y, 0x1010u);
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, 0u);
                    h2_argmin_update(d0, b01_1, k01_1, 0x001F001Fu);
                }
                (void)unused_d1;
                const uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410u), h0z = __byte_perm(b01_1, 0u, 0x4410u);
                const uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632u), h1z = __byte_perm(b01_1, 0u, 0x4432u);
                st_dp_na_el_u32(&dout_w[(size_t)(db0 + n0) * 8u + g], h2pair_to_e2m6<5>(r0x, h0z), pol_el);
                st_dp_na_el_u32(&dout_w[(size_t)(db0 + n1) * 8u + g], h2pair_to_e2m6<5>(r1x, h1z), pol_el);
                mh0 = h2_min(mh0, h2_min(r0x, r1x));
                mh1 = h2_min(mh1, h2_min(h0z, h1z));
                if (bp1_w != nullptr) {
                    flush_bp_v16_pack20_10_b5(bp1_w, db0 >> 3, k01_0, k23_0, k01_1, g, t_in, lane_id, pol_ef);
                }
            }
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1));
            mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
            if (t_in == 0u) {
                const uint32_t e0 = h2pair_to_e2m6<5>(mh0, mh1);
                atomicMin(&s_mq_tmp[g      ],  e0        & 0xFFu);
                atomicMin(&s_mq_tmp[g +  8u], (e0 >>  8) & 0xFFu);
                atomicMin(&s_mq_tmp[g + 16u], (e0 >> 16) & 0xFFu);
            }
        }
        __syncthreads();
        if (tid < 24u) atomicMin(&g_mq_out[w_l * 24u + tid], s_mq_tmp[tid]);
        __syncthreads();
    }
}

__device__ __noinline__ void v16_b5_72t_bwd_2s(
    const uint32_t* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x55EC1000u : 0x9B559000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x00000137u : 0x00000F8Du;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    uint2* const   s_mid          = s_dyn_smem; // 8192 uint2 = 64 KiB
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(warp_id, g)]);
    const uint32_t total_items    = W_loc << 5;
    constexpr uint32_t BH2_5      = v13_e2m6_bias_h2<5>();

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t  w_l    = item >> 5;
        const uint32_t  x_mid  = item & 31u;
        const uint32_t* din_w  = dp_in  + (size_t)w_l * 32768u * 8u;
        uint32_t*       dout_w = dp_out + (size_t)w_l * 32768u * 8u;
        uint8_t* const  bp0_w  = s_bp_sp[0][w_l];
        uint8_t* const  bp1_w  = s_bp_sp[1][w_l];

        // st == 0 (peeled y1=0 & y1=31)
        {
            const uint2 af0 = g_a_cta[(w_l << 7) | lane_id];
            const uint2 af1 = g_a_cta[(w_l << 7) | 32u | lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t  s_base = (x_mid << 10) | (warp_id << 5);
                const uint32_t  e_init = (((sub << 3) | g) << 15) | s_base;
                const uint64_t  p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint32_t* dp_p   = din_w + (size_t)s_base * 8u + g;
                uint32_t dpv = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
                uint32_t b01_0, b23_0, b01_1, unused_d1;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dv = dpv;
                    dpv = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
                    uint32_t c0, c1;
                    c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                    c1 = __byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(dv, 0u, 0x4242u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(b01_1, unused_d1, af1.x, af1.y, b0, c0, BH2_5);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dv = dpv;
                    dpv = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                    c1 = __byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01_0, k01_0, ks);
                    h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(dv, 0u, 0x4242u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, BH2_5);
                    h2_argmin_update(d0, b01_1, k01_1, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
                    c1 = __byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01_0, k01_0, 0x001F001Fu);
                    h2_argmin_update(d1, b23_0, k23_0, 0x001F001Fu);
                    c0 = __byte_perm(dpv, 0u, 0x4242u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, BH2_5);
                    h2_argmin_update(d0, b01_1, k01_1, 0x001F001Fu);
                }
                (void)unused_d1;
                // Swapped row order: row = (warp_id << 5) | v -> st1 stride is constant +2048 B!
                const uint32_t v0 = (sub << 3) | n0, v1 = (sub << 3) | n1;
                const uint32_t r0 = (warp_id << 5) | v0, r1 = (warp_id << 5) | v1;
                s_mid[swiz_col(r0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, 0u, 0x4410u));
                s_mid[swiz_col(r1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, 0u, 0x4432u));
                const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
                flush_bp_v16_pack20_10_b5(bp0_w, g8, k01_0, k23_0, k01_1, g, t_in, lane_id, pol_ef);
            }
        }
        if (tid < 24u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        // st == 1 (constant +2048 B single LDS.64, peeled)
        {
            const uint2 af0 = g_a_cta[(w_l << 7) | 64u | lane_id];
            const uint2 af1 = g_a_cta[(w_l << 7) | 96u | lane_id];
            uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t sdp_off = s_mid_st1_base;
                uint2 dcur;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dcur.x), "=r"(dcur.y) : "r"(sdp_off));
                sdp_off += 2048u;
                uint32_t b01_0, b23_0, b01_1, unused_d1;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dx = dcur.x, dy = dcur.y;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dcur.x), "=r"(dcur.y) : "r"(sdp_off));
                    sdp_off += 2048u;
                    uint32_t c0, c1;
                    c0 = __byte_perm(dx, dx, 0x1010u); c1 = __byte_perm(dx, dx, 0x3232u);
                    mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(dy, dy, 0x1010u);
                    mma_m16n8k8_f16_f16(b01_1, unused_d1, af1.x, af1.y, b0, c0, 0u);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dx = dcur.x, dy = dcur.y;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dcur.x), "=r"(dcur.y) : "r"(sdp_off));
                    sdp_off += 2048u;
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dx, dx, 0x1010u); c1 = __byte_perm(dx, dx, 0x3232u);
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01_0, k01_0, ks);
                    h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(dy, dy, 0x1010u);
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, 0u);
                    h2_argmin_update(d0, b01_1, k01_1, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dcur.x, dcur.x, 0x1010u); c1 = __byte_perm(dcur.x, dcur.x, 0x3232u);
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01_0, k01_0, 0x001F001Fu);
                    h2_argmin_update(d1, b23_0, k23_0, 0x001F001Fu);
                    c0 = __byte_perm(dcur.y, dcur.y, 0x1010u);
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, 0u);
                    h2_argmin_update(d0, b01_1, k01_1, 0x001F001Fu);
                }
                (void)unused_d1;
                const uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410u), h0z = __byte_perm(b01_1, 0u, 0x4410u);
                const uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632u), h1z = __byte_perm(b01_1, 0u, 0x4432u);
                const uint32_t st0 = (((sub << 3) | n0) << 10) | (warp_id << 5) | x_mid;
                const uint32_t st1 = (((sub << 3) | n1) << 10) | (warp_id << 5) | x_mid;
                st_dp_na_el_u32(&dout_w[(size_t)st0 * 8u + g], h2pair_to_e2m6<5>(r0x, h0z), pol_el);
                st_dp_na_el_u32(&dout_w[(size_t)st1 * 8u + g], h2pair_to_e2m6<5>(r1x, h1z), pol_el);
                mh0 = h2_min(mh0, h2_min(r0x, r1x));
                mh1 = h2_min(mh1, h2_min(h0z, h1z));
                const uint32_t g8 = (((warp_id << 5) | x_mid) << 2) | sub;
                flush_bp_v16_pack20_10_b5(bp1_w, g8, k01_0, k23_0, k01_1, g, t_in, lane_id, pol_ef);
            }
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1));
            mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
            if (t_in == 0u) {
                const uint32_t e0 = h2pair_to_e2m6<5>(mh0, mh1);
                atomicMin(&s_mq_tmp[g      ],  e0        & 0xFFu);
                atomicMin(&s_mq_tmp[g +  8u], (e0 >>  8) & 0xFFu);
                atomicMin(&s_mq_tmp[g + 16u], (e0 >> 16) & 0xFFu);
            }
        }
        __syncthreads();
        if (tid < 24u) atomicMin(&g_mq_out[w_l * 24u + tid], s_mq_tmp[tid]);
        __syncthreads();
    }
}

// ============================================================================
// TARGET 1C: B=5 36t (W=3 x M=12) Zero-LUT 1-POPC OTF HMMA.1688 2-Step Fwd & Bwd
//   - 96 items -> 100% SM bal, uint16_t DP (1.5 MiB/bank), 32 KiB uint32_t s_mid
//   - 1 HMMA/iter (af0 tiles 0..11), zero-branch PACK15_U16 BP, 0 spills!
//   - g_a_cta layout: g_a_cta[w_l * 64 + st * 32 + lane_id] (192 u2 <= 576)
// ============================================================================

__device__ __noinline__ void v16_b5_36t_fwd_2s(
    const uint16_t* __restrict__ dp_in,
    uint16_t* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x08000000u : 0xC8000000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x009BAAF6u : 0x07C6CDAAu;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    uint32_t* const s_mid          = reinterpret_cast<uint32_t*>(s_dyn_smem); // 8192 u32 = 32 KiB
    const uint32_t  s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(warp_id, g)]);
    const uint32_t  total_items    = W_loc << 5;
    constexpr uint32_t BH2_5       = v13_e2m6_bias_h2<5>();

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t  w_l    = item >> 5;
        const uint32_t  x_lo   = item & 31u;
        const uint16_t* din_w  = dp_in  + (size_t)w_l * 32768u * 8u;
        uint16_t*       dout_w = dp_out + (size_t)w_l * 32768u * 8u;
        uint8_t* const  bp0_w  = s_bp_sp[0][w_l];
        uint8_t* const  bp1_w  = s_bp_sp[1][w_l];

        // st == 0
        {
            const uint2 af0 = g_a_cta[(w_l << 6) | lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t  db0   = (warp_id << 10) | (x_lo << 5) | (sub << 3);
                const uint64_t  p0_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint16_t* dp_p  = din_w + (size_t)((warp_id << 5) | x_lo) * 8u + g;
                uint32_t dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 1024u * 8u;
                uint32_t b01, b23;
                uint32_t k01 = 0u, k23 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dv = dpv;
                    dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 1024u * 8u;
                    uint32_t c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                    uint32_t c1 = __byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dv = dpv;
                    dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 1024u * 8u;
                    uint32_t d0, d1;
                    uint32_t c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                    uint32_t c1 = __byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01, k01, ks);
                    h2_argmin_update(d1, b23, k23, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1;
                    uint32_t c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
                    uint32_t c1 = __byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01, k01, 0x001F001Fu);
                    h2_argmin_update(d1, b23, k23, 0x001F001Fu);
                }
                const uint32_t mb = (warp_id << 5) | (sub << 3);
                s_mid[swiz_col(mb + n0, g)] = __byte_perm(b01, b23, 0x5410u);
                s_mid[swiz_col(mb + n1, g)] = __byte_perm(b01, b23, 0x7632u);
                if (bp0_w != nullptr) {
                    flush_bp_v16_pack15_b5(bp0_w, db0 >> 3, k01, k23, g, lane_id, pol_ef);
                }
            }
        }
        if (tid < 12u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        // st == 1 (constant +1024 B LDS.32, peeled)
        {
            const uint2 af0 = g_a_cta[(w_l << 6) | 32u | lane_id];
            uint32_t mh0 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t db0   = (x_lo << 10) | (warp_id << 5) | (sub << 3);
                const uint64_t p0_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t sdp_off = s_mid_st1_base;
                uint32_t dcur;
                asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01, b23;
                uint32_t k01 = 0u, k23 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dx = dcur;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t c0 = __byte_perm(dx, dx, 0x1010u);
                    uint32_t c1 = __byte_perm(dx, dx, 0x3232u);
                    mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dx = dcur;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t d0, d1;
                    uint32_t c0 = __byte_perm(dx, dx, 0x1010u);
                    uint32_t c1 = __byte_perm(dx, dx, 0x3232u);
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01, k01, ks);
                    h2_argmin_update(d1, b23, k23, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1;
                    uint32_t c0 = __byte_perm(dcur, dcur, 0x1010u);
                    uint32_t c1 = __byte_perm(dcur, dcur, 0x3232u);
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01, k01, 0x001F001Fu);
                    h2_argmin_update(d1, b23, k23, 0x001F001Fu);
                }
                const uint32_t r0 = __byte_perm(b01, b23, 0x5410u);
                const uint32_t r1 = __byte_perm(b01, b23, 0x7632u);
                st_dp_na_el_u16(&dout_w[(size_t)(db0 + n0) * 8u + g], h2_to_e2m6_u16<5>(r0), pol_el);
                st_dp_na_el_u16(&dout_w[(size_t)(db0 + n1) * 8u + g], h2_to_e2m6_u16<5>(r1), pol_el);
                mh0 = h2_min(mh0, h2_min(r0, r1));
                if (bp1_w != nullptr) {
                    flush_bp_v16_pack15_b5(bp1_w, db0 >> 3, k01, k23, g, lane_id, pol_ef);
                }
            }
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            if (t_in == 0u) {
                const uint32_t e0 = (uint32_t)h2_to_e2m6_u16<5>(mh0);
                atomicMin(&s_mq_tmp[g], e0 & 0xFFu);
                if (g < 4u) atomicMin(&s_mq_tmp[g + 8u], (e0 >> 8) & 0xFFu);
            }
        }
        __syncthreads();
        if (tid < 12u) atomicMin(&g_mq_out[w_l * 12u + tid], s_mq_tmp[tid]);
        __syncthreads();
    }
}

__device__ __noinline__ void v16_b5_36t_bwd_2s(
    const uint16_t* __restrict__ dp_in,
    uint16_t* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x55EC1000u : 0x9B559000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x00000137u : 0x00000F8Du;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    uint32_t* const s_mid          = reinterpret_cast<uint32_t*>(s_dyn_smem); // 8192 u32 = 32 KiB
    const uint32_t  s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(warp_id, g)]);
    const uint32_t  total_items    = W_loc << 5;
    constexpr uint32_t BH2_5       = v13_e2m6_bias_h2<5>();

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t  w_l    = item >> 5;
        const uint32_t  x_mid  = item & 31u;
        const uint16_t* din_w  = dp_in  + (size_t)w_l * 32768u * 8u;
        uint16_t*       dout_w = dp_out + (size_t)w_l * 32768u * 8u;
        uint8_t* const  bp0_w  = s_bp_sp[0][w_l];
        uint8_t* const  bp1_w  = s_bp_sp[1][w_l];

        // st == 0
        {
            const uint2 af0 = g_a_cta[(w_l << 6) | lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t  s_base = (x_mid << 10) | (warp_id << 5);
                const uint32_t  e_init = (((sub << 3) | g) << 15) | s_base;
                const uint64_t  p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint16_t* dp_p   = din_w + (size_t)s_base * 8u + g;
                uint32_t dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 8u;
                uint32_t b01, b23;
                uint32_t k01 = 0u, k23 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dv = dpv;
                    dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 8u;
                    uint32_t c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                    uint32_t c1 = __byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dv = dpv;
                    dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 8u;
                    uint32_t d0, d1;
                    uint32_t c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                    uint32_t c1 = __byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01, k01, ks);
                    h2_argmin_update(d1, b23, k23, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1;
                    uint32_t c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
                    uint32_t c1 = __byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01, k01, 0x001F001Fu);
                    h2_argmin_update(d1, b23, k23, 0x001F001Fu);
                }
                const uint32_t v0 = (sub << 3) | n0, v1 = (sub << 3) | n1;
                const uint32_t r0 = (warp_id << 5) | v0, r1 = (warp_id << 5) | v1;
                s_mid[swiz_col(r0, g)] = __byte_perm(b01, b23, 0x5410u);
                s_mid[swiz_col(r1, g)] = __byte_perm(b01, b23, 0x7632u);
                const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
                flush_bp_v16_pack15_b5(bp0_w, g8, k01, k23, g, lane_id, pol_ef);
            }
        }
        if (tid < 12u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        // st == 1 (constant +1024 B LDS.32, peeled)
        {
            const uint2 af0 = g_a_cta[(w_l << 6) | 32u | lane_id];
            uint32_t mh0 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t sdp_off = s_mid_st1_base;
                uint32_t dcur;
                asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01, b23;
                uint32_t k01 = 0u, k23 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dx = dcur;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t c0 = __byte_perm(dx, dx, 0x1010u);
                    uint32_t c1 = __byte_perm(dx, dx, 0x3232u);
                    mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t dx = dcur;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t d0, d1;
                    uint32_t c0 = __byte_perm(dx, dx, 0x1010u);
                    uint32_t c1 = __byte_perm(dx, dx, 0x3232u);
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01, k01, ks);
                    h2_argmin_update(d1, b23, k23, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1;
                    uint32_t c0 = __byte_perm(dcur, dcur, 0x1010u);
                    uint32_t c1 = __byte_perm(dcur, dcur, 0x3232u);
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                    h2_argmin_update(d0, b01, k01, 0x001F001Fu);
                    h2_argmin_update(d1, b23, k23, 0x001F001Fu);
                }
                const uint32_t r0  = __byte_perm(b01, b23, 0x5410u);
                const uint32_t r1  = __byte_perm(b01, b23, 0x7632u);
                const uint32_t st0 = (((sub << 3) | n0) << 10) | (warp_id << 5) | x_mid;
                const uint32_t st1 = (((sub << 3) | n1) << 10) | (warp_id << 5) | x_mid;
                st_dp_na_el_u16(&dout_w[(size_t)st0 * 8u + g], h2_to_e2m6_u16<5>(r0), pol_el);
                st_dp_na_el_u16(&dout_w[(size_t)st1 * 8u + g], h2_to_e2m6_u16<5>(r1), pol_el);
                mh0 = h2_min(mh0, h2_min(r0, r1));
                const uint32_t g8 = (((warp_id << 5) | x_mid) << 2) | sub;
                flush_bp_v16_pack15_b5(bp1_w, g8, k01, k23, g, lane_id, pol_ef);
            }
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            if (t_in == 0u) {
                const uint32_t e0 = (uint32_t)h2_to_e2m6_u16<5>(mh0);
                atomicMin(&s_mq_tmp[g], e0 & 0xFFu);
                if (g < 4u) atomicMin(&s_mq_tmp[g + 8u], (e0 >> 8) & 0xFFu);
            }
        }
        __syncthreads();
        if (tid < 12u) atomicMin(&g_mq_out[w_l * 12u + tid], s_mq_tmp[tid]);
        __syncthreads();
    }
}

// ============================================================================
// TARGET 1D: Concurrent 32+16 CTA Fwd+Bwd for B=5 12t (PACK15_U16) & 8t (PACK10)
//   - CTAs [0..31]  -> 32 Fwd 2-step sweeps on g_sub_bar[0], DP banks {0, 1}, mq [0..15]
//   - CTAs [32..47] -> 14 Bwd 2-step sweeps on g_sub_bar[1], DP banks {2, 3}, mq [64..79]
//   - Total DP footprint = 4 x 0.5 MiB = 2.0 MiB inside g_dp_buf (27 MiB)!
//   - Self-contained: resets g_sub_bar & zeros DP bank 0 + bank 2 before entry barrier,
//     rendezvous at exit barrier; outputs final bank pointers via out_dp_f / out_dp_b!
// ============================================================================

template <bool IS_8T, bool IS_GSS>
__device__ __noinline__ void v16_b5_conc_fwd_worker(
    uint16_t* __restrict__ dp_bank0,
    uint2* __restrict__ s_dyn_smem,
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ tile_cuts,
    const uint32_t* __restrict__ s_c7,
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
    constexpr uint32_t BH2_5    = v13_e2m6_bias_h2<5>();

    const uint64_t pol_el   = v13_l2_policy_evict_last();
    const uint64_t pol_ef   = v13_l2_policy_evict_first();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x08000000u : 0xC8000000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x009BAAF6u : 0x07C6CDAAu;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    uint16_t* const dp_bank1       = dp_bank0 + BANK_U16;
    uint32_t* const s_mid          = reinterpret_cast<uint32_t*>(s_dyn_smem); // 32 KiB
    uint2* const    s_a_loc        = s_dyn_smem + 4096u;                      // 512 B at +32 KiB
    const uint32_t  s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(warp_id, g)]);

    uint32_t sub_exp = 0u;
    uint32_t dp_bk   = 0u;
    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

    #pragma unroll 1
    for (int t = 0; t + 1 < TF_N; t += 2) {
        if (tid < 64u) {
            const uint32_t st_o  = tid >> 5;
            const uint32_t l_id  = tid & 31u;
            const uint32_t q_idx = (uint32_t)(t + (int)st_o + F_OFFSET) & 63u;
            s_a_loc[tid] = make_v13_a_e2m6<5>(
                X_quads, g_e2m6_mq[mq_in], tile_base, 0u,
                cur_n_tiles, q_idx, t, l_id, (st_o == 0u), false, tile_cuts);
        }
        if (my_id == 0u && tid < 16u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
        if (tid < 16u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        const uint16_t* din  = (dp_bk == 0u) ? dp_bank0 : dp_bank1;
        uint16_t*       dout = (dp_bk == 0u) ? dp_bank1 : dp_bank0;
        uint8_t* const  bp0  = bp_slice_base + (size_t)t * STRIDE;
        uint8_t* const  bp1  = bp0 + STRIDE;

        uint32_t mh0 = 0x7BFF7BFFu;
        #pragma unroll 1
        for (uint32_t x_lo = my_id; x_lo < 32u; x_lo += my_grid) {
            // st == 0
            {
                const uint2 af0 = s_a_loc[lane_id];
                #pragma unroll 1
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t  db0   = (warp_id << 10) | (x_lo << 5) | (sub << 3);
                    const uint64_t  p0_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
                    uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                    const uint16_t* dp_p  = din + (size_t)((warp_id << 5) | x_lo) * 8u + g;
                    uint32_t dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 1024u * 8u;
                    uint32_t b01, b23;
                    uint32_t k01 = 0u, k23 = 0u;
                    {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t dv = dpv;
                        dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 1024u * 8u;
                        uint32_t c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                        uint32_t c1 = IS_8T ? BH2_5 : (__byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5);
                        mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c0, c1);
                    }
                    #pragma unroll 1
                    for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t dv = dpv;
                        dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 1024u * 8u;
                        uint32_t d0, d1;
                        uint32_t c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                        uint32_t c1 = IS_8T ? BH2_5 : (__byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5);
                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                        h2_argmin_update(d0, b01, k01, ks);
                        if constexpr (!IS_8T) h2_argmin_update(d1, b23, k23, ks);
                    }
                    {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t d0, d1;
                        uint32_t c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
                        uint32_t c1 = IS_8T ? BH2_5 : (__byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5);
                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                        h2_argmin_update(d0, b01, k01, 0x001F001Fu);
                        if constexpr (!IS_8T) h2_argmin_update(d1, b23, k23, 0x001F001Fu);
                    }
                    const uint32_t mb = (warp_id << 5) | (sub << 3);
                    if constexpr (IS_8T) {
                        s_mid[swiz_col(mb + n0, g)] = __byte_perm(b01, 0u, 0x4410u);
                        s_mid[swiz_col(mb + n1, g)] = __byte_perm(b01, 0u, 0x4432u);
                        flush_bp_v16_pack10_b5(bp0, db0 >> 3, k01, g, t_in, pol_ef);
                    } else {
                        s_mid[swiz_col(mb + n0, g)] = __byte_perm(b01, b23, 0x5410u);
                        s_mid[swiz_col(mb + n1, g)] = __byte_perm(b01, b23, 0x7632u);
                        flush_bp_v16_pack15_b5(bp0, db0 >> 3, k01, k23, g, lane_id, pol_ef);
                    }
                }
            }
            __syncthreads();

            // st == 1
            {
                const uint2 af0 = s_a_loc[32u | lane_id];
                #pragma unroll 1
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t db0   = (x_lo << 10) | (warp_id << 5) | (sub << 3);
                    const uint64_t p0_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
                    uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                    uint32_t sdp_off = s_mid_st1_base;
                    uint32_t dcur;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t b01, b23;
                    uint32_t k01 = 0u, k23 = 0u;
                    {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t dx = dcur;
                        asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                        sdp_off += 1024u;
                        uint32_t c0 = __byte_perm(dx, dx, 0x1010u);
                        uint32_t c1 = IS_8T ? 0u : __byte_perm(dx, dx, 0x3232u);
                        mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c0, c1);
                    }
                    #pragma unroll 1
                    for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t dx = dcur;
                        asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                        sdp_off += 1024u;
                        uint32_t d0, d1;
                        uint32_t c0 = __byte_perm(dx, dx, 0x1010u);
                        uint32_t c1 = IS_8T ? 0u : __byte_perm(dx, dx, 0x3232u);
                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                        h2_argmin_update(d0, b01, k01, ks);
                        if constexpr (!IS_8T) h2_argmin_update(d1, b23, k23, ks);
                    }
                    {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t d0, d1;
                        uint32_t c0 = __byte_perm(dcur, dcur, 0x1010u);
                        uint32_t c1 = IS_8T ? 0u : __byte_perm(dcur, dcur, 0x3232u);
                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                        h2_argmin_update(d0, b01, k01, 0x001F001Fu);
                        if constexpr (!IS_8T) h2_argmin_update(d1, b23, k23, 0x001F001Fu);
                    }
                    const uint32_t r0 = IS_8T ? __byte_perm(b01, 0u, 0x4410u) : __byte_perm(b01, b23, 0x5410u);
                    const uint32_t r1 = IS_8T ? __byte_perm(b01, 0u, 0x4432u) : __byte_perm(b01, b23, 0x7632u);
                    st_dp_na_el_u16(&dout[(size_t)(db0 + n0) * 8u + g], h2_to_e2m6_u16<5>(r0), pol_el);
                    st_dp_na_el_u16(&dout[(size_t)(db0 + n1) * 8u + g], h2_to_e2m6_u16<5>(r1), pol_el);
                    mh0 = h2_min(mh0, h2_min(r0, r1));
                    if constexpr (IS_8T) {
                        flush_bp_v16_pack10_b5(bp1, db0 >> 3, k01, g, t_in, pol_ef);
                    } else {
                        flush_bp_v16_pack15_b5(bp1, db0 >> 3, k01, k23, g, lane_id, pol_ef);
                    }
                }
            }
            if (x_lo + my_grid < 32u) __syncthreads();
        }
        mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
        mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
        if (t_in == 0u) {
            const uint32_t e0 = (uint32_t)h2_to_e2m6_u16<5>(mh0);
            atomicMin(&s_mq_tmp[g], e0 & 0xFFu);
            if constexpr (!IS_8T) {
                if (g < 4u) atomicMin(&s_mq_tmp[g + 8u], (e0 >> 8) & 0xFFu);
            }
        }
        __syncthreads();
        if (tid < M_SLICE) atomicMin(&g_e2m6_mq[mq_out][tid], s_mq_tmp[tid]);

        v16_sub_barrier(&g_sub_bar[0], sub_exp, my_grid);
        dp_bk ^= 1u;
        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
    }
}

template <bool IS_8T, bool IS_GSS>
__device__ __noinline__ void v16_b5_conc_bwd_worker(
    uint16_t* __restrict__ dp_bank2,
    uint2* __restrict__ s_dyn_smem,
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ tile_cuts,
    const uint32_t* __restrict__ s_c7,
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
    constexpr uint32_t BH2_5    = v13_e2m6_bias_h2<5>();

    const uint64_t pol_el   = v13_l2_policy_evict_last();
    const uint64_t pol_ef   = v13_l2_policy_evict_first();
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x55EC1000u : 0x9B559000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x00000137u : 0x00000F8Du;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    uint16_t* const dp_bank3       = dp_bank2 + BANK_U16;
    uint32_t* const s_mid          = reinterpret_cast<uint32_t*>(s_dyn_smem); // 32 KiB
    uint2* const    s_a_loc        = s_dyn_smem + 4096u;                      // 512 B at +32 KiB
    const uint32_t  s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(warp_id, g)]);

    uint32_t sub_exp = 0u;
    uint32_t dp_bk   = 0u;
    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

    #pragma unroll 1
    for (int kb = 0; kb < TB_N; kb += 2) {
        const uint32_t q0_log = (uint32_t)(64 + OV - 1 - kb) & 63u;
        const uint32_t q1_log = (uint32_t)(64 + OV - 2 - kb) & 63u;
        if (tid < 64u) {
            const uint32_t st_o = tid >> 5;
            const uint32_t l_id = tid & 31u;
            // Disjoint g_e2m6_mq[slot][64..79] -> zero false sharing with Fwd [0..15]!
            s_a_loc[tid] = make_v13_a_e2m6<5>(
                X_quads, g_e2m6_mq[mq_in], tile_base, 64u,
                cur_n_tiles, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), false, tile_cuts);
        }
        if (my_id == 0u && tid < 16u) st_cg_u32(&g_e2m6_mq[mq_clr][64u + tid], 255u);
        if (tid < 16u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        const uint16_t* din  = (dp_bk == 0u) ? dp_bank2 : dp_bank3;
        uint16_t*       dout = (dp_bk == 0u) ? dp_bank3 : dp_bank2;
        uint8_t* const  bp0  = bp_bwd_base + (size_t)kb * STRIDE;
        uint8_t* const  bp1  = bp0 + STRIDE;

        uint32_t mh0 = 0x7BFF7BFFu;
        #pragma unroll 1
        for (uint32_t x_mid = my_id; x_mid < 32u; x_mid += my_grid) {
            // st == 0
            {
                const uint2 af0 = s_a_loc[lane_id];
                #pragma unroll 1
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t  s_base = (x_mid << 10) | (warp_id << 5);
                    const uint32_t  e_init = (((sub << 3) | g) << 15) | s_base;
                    const uint64_t  p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                    uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                    const uint16_t* dp_p   = din + (size_t)s_base * 8u + g;
                    uint32_t dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 8u;
                    uint32_t b01, b23;
                    uint32_t k01 = 0u, k23 = 0u;
                    {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t dv = dpv;
                        dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 8u;
                        uint32_t c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                        uint32_t c1 = IS_8T ? BH2_5 : (__byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5);
                        mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c0, c1);
                    }
                    #pragma unroll 1
                    for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t dv = dpv;
                        dpv = (uint32_t)ld_dp_na_el_u16(dp_p, pol_el); dp_p += 8u;
                        uint32_t d0, d1;
                        uint32_t c0 = __byte_perm(dv, 0u, 0x4040u) * 16u + BH2_5;
                        uint32_t c1 = IS_8T ? BH2_5 : (__byte_perm(dv, 0u, 0x4141u) * 16u + BH2_5);
                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                        h2_argmin_update(d0, b01, k01, ks);
                        if constexpr (!IS_8T) h2_argmin_update(d1, b23, k23, ks);
                    }
                    {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t d0, d1;
                        uint32_t c0 = __byte_perm(dpv, 0u, 0x4040u) * 16u + BH2_5;
                        uint32_t c1 = IS_8T ? BH2_5 : (__byte_perm(dpv, 0u, 0x4141u) * 16u + BH2_5);
                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                        h2_argmin_update(d0, b01, k01, 0x001F001Fu);
                        if constexpr (!IS_8T) h2_argmin_update(d1, b23, k23, 0x001F001Fu);
                    }
                    const uint32_t v0 = (sub << 3) | n0, v1 = (sub << 3) | n1;
                    const uint32_t r0 = (warp_id << 5) | v0, r1 = (warp_id << 5) | v1;
                    const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
                    if constexpr (IS_8T) {
                        s_mid[swiz_col(r0, g)] = __byte_perm(b01, 0u, 0x4410u);
                        s_mid[swiz_col(r1, g)] = __byte_perm(b01, 0u, 0x4432u);
                        flush_bp_v16_pack10_b5(bp0, g8, k01, g, t_in, pol_ef);
                    } else {
                        s_mid[swiz_col(r0, g)] = __byte_perm(b01, b23, 0x5410u);
                        s_mid[swiz_col(r1, g)] = __byte_perm(b01, b23, 0x7632u);
                        flush_bp_v16_pack15_b5(bp0, g8, k01, k23, g, lane_id, pol_ef);
                    }
                }
            }
            __syncthreads();

            // st == 1
            {
                const uint2 af0 = s_a_loc[32u | lane_id];
                #pragma unroll 1
                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                    const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
                    const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                    uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                    uint32_t sdp_off = s_mid_st1_base;
                    uint32_t dcur;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t b01, b23;
                    uint32_t k01 = 0u, k23 = 0u;
                    {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t dx = dcur;
                        asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                        sdp_off += 1024u;
                        uint32_t c0 = __byte_perm(dx, dx, 0x1010u);
                        uint32_t c1 = IS_8T ? 0u : __byte_perm(dx, dx, 0x3232u);
                        mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c0, c1);
                    }
                    #pragma unroll 1
                    for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t dx = dcur;
                        asm("ld.shared.u32 %0, [%1];" : "=r"(dcur) : "r"(sdp_off));
                        sdp_off += 1024u;
                        uint32_t d0, d1;
                        uint32_t c0 = __byte_perm(dx, dx, 0x1010u);
                        uint32_t c1 = IS_8T ? 0u : __byte_perm(dx, dx, 0x3232u);
                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                        h2_argmin_update(d0, b01, k01, ks);
                        if constexpr (!IS_8T) h2_argmin_update(d1, b23, k23, ks);
                    }
                    {
                        uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                        uint32_t d0, d1;
                        uint32_t c0 = __byte_perm(dcur, dcur, 0x1010u);
                        uint32_t c1 = IS_8T ? 0u : __byte_perm(dcur, dcur, 0x3232u);
                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                        h2_argmin_update(d0, b01, k01, 0x001F001Fu);
                        if constexpr (!IS_8T) h2_argmin_update(d1, b23, k23, 0x001F001Fu);
                    }
                    const uint32_t r0  = IS_8T ? __byte_perm(b01, 0u, 0x4410u) : __byte_perm(b01, b23, 0x5410u);
                    const uint32_t r1  = IS_8T ? __byte_perm(b01, 0u, 0x4432u) : __byte_perm(b01, b23, 0x7632u);
                    const uint32_t st0 = (((sub << 3) | n0) << 10) | (warp_id << 5) | x_mid;
                    const uint32_t st1 = (((sub << 3) | n1) << 10) | (warp_id << 5) | x_mid;
                    st_dp_na_el_u16(&dout[(size_t)st0 * 8u + g], h2_to_e2m6_u16<5>(r0), pol_el);
                    st_dp_na_el_u16(&dout[(size_t)st1 * 8u + g], h2_to_e2m6_u16<5>(r1), pol_el);
                    mh0 = h2_min(mh0, h2_min(r0, r1));
                    const uint32_t g8 = (((warp_id << 5) | x_mid) << 2) | sub;
                    if constexpr (IS_8T) {
                        flush_bp_v16_pack10_b5(bp1, g8, k01, g, t_in, pol_ef);
                    } else {
                        flush_bp_v16_pack15_b5(bp1, g8, k01, k23, g, lane_id, pol_ef);
                    }
                }
            }
            if (x_mid + my_grid < 32u) __syncthreads();
        }
        mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1));
        mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
        if (t_in == 0u) {
            const uint32_t e0 = (uint32_t)h2_to_e2m6_u16<5>(mh0);
            atomicMin(&s_mq_tmp[g], e0 & 0xFFu);
            if constexpr (!IS_8T) {
                if (g < 4u) atomicMin(&s_mq_tmp[g + 8u], (e0 >> 8) & 0xFFu);
            }
        }
        __syncthreads();
        if (tid < M_SLICE) atomicMin(&g_e2m6_mq[mq_out][64u + tid], s_mq_tmp[tid]);

        v16_sub_barrier(&g_sub_bar[1], sub_exp, my_grid);
        dp_bk ^= 1u;
        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
    }
}

template <bool IS_8T, bool IS_GSS = false>
__device__ __forceinline__ void v16_b5_12t8t_conc_2s(
    uint2* __restrict__ dp_buf_base,
    uint2* __restrict__ s_dyn_smem,
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ tile_cuts,
    const uint32_t* __restrict__ s_c7,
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
    constexpr size_t   BANK_U16 = 32768u * 8u; // 0.5 MiB = 262,144 uint16_t = 65,536 uint2
    constexpr size_t   BANK_U2  = 65536u;

    const uint32_t tid     = threadIdx.x;
    const uint32_t gtid    = blockIdx.x * blockDim.x + tid;
    const uint32_t gstride = gridDim.x * blockDim.x;

    // 1. Parallel zero of Fwd bank 0 & Bwd bank 2 + reset g_sub_bar[0..1] & mq slots [0..15, 64..79]
    #pragma unroll 1
    for (uint32_t idx = gtid; idx < BANK_U2; idx += gstride) {
        st_cg_u64(&dp_buf_base[idx], make_uint2(0u, 0u));
        st_cg_u64(&dp_buf_base[2u * BANK_U2 + idx], make_uint2(0u, 0u));
    }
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
            v16_b5_conc_fwd_worker<IS_8T, IS_GSS>(
                dp_u16 + 0u * BANK_U16, s_dyn_smem, X_quads, tile_cuts, s_c7, s_mq_tmp,
                bp_slice, tile_base, cur_n_tiles, blockIdx.x, n_fwd_ctas);
        } else {
            v16_b5_conc_bwd_worker<IS_8T, IS_GSS>(
                dp_u16 + 2u * BANK_U16, s_dyn_smem, X_quads, tile_cuts, s_c7, s_mq_tmp,
                bp_slice + BWD_OFF, tile_base, cur_n_tiles, blockIdx.x - n_fwd_ctas, n_bwd_ctas);
        }
    } else {
        v16_b5_conc_fwd_worker<IS_8T, IS_GSS>(
            dp_u16 + 0u * BANK_U16, s_dyn_smem, X_quads, tile_cuts, s_c7, s_mq_tmp,
            bp_slice, tile_base, cur_n_tiles, 0u, 1u);
        v16_b5_conc_bwd_worker<IS_8T, IS_GSS>(
            dp_u16 + 2u * BANK_U16, s_dyn_smem, X_quads, tile_cuts, s_c7, s_mq_tmp,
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
// TARGET 1E: B=5 Tail Candidate Collector & Meet-in-the-Middle Evaluator
//   - M_SLICE == 24: uint32_t DP (3B/g), PACK20+PACK10 BP
//   - M_SLICE == 12: uint16_t DP (2B/g, g<4 for bi==1), PACK15_U16 BP
//   - M_SLICE ==  8: uint16_t DP (1B/g), PACK10 BP
//   - 100% deterministic Top-K & closed-cycle selection matching v15_biwava_*!
// ============================================================================

template <uint32_t M_SLICE>
__device__ __noinline__ void v16_b5_tail_collect_cands(
    const void* __restrict__ dp_f_bank,
    const void* __restrict__ dp_b_bank,
    uint2* __restrict__ s_dyn_smem,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t wave_n_tiles,
    uint32_t k_use)
{
    static_assert(M_SLICE == 24u || M_SLICE == 12u || M_SLICE == 8u, "Invalid M_SLICE");
    constexpr uint32_t N_STATES = 32768u;
    constexpr uint32_t T_PER_W  = M_SLICE;
    constexpr uint32_t B_PER_T  = (M_SLICE == 24u) ? 3u : ((M_SLICE == 12u) ? 2u : 1u);

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t g       = lane_id & 7u;
    const uint32_t W_loc   = (wave_n_tiles + T_PER_W - 1u) / T_PER_W;

    const uint32_t q4   = (N_STATES >> 2) / gridDim.x;
    const uint32_t r4   = (N_STATES >> 2) - q4 * gridDim.x;
    const uint32_t s_lo = ((blockIdx.x < r4) ? (blockIdx.x * (q4 + 1u)) : (r4 * (q4 + 1u) + (blockIdx.x - r4) * q4)) << 2;
    const uint32_t s_hi = s_lo + (((blockIdx.x < r4) ? (q4 + 1u) : q4) << 2);

    auto e2m6_to_f = [](uint32_t q) -> float {
        return __half2float(__ushort_as_half((uint16_t)(v13_e2m6_bias_u16<5>() + (q << 4))));
    };
    auto ld_dp_word = [&](const void* bank, uint32_t wf, uint32_t idx) -> uint32_t {
        if constexpr (M_SLICE == 24u) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(bank) + (size_t)wf * N_STATES * 8u;
            return ld_cg_u32(&p[idx]);
        } else {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(bank) + (size_t)wf * N_STATES * 8u;
            return (uint32_t)ld_cg_u16(&p[idx]);
        }
    };

    if (blockIdx.x == 0u && tid < wave_n_tiles) {
        st_cg_u64_s(&g_bi_mn64[tid], 0xFFFFFFFFFFFFFFFFull);
    }
    grid_barrier_v13(barrier, barrier_exp);

    // Pass 1: Exact deterministic 64-bit argmin
    unsigned long long* s_mn64 = reinterpret_cast<unsigned long long*>(s_dyn_smem);
    #pragma unroll 1
    for (uint32_t wf = 0u; wf < W_loc; ++wf) {
        if (tid < 32u) s_mn64[tid] = 0xFFFFFFFFFFFFFFFFull;
        __syncthreads();

        uint64_t lmin[B_PER_T];
        #pragma unroll
        for (uint32_t bi = 0u; bi < B_PER_T; ++bi) lmin[bi] = 0xFFFFFFFFFFFFFFFFull;

        #pragma unroll 1
        for (uint32_t sb = s_lo; sb < s_hi; sb += 128u) {
            const uint32_t s = sb + (tid >> 3);
            if (s < s_hi) {
                const uint32_t idx = (s << 3) | g;
                const uint32_t wf_v = ld_dp_word(dp_f_bank, wf, idx);
                const uint32_t wb_v = ld_dp_word(dp_b_bank, wf, idx);
                #pragma unroll
                for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                    const uint32_t sh  = bi << 3;
                    const uint32_t qf  = (wf_v >> sh) & 0xFFu;
                    const uint32_t qb  = (wb_v >> sh) & 0xFFu;
                    const uint32_t vu  = __float_as_uint(e2m6_to_f(qf) + e2m6_to_f(qb));
                    const uint64_t k64 = ((uint64_t)vu << 20) | (uint64_t)s;
                    if (k64 < lmin[bi]) lmin[bi] = k64;
                }
            }
        }
        #pragma unroll
        for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
            uint64_t v = lmin[bi];
            const uint64_t o8  = __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            if (o8 < v) v = o8;
            const uint64_t o16 = __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            if (o16 < v) v = o16;
            const uint32_t tl = (bi << 3) | g;
            if (lane_id < 8u && tl < T_PER_W) atomicMin(&s_mn64[tl], (unsigned long long)v);
        }
        __syncthreads();
        if (tid < T_PER_W) {
            const uint32_t ts = wf * T_PER_W + tid;
            if (ts < wave_n_tiles) atomicMin(reinterpret_cast<unsigned long long*>(&g_bi_mn64[ts]), s_mn64[tid]);
        }
        __syncthreads();
    }
    grid_barrier_v13(barrier, barrier_exp);

    if (blockIdx.x == 0u && tid < wave_n_tiles) {
        const uint64_t k64 = ld_cg_u64_s(&g_bi_mn64[tid]);
        const uint32_t s0  = (uint32_t)(k64 & 0xFFFFFu);
        st_cg_u32(&g_bi_mn[tid],      (uint32_t)(k64 >> 20));
        st_cg_u32(&g_bi_min_s[tid],   s0);
        st_cg_u32(&g_bi_cand[tid][0], s0);
    }
    grid_barrier_v13(barrier, barrier_exp);

    // Pass 2: Per-CTA 64-bin histogram (zero global atomics)
    uint32_t* s_hist  = reinterpret_cast<uint32_t*>(s_dyn_smem); // <= 24*64 = 1536 u32
    float*    s_mn_f  = reinterpret_cast<float*>(s_hist + 2048u);
    uint32_t* s_mins2 = reinterpret_cast<uint32_t*>(s_mn_f + 32u);
    #pragma unroll 1
    for (uint32_t wf = 0u; wf < W_loc; ++wf) {
        #pragma unroll 1
        for (uint32_t i = tid; i < 2048u; i += 1024u) s_hist[i] = 0u;
        if (tid < T_PER_W) {
            const uint32_t ts = wf * T_PER_W + tid;
            s_mn_f[tid]  = (ts < wave_n_tiles) ? __uint_as_float(ld_cg_u32(&g_bi_mn[ts])) : 0.0f;
            s_mins2[tid] = (ts < wave_n_tiles) ? ld_cg_u32(&g_bi_min_s[ts]) : 0xFFFFFFFFu;
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t sb = s_lo; sb < s_hi; sb += 128u) {
            const uint32_t s = sb + (tid >> 3);
            if (s < s_hi) {
                const uint32_t idx  = (s << 3) | g;
                const uint32_t wf_v = ld_dp_word(dp_f_bank, wf, idx);
                const uint32_t wb_v = ld_dp_word(dp_b_bank, wf, idx);
                #pragma unroll
                for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                    const uint32_t tl = (bi << 3) | g;
                    if (tl >= T_PER_W || s == s_mins2[tl]) continue;
                    const uint32_t sh = bi << 3;
                    const uint32_t qf = (wf_v >> sh) & 0xFFu;
                    const uint32_t qb = (wb_v >> sh) & 0xFFu;
                    const float    v  = e2m6_to_f(qf) + e2m6_to_f(qb);
                    int b = (int)((v - s_mn_f[tl]) * 2.0f);
                    b = (b < 0) ? 0 : ((b > 63) ? 63 : b);
                    atomicAdd(&s_hist[(tl << 6) | (uint32_t)b], 1u);
                }
            }
        }
        __syncthreads();
        const uint32_t max_h = T_PER_W * 64u;
        #pragma unroll 1
        for (uint32_t i = tid; i < max_h; i += 1024u) {
            const uint32_t ts = wf * T_PER_W + (i >> 6);
            if (ts < wave_n_tiles) {
                st_cg_u16(&g_bi_cta_hist[ts][i & 63u][blockIdx.x], (uint16_t)s_hist[i]);
            }
        }
        __syncthreads();
    }
    grid_barrier_v13(barrier, barrier_exp);

    // Prefix sum across CTAs
    uint32_t* s_tot_b = reinterpret_cast<uint32_t*>(s_dyn_smem);
    #pragma unroll 1
    for (uint32_t ts = blockIdx.x; ts < wave_n_tiles; ts += gridDim.x) {
        if (tid < 64u) {
            uint32_t sum = 0u;
            #pragma unroll 1
            for (uint32_t blk = 0u; blk < gridDim.x; ++blk) {
                sum += (uint32_t)ld_cg_u16(&g_bi_cta_hist[ts][tid][blk]);
            }
            s_tot_b[tid] = sum;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t cum = 0u, bcut = 63u;
            #pragma unroll 1
            for (uint32_t b = 0u; b < 64u; ++b) {
                const uint32_t hb = s_tot_b[b];
                if (cum + hb >= k_use - 1u) { bcut = b; break; }
                cum += hb;
            }
            const uint32_t tot_take = ((1u + cum + s_tot_b[bcut]) < k_use) ? (1u + cum + s_tot_b[bcut]) : k_use;
            st_cg_u32(&g_bi_bcut[ts],   bcut);
            st_cg_u32(&g_bi_cnt[ts][0], 1u);
            st_cg_u32(&g_bi_cnt[ts][1], tot_take);
            uint32_t pos = 1u + cum;
            #pragma unroll 1
            for (uint32_t blk = 0u; blk < gridDim.x; ++blk) {
                const uint32_t c    = (uint32_t)ld_cg_u16(&g_bi_cta_hist[ts][bcut][blk]);
                const uint32_t rem  = (pos < k_use) ? (k_use - pos) : 0u;
                const uint32_t take = (c < rem) ? c : rem;
                st_cg_u16(&g_bi_cta_off[ts][blk], (uint16_t)pos);
                st_cg_u16(&g_bi_cta_lim[ts][blk], (uint16_t)take);
                pos += take;
            }
        }
        __syncthreads();
    }
    grid_barrier_v13(barrier, barrier_exp);

    // Pass 3: Deterministic Top-K scatter into g_bi_cand[ts][0..k_use-1]
    float*    s_mn3      = reinterpret_cast<float*>(s_dyn_smem);
    uint32_t* s_bc3      = reinterpret_cast<uint32_t*>(s_mn3 + 32u);
    uint32_t* s_mins3    = s_bc3 + 32u;
    uint32_t* s_off3     = s_mins3 + 32u;
    uint32_t* s_lim3     = s_off3 + 32u;
    uint32_t* s_emitted  = s_lim3 + 32u;
    uint32_t* s_straddle = s_emitted + 32u;
    uint32_t* s_wcnt     = s_straddle + 32u; // 32*8 = 256 u32
    uint32_t* s_wtot     = s_wcnt + 256u;    // 8 u32
    uint32_t* s_any_str  = s_wtot + 8u;      // 1 u32
    #pragma unroll 1
    for (uint32_t wf = 0u; wf < W_loc; ++wf) {
        if (tid == 0u) s_any_str[0] = 0u;
        if (tid < T_PER_W) {
            const uint32_t ts = wf * T_PER_W + tid;
            const bool     ok = (ts < wave_n_tiles);
            const uint32_t bc = ok ? ld_cg_u32(&g_bi_bcut[ts]) : 0u;
            const uint32_t lm = ok ? (uint32_t)ld_cg_u16(&g_bi_cta_lim[ts][blockIdx.x]) : 0u;
            const uint32_t hc = ok ? (uint32_t)ld_cg_u16(&g_bi_cta_hist[ts][bc][blockIdx.x]) : 0u;
            s_mn3[tid]      = ok ? __uint_as_float(ld_cg_u32(&g_bi_mn[ts])) : 0.0f;
            s_bc3[tid]      = bc;
            s_mins3[tid]    = ok ? ld_cg_u32(&g_bi_min_s[ts]) : 0xFFFFFFFFu;
            s_off3[tid]     = ok ? (uint32_t)ld_cg_u16(&g_bi_cta_off[ts][blockIdx.x]) : 0u;
            s_lim3[tid]     = lm;
            s_emitted[tid]  = 0u;
            s_straddle[tid] = (lm > 0u && lm < hc) ? 1u : 0u;
            if (lm > 0u && lm < hc) atomicOr(&s_any_str[0], 1u);
        }
        __syncthreads();
        const uint32_t any_str = s_any_str[0];

        #pragma unroll 1
        for (uint32_t sb = s_lo; sb < s_hi; sb += 128u) {
            const uint32_t s = sb + (tid >> 3);
            const bool valid = (s < s_hi);
            uint32_t wf_v = 0u, wb_v = 0u;
            if (valid) {
                const uint32_t idx = (s << 3) | g;
                wf_v = ld_dp_word(dp_f_bank, wf, idx);
                wb_v = ld_dp_word(dp_b_bank, wf, idx);
            }
            #pragma unroll
            for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                const uint32_t tl = (bi << 3) | g;
                const uint32_t ts = wf * T_PER_W + tl;
                uint32_t is_str_hit = 0u;
                if (valid && tl < T_PER_W && ts < wave_n_tiles && s != s_mins3[tl]) {
                    const uint32_t sh = bi << 3;
                    const uint32_t qf = (wf_v >> sh) & 0xFFu;
                    const uint32_t qb = (wb_v >> sh) & 0xFFu;
                    const float    v  = e2m6_to_f(qf) + e2m6_to_f(qb);
                    int b = (int)((v - s_mn3[tl]) * 2.0f);
                    b = (b < 0) ? 0 : ((b > 63) ? 63 : b);
                    const int bc = (int)s_bc3[tl];
                    if (b < bc) {
                        const uint32_t pos = atomicAdd(&g_bi_cnt[ts][0], 1u);
                        if (pos < k_use) st_cg_u32(&g_bi_cand[ts][pos], s);
                    } else if (b == bc && s_lim3[tl] > 0u) {
                        if (s_straddle[tl] == 0u) {
                            const uint32_t loc = atomicAdd(&s_emitted[tl], 1u);
                            if (loc < s_lim3[tl]) st_cg_u32(&g_bi_cand[ts][s_off3[tl] + loc], s);
                        } else {
                            is_str_hit = 1u;
                        }
                    }
                }
                if (any_str != 0u) {
                    const uint32_t m_g   = __ballot_sync(0xFFFFFFFFu, is_str_hit) & (0x01010101u << g);
                    const uint32_t my_rk = (uint32_t)__popc(m_g & ((1u << lane_id) - 1u));
                    if (lane_id < 8u) s_wcnt[(warp_id << 3) | g] = (uint32_t)__popc(m_g);
                    __syncthreads();
                    if (tid < 8u) {
                        uint32_t acc = 0u;
                        #pragma unroll 1
                        for (uint32_t w = 0u; w < 32u; ++w) {
                            const uint32_t c = s_wcnt[(w << 3) | tid];
                            s_wcnt[(w << 3) | tid] = acc;
                            acc += c;
                        }
                        s_wtot[tid] = acc;
                    }
                    __syncthreads();
                    if (is_str_hit != 0u) {
                        const uint32_t loc = s_emitted[tl] + s_wcnt[(warp_id << 3) | g] + my_rk;
                        if (loc < s_lim3[tl]) st_cg_u32(&g_bi_cand[ts][s_off3[tl] + loc], s);
                    }
                    __syncthreads();
                    if (tid < 8u && ((bi << 3) | tid) < T_PER_W) s_emitted[(bi << 3) | tid] += s_wtot[tid];
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }
    grid_barrier_v13(barrier, barrier_exp);
}

template <uint32_t M_SLICE, bool IS_GSS = false>
__device__ __noinline__ void v16_b5_tail_eval(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t wave_tile_base,
    uint32_t wave_n_tiles,
    uint32_t u_n_tiles)
{
    static_assert(M_SLICE == 24u || M_SLICE == 12u || M_SLICE == 8u, "Invalid M_SLICE");
    constexpr uint32_t Ws       = 15u;
    constexpr uint32_t N_STATES = 32768u;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<5>() : v15_ov<5>();
    constexpr int      TW       = 2 * OV + 1;
    constexpr int      TM       = v15_tm_sel<5, IS_GSS>();
    constexpr int      FB_OFF   = v13_wava_fb_offset<5>();
    constexpr uint32_t K_B      = IS_GSS ? V16_GSS_K : V15_K_B5;
    constexpr uint32_t N_PAR    = (K_B <= 64u) ? 64u
                                : ((K_B <= 128u) ? 128u
                                : ((K_B <= 256u) ? 256u : ((K_B <= 384u) ? 384u : 512u)));
    constexpr uint32_t N_PAR_W  = N_PAR >> 5;
    constexpr size_t   STRIDE   = v16_b5_tail_step_stride<M_SLICE>();
    constexpr size_t   BWD_OFF  = v16_b5_tail_bwd_off<M_SLICE, IS_GSS>();

    auto is_better = [](float c1, int32_t i1, uint32_t s1, float c0, int32_t i0, uint32_t s0) -> bool {
        return (c1 < c0) || (c1 == c0 && (i1 < i0 || (i1 == i0 && s1 < s0)));
    };
    auto read_tail_bp = [](const uint8_t* sp, uint32_t ml, uint32_t st) -> uint32_t {
        if constexpr (M_SLICE == 24u) return read_bp_v16_pack20_10_b5<false>(sp, ml, st);
        else if constexpr (M_SLICE == 12u) return read_bp_v16_pack15_b5<false>(sp, ml, st);
        else return read_bp_v16_pack10_b5<false>(sp, ml, st);
    };

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    uint8_t* sm_u8 = reinterpret_cast<uint8_t*>(s_dyn_smem);
    constexpr uint32_t OFF_X = (K_B * 4u + 15u) & ~15u;
    uint32_t* s_cand   = reinterpret_cast<uint32_t*>(sm_u8 + 0u);
    float4*   s_X_tile = reinterpret_cast<float4*>(sm_u8 + OFF_X);
    float*    s_rc     = reinterpret_cast<float*>(sm_u8 + OFF_X + 1280u);
    uint32_t* s_rs     = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1408u);
    int32_t*  s_rtb    = reinterpret_cast<int32_t*>(sm_u8 + OFF_X + 1536u);
    uint32_t* s_meta   = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1664u);
    uint16_t* s_sf_u16 = reinterpret_cast<uint16_t*>(sm_u8 + OFF_X + 1792u);
    float*    s_cf_f32 = reinterpret_cast<float*>(sm_u8 + OFF_X + 1792u + ((TW * N_PAR * 2u + 15u) & ~15u));

    #pragma unroll 1
    for (uint32_t t_slot = blockIdx.x; t_slot < wave_n_tiles; t_slot += gridDim.x) {
        const uint32_t tile_idx = wave_tile_base + t_slot;
        if (tile_idx >= u_n_tiles) continue;

        const uint32_t cut      = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
        const uint32_t w_l      = t_slot / M_SLICE;
        const uint32_t ml       = t_slot - w_l * M_SLICE;
        const uint32_t slice_tb = wave_tile_base + w_l * M_SLICE;
        const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
        const uint8_t* b_bp_base = f_bp_base + BWD_OFF;

        auto read_bp_b_ptr = [&](const uint8_t* sp, uint32_t st_l) -> uint32_t {
            const uint32_t st_rot = ((st_l << 5) | (st_l >> 10)) & (N_STATES - 1u);
            return read_tail_bp(sp, ml, st_rot);
        };

        const uint32_t raw_cnt  = ld_cg_u32(&g_bi_cnt[t_slot][1]);
        const uint32_t cand_cnt = (raw_cnt < K_B) ? raw_cnt : K_B;
        if (tid < cand_cnt) s_cand[tid] = ld_cg_u32(&g_bi_cand[t_slot][tid]);
        if (tid < N_PAR_W) { s_rc[tid] = 1e30f; s_rs[tid] = 0u; s_rtb[tid] = -1; }
        if (tid < 64u) {
            const float4 xq = ld_cg_f4(&X_quads[(size_t)tile_idx * 64u + ((tid + cut) & 63u)]);
            s_X_tile[tid] = xq;
            float e = xq.x * xq.x + xq.y * xq.y + xq.z * xq.z + xq.w * xq.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xFFFFFFFFu, e, off);
            if (lane_id == 0u) s_rc[warp_id] = e;
        }
        __syncthreads();
        if (tid == 0u) {
            s_meta[6] = __float_as_uint(s_rc[0] + s_rc[1]);
            s_meta[5] = __float_as_uint(-1e30f);
        }
        if (tid < N_PAR_W) { s_rc[tid] = 1e30f; s_rs[tid] = 0u; s_rtb[tid] = -1; }
        __syncthreads();

        if (tid < N_PAR) {
            float    my_best_c   = 1e30f;
            uint32_t my_best_sm  = 0u;
            int32_t  my_best_idx = -1;

            #pragma unroll 1
            for (uint32_t ci = tid; ci < cand_cnt; ci += N_PAR) {
                const uint32_t sm = s_cand[ci];
                uint32_t sf = sm;
                float    cf = 0.0f;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * STRIDE;
                #pragma unroll 1
                for (int u = TM - 1; u >= -OV; --u) {
                    const uint32_t p = read_tail_bp(sp_f, ml, sf);
                    sp_f -= STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    cf += v13_edge_cost(e, s_X_tile[(uint32_t)u & 63u]);
                    sf = e >> 5;
                    if (u <= OV) {
                        const uint32_t idx = (uint32_t)(u + OV);
                        s_sf_u16[idx * N_PAR + tid] = (uint16_t)(sf & 0xFFFFu);
                        s_cf_f32[idx * N_PAR + tid] = cf;
                    }
                }
                uint32_t sb = sm;
                float    cb = 0.0f;
                if constexpr (TM >= 64 - OV) {
                    const uint32_t idx0 = (uint32_t)(TM - (64 - OV));
                    const uint32_t sf_chk = (uint32_t)s_sf_u16[idx0 * N_PAR + tid];
                    if (sb == sf_chk) {
                        const float tot = s_cf_f32[idx0 * N_PAR + tid];
                        if (is_better(tot, (int32_t)idx0, sm, my_best_c, my_best_idx, my_best_sm)) {
                            my_best_c = tot; my_best_sm = sm; my_best_idx = (int32_t)idx0;
                        }
                    }
                }
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * STRIDE;
                #pragma unroll 1
                for (int v = TM; v < 64 + OV; ++v) {
                    const uint32_t y = read_bp_b_ptr(sp_b, sb);
                    sp_b -= STRIDE;
                    const uint32_t e = (sb << 5) | y;
                    cb += v13_edge_cost(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (N_STATES - 1u);
                    if (ci == 0u && v == 63) {
                        s_meta[5] = __float_as_uint(s_cf_f32[OV * N_PAR + tid] + cb);
                    }
                    if (v + 1 >= 64 - OV) {
                        const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                        const uint32_t sf_chk = (uint32_t)s_sf_u16[idx * N_PAR + tid];
                        if (sb == sf_chk) {
                            const float tot = s_cf_f32[idx * N_PAR + tid] + cb;
                            if (is_better(tot, (int32_t)idx, sm, my_best_c, my_best_idx, my_best_sm)) {
                                my_best_c = tot; my_best_sm = sm; my_best_idx = (int32_t)idx;
                            }
                        }
                    }
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_best_c,   off);
                const uint32_t osm = __shfl_xor_sync(0xFFFFFFFFu, my_best_sm,  off);
                const int32_t  oid = __shfl_xor_sync(0xFFFFFFFFu, my_best_idx, off);
                if (is_better(oc, oid, osm, my_best_c, my_best_idx, my_best_sm)) {
                    my_best_c = oc; my_best_sm = osm; my_best_idx = oid;
                }
            }
            if (lane_id == 0u) {
                s_rc[warp_id]  = my_best_c;
                s_rs[warp_id]  = my_best_sm;
                s_rtb[warp_id] = my_best_idx;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float    wc   = s_rc[0];
            uint32_t wsm  = s_rs[0];
            int32_t  widx = s_rtb[0];
            #pragma unroll 1
            for (uint32_t w = 1u; w < N_PAR_W; ++w) {
                if (is_better(s_rc[w], s_rtb[w], s_rs[w], wc, widx, wsm)) {
                    wc = s_rc[w]; wsm = s_rs[w]; widx = s_rtb[w];
                }
            }
            const float o64      = __uint_as_float(s_meta[5]);
            const float open_mse = fmaxf(1.0f, __uint_as_float(s_meta[6]) + o64);
            const bool  gap_ok   = IS_GSS || ((wc - o64) <= (V15_GAP_REL * open_mse));
            if (widx >= 0 && gap_ok && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                const int u_win = widx - OV;
                uint32_t sf = wsm;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * STRIDE;
                #pragma unroll 1
                for (int u = TM - 1; u >= u_win; --u) {
                    const uint32_t p = read_tail_bp(sp_f, ml, sf);
                    sp_f -= STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                    sf = e >> 5;
                }
                uint32_t sb = wsm;
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * STRIDE;
                #pragma unroll 1
                for (int v = TM; v < u_win + 64; ++v) {
                    const uint32_t y = read_bp_b_ptr(sp_b, sb);
                    sp_b -= STRIDE;
                    const uint32_t e = (sb << 5) | y;
                    st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
                    sb = e & (N_STATES - 1u);
                }
                if (sf == sb) {
                    st_cg_f32(&slot->best_cost[tile_idx], wc);
                    st_cg_u8(&slot->closed[tile_idx], 1u);
                }
            }
            if (ld_cg_u8(&slot->closed[tile_idx]) == 0u) {
                if constexpr (IS_GSS) {
                    uint32_t sf = s_cand[0];
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * STRIDE;
                    #pragma unroll 1
                    for (int u = TM - 1; u >= 0; --u) {
                        const uint32_t p = read_tail_bp(sp_f, ml, sf);
                        sp_f -= STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                        sf = e >> 5;
                    }
                    uint32_t sb = s_cand[0];
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * STRIDE;
                    #pragma unroll 1
                    for (int v = TM; v < 64; ++v) {
                        const uint32_t y = read_bp_b_ptr(sp_b, sb);
                        sp_b -= STRIDE;
                        const uint32_t e = (sb << 5) | y;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
                        sb = e & (N_STATES - 1u);
                    }
                    st_cg_u8(&slot->closed[tile_idx], 1u);
                } else {
                    st_cg_i32(&slot->pin_st[tile_idx],   (int32_t)s_cand[0]);
                    st_cg_i32(&slot->pin_end[tile_idx],  (int32_t)s_cand[0]);
                    st_cg_u8(&slot->pin_shift[tile_idx], (uint8_t)((TM + (int)cut - FB_OFF) & 63));
#if defined(V18_PHASEC_FAST_EXIT) && V18_PHASEC_FAST_EXIT
                    v18_phasec_bump_unclosed();
#endif
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t M_SLICE, bool IS_GSS = false>
__device__ __forceinline__ void v16_b5_tail_collect_and_eval(
    const void* __restrict__ dp_f_bank,
    const void* __restrict__ dp_b_bank,
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t wave_tile_base,
    uint32_t wave_n_tiles,
    uint32_t u_n_tiles)
{
    constexpr uint32_t K_USE = IS_GSS ? V16_GSS_K : V15_K_B5;
    v16_b5_tail_collect_cands<M_SLICE>(
        dp_f_bank, dp_b_bank, s_dyn_smem, barrier, barrier_exp, wave_n_tiles, K_USE);
    v16_b5_tail_eval<M_SLICE, IS_GSS>(
        X_quads, bp, s_dyn_smem, slot, wave_tile_base, wave_n_tiles, u_n_tiles);
    grid_barrier_v13(barrier, barrier_exp);
}

// ============================================================================
// TARGET 2A ITEM 5: st==1 Lossless LSB-Stamping in B=3/4 Fwd & Bwd (0 Spills!)
//   - Callers build s_a_flat using make_v16_a_e2m6_st1bias<B>(...) so st==1
//     produces strictly positive d >= +BIAS_F.
//   - st==0: untouched full-FP16 h2_argmin_update (zero s_mid precision loss).
//   - st==1: stamps k in low 3 bits (B=3, 0xFFF8FFF8u) or low 4 bits (B=4,
//     0xFFF0FFF0u) via v14_lop3_stamp + h2_min, freeing 8 k* registers and
//     killing ALL local spills (STL=0, LDL=0) + skipping add(HBIAS2) in E2M6!
// ============================================================================

__device__ __noinline__ void v16b_b3_hmma_fwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint8_t* __restrict__ s_bp_pack,
    const uint32_t* __restrict__ s_bp_bt,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = 0x20000000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x026EABD8u : 0x1F1B36ABu;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t x_sub      = __shfl_sync(0xFFFFFFFFu, warp_id >> 3, 0);
    const uint32_t w_idx      = __shfl_sync(0xFFFFFFFFu, warp_id & 7u, 0);
    const uint32_t sub_bar    = x_sub + 1u;
    const uint32_t sub_cta_id = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_stride = gridDim.x << 2;
    uint4* const   s_mid_sub  = s_dyn_smem + (size_t)x_sub * 512u;
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid_sub[swiz_col(w_idx, g)]);
    const uint32_t bp_off     = (t_in << 3) | g;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr size_t   DP_STEP    = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3      = v13_e2m6_bias_h2<3>();
    constexpr uint32_t STAMP_MASK = 0xFFF8FFF8u;

    #pragma unroll 1
    for (uint32_t x_lo = sub_cta_id; x_lo < 2048u; x_lo += sub_stride) {
        // st == 0 (exact full-FP16 h2_argmin_update)
        {
            const uint2 af0 = s_a_flat[lane_id], af1 = s_a_flat[32u | lane_id];
            const uint2 af2 = s_a_flat[64u | lane_id], af3 = s_a_flat[96u | lane_id];
            const uint32_t d_base = (w_idx << 14) | (x_lo << 3);
            const uint32_t s0_b   = (w_idx << 11) | x_lo;
            const uint2*   dp_p   = dp_in + (size_t)s0_b * 8u + g;
            const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint2 dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
                uint32_t c0, c1;
                c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                c0 = __byte_perm(dpy, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpy, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                c0 = __byte_perm(dpy, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpy, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                c0 = __byte_perm(dpy, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpy, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                c0 = __byte_perm(dpy, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpy, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dp.x, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dp.x, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                c0 = __byte_perm(dp.x, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dp.x, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                c0 = __byte_perm(dp.y, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dp.y, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x00070007u); h2_argmin_update(d1, b23_2, k23_2, 0x00070007u);
                c0 = __byte_perm(dp.y, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dp.y, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x00070007u); h2_argmin_update(d1, b23_3, k23_3, 0x00070007u);
            }
            const uint32_t m_b = w_idx << 3;
            s_mid_sub[swiz_col(m_b + n0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            s_mid_sub[swiz_col(m_b + n1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            uint8_t* const sp0_0 = s_bp_sp[0][0];
            uint8_t* const sp0_1 = s_bp_sp[0][1];
            if (sp0_0 != nullptr) {
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_0) + bp_off, d_base >> 3, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                if (sp0_1 != nullptr) {
                    if (s_bp_pack[1]) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_1) + bp_off, d_base >> 3, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
                    else              flush_bp_v13_planar_tail_n8<3>(sp0_1, s_bp_bt[1], d_base >> 3, k01_2, k23_2, k01_3, k23_3, g, t_in, pol_ef);
                }
            }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");

        // st == 1 (3-bit lossless LSB-stamping -> 0 k* regs, 0 spills, 100% bit-exact!)
        {
            const uint2 af0 = s_a_flat[128u | lane_id], af1 = s_a_flat[160u | lane_id];
            const uint2 af2 = s_a_flat[192u | lane_id], af3 = s_a_flat[224u | lane_id];
            const uint32_t d_base = (x_lo << 6) | (w_idx << 3);
            uint32_t sdp_off = s_mid_st1_base;
            const uint64_t p0_64 = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, dpw = dp.w;
                c0 = __byte_perm(dp.x, dp.x, 0x1010u); c1 = __byte_perm(dp.x, dp.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = d0 & STAMP_MASK; b23_0 = d1 & STAMP_MASK;
                c0 = __byte_perm(dp.y, dp.y, 0x1010u); c1 = __byte_perm(dp.y, dp.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = d0 & STAMP_MASK; b23_1 = d1 & STAMP_MASK;
                c0 = __byte_perm(dp.z, dp.z, 0x1010u); c1 = __byte_perm(dp.z, dp.z, 0x3232u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = d0 & STAMP_MASK; b23_2 = d1 & STAMP_MASK;
                c0 = __byte_perm(dpw, dpw, 0x1010u); c1 = __byte_perm(dpw, dpw, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = d0 & STAMP_MASK; b23_3 = d1 & STAMP_MASK;
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, dpw = dp.w;
                c0 = __byte_perm(dp.x, dp.x, 0x1010u); c1 = __byte_perm(dp.x, dp.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(dp.y, dp.y, 0x1010u); c1 = __byte_perm(dp.y, dp.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(dp.z, dp.z, 0x1010u); c1 = __byte_perm(dp.z, dp.z, 0x3232u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(dpw, dpw, 0x1010u); c1 = __byte_perm(dpw, dpw, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, ks, STAMP_MASK));
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dp.x, dp.x, 0x1010u); c1 = __byte_perm(dp.x, dp.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, 0x00070007u, STAMP_MASK)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, 0x00070007u, STAMP_MASK));
                c0 = __byte_perm(dp.y, dp.y, 0x1010u); c1 = __byte_perm(dp.y, dp.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, 0x00070007u, STAMP_MASK)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, 0x00070007u, STAMP_MASK));
                c0 = __byte_perm(dp.z, dp.z, 0x1010u); c1 = __byte_perm(dp.z, dp.z, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, 0x00070007u, STAMP_MASK)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, 0x00070007u, STAMP_MASK));
                c0 = __byte_perm(dp.w, dp.w, 0x1010u); c1 = __byte_perm(dp.w, dp.w, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, 0x00070007u, STAMP_MASK)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, 0x00070007u, STAMP_MASK));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
            mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            st_dp_na_el_u64(&dp_out[(size_t)(d_base + n0) * 8u + g], h2u4_pos_to_e2m6<3>(h0), pol_el);
            st_dp_na_el_u64(&dp_out[(size_t)(d_base + n1) * 8u + g], h2u4_pos_to_e2m6<3>(h1), pol_el);
            uint8_t* const sp1_0 = s_bp_sp[1][0];
            uint8_t* const sp1_1 = s_bp_sp[1][1];
            if (sp1_0 != nullptr) {
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_0) + bp_off, d_base >> 3, b01_0, b23_0, b01_1, b23_1, t_in, pol_ef);
                if (sp1_1 != nullptr) {
                    if (s_bp_pack[1]) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_1) + bp_off, d_base >> 3, b01_2, b23_2, b01_3, b23_3, t_in, pol_ef);
                    else              flush_bp_v13_planar_tail_n8<3>(sp1_1, s_bp_bt[1], d_base >> 3, b01_2, b23_2, b01_3, b23_3, g, t_in, pol_ef);
                }
            }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }
    mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = h2u4_pos_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}

__device__ __noinline__ void v16b_b3_hmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* __restrict__ bp0_lo,
    uint8_t* __restrict__ bp0_hi,
    uint8_t* __restrict__ bp1_lo,
    uint8_t* __restrict__ bp1_hi,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x55EC1000u : 0x9B559000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x00000137u : 0x00000F8Du;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t x_sub   = __shfl_sync(0xFFFFFFFFu, warp_id >> 3, 0);
    const uint32_t w_idx   = __shfl_sync(0xFFFFFFFFu, warp_id & 7u, 0);
    const uint32_t sub_bar = x_sub + 1u;
    const uint32_t sub_id  = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_str = gridDim.x << 2;
    uint4* const   s_mid   = s_dyn_smem + (size_t)x_sub * 512u;
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(w_idx, g)]);
    const uint32_t bp_off  = (t_in << 3) | g;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr uint32_t BH2_3      = v13_e2m6_bias_h2<3>();
    constexpr uint32_t STAMP_MASK = 0xFFF8FFF8u;

    #pragma unroll 1
    for (uint32_t x_mid = sub_id; x_mid < 2048u; x_mid += sub_str) {
        // st == 0 (exact full-FP16 h2_argmin_update)
        {
            const uint2 af0 = s_a_flat[lane_id], af1 = s_a_flat[32u | lane_id];
            const uint2 af2 = s_a_flat[64u | lane_id], af3 = s_a_flat[96u | lane_id];
            const uint32_t s_base = (x_mid << 6) | (w_idx << 3);
            const uint32_t e_init = (g << 17) | s_base;
            const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            const uint2* dp_p = dp_in + (size_t)s_base * 8u + g;
            uint2 dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
                uint32_t c0, c1;
                c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                c0 = __byte_perm(dpy, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpy, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                c0 = __byte_perm(dpy, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpy, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                c0 = __byte_perm(dpy, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpy, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                c0 = __byte_perm(dpy, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpy, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dp.x, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dp.x, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                c0 = __byte_perm(dp.x, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dp.x, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                c0 = __byte_perm(dp.y, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dp.y, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x00070007u); h2_argmin_update(d1, b23_2, k23_2, 0x00070007u);
                c0 = __byte_perm(dp.y, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dp.y, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x00070007u); h2_argmin_update(d1, b23_3, k23_3, 0x00070007u);
            }
            const uint32_t r0 = (w_idx << 3) | n0, r1 = (w_idx << 3) | n1;
            s_mid[swiz_col(r0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            s_mid[swiz_col(r1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            const uint32_t g8 = (x_mid << 3) | w_idx;
            flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(bp0_lo) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
            if (bp0_hi != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(bp0_hi) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");

        // st == 1 (3-bit lossless LSB-stamping -> 0 k* regs, 0 spills, 100% bit-exact!)
        {
            const uint2 af0 = s_a_flat[128u | lane_id], af1 = s_a_flat[160u | lane_id];
            const uint2 af2 = s_a_flat[192u | lane_id], af3 = s_a_flat[224u | lane_id];
            const uint32_t e_init = (g << 17) | (w_idx << 14) | (x_mid << 3);
            const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint32_t sdp_off = s_mid_st1_base;
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, cw = cur.w;
                c0 = __byte_perm(cur.x, cur.x, 0x1010u); c1 = __byte_perm(cur.x, cur.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = d0 & STAMP_MASK; b23_0 = d1 & STAMP_MASK;
                c0 = __byte_perm(cur.y, cur.y, 0x1010u); c1 = __byte_perm(cur.y, cur.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = d0 & STAMP_MASK; b23_1 = d1 & STAMP_MASK;
                c0 = __byte_perm(cur.z, cur.z, 0x1010u); c1 = __byte_perm(cur.z, cur.z, 0x3232u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = d0 & STAMP_MASK; b23_2 = d1 & STAMP_MASK;
                c0 = __byte_perm(cw, cw, 0x1010u); c1 = __byte_perm(cw, cw, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = d0 & STAMP_MASK; b23_3 = d1 & STAMP_MASK;
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, cw = cur.w;
                c0 = __byte_perm(cur.x, cur.x, 0x1010u); c1 = __byte_perm(cur.x, cur.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(cur.y, cur.y, 0x1010u); c1 = __byte_perm(cur.y, cur.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(cur.z, cur.z, 0x1010u); c1 = __byte_perm(cur.z, cur.z, 0x3232u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(cw, cw, 0x1010u); c1 = __byte_perm(cw, cw, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, ks, STAMP_MASK));
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(cur.x, cur.x, 0x1010u); c1 = __byte_perm(cur.x, cur.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, 0x00070007u, STAMP_MASK)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, 0x00070007u, STAMP_MASK));
                c0 = __byte_perm(cur.y, cur.y, 0x1010u); c1 = __byte_perm(cur.y, cur.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, 0x00070007u, STAMP_MASK)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, 0x00070007u, STAMP_MASK));
                c0 = __byte_perm(cur.z, cur.z, 0x1010u); c1 = __byte_perm(cur.z, cur.z, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, 0x00070007u, STAMP_MASK)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, 0x00070007u, STAMP_MASK));
                c0 = __byte_perm(cur.w, cur.w, 0x1010u); c1 = __byte_perm(cur.w, cur.w, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, 0x00070007u, STAMP_MASK)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, 0x00070007u, STAMP_MASK));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            const uint32_t st0 = (n0 << 14) | (w_idx << 11) | x_mid;
            const uint32_t st1 = (n1 << 14) | (w_idx << 11) | x_mid;
            st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], h2u4_pos_to_e2m6<3>(h0), pol_el);
            st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], h2u4_pos_to_e2m6<3>(h1), pol_el);
            mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
            mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            const uint32_t g8 = (w_idx << 11) | x_mid;
            flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(bp1_lo) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pol_ef);
            if (bp1_hi != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(bp1_hi) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pol_ef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }
    mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = h2u4_pos_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}

__device__ __noinline__ void v16b_b4_hmma_fwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint8_t* __restrict__ s_bp_pack,
    const uint32_t* __restrict__ s_bp_bt,
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x10000000u : 0x90000000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x013755ECu : 0x0F8D9B55u;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t w_e  = __shfl_sync(0xFFFFFFFFu, warp_id >> 1, 0);
    const uint32_t hn_e = __shfl_sync(0xFFFFFFFFu, warp_id & 1u, 0);
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[(w_e << 3) | (g ^ (w_e & 7u))]);
    const uint32_t total_items = W_loc * 256u;
    uint32_t cur_w = 0u;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr size_t   DP_STEP    = (size_t)(1u << 12) * 8u;
    constexpr uint32_t BH2_4      = v13_e2m6_bias_h2<4>();
    constexpr uint32_t STAMP_MASK = 0xFFF0FFF0u;

    auto flush_mq_w = [&](uint32_t wl) {
        mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
        mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
        mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
        mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
        if (t_in == 0u) {
            const uint2 em = h2u4_pos_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
            const uint32_t off = wl << 6;
            atomicMin(&s_lm_mq[off + g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[off + g +  8u], (em.x >>  8) & 0xFFu);
            atomicMin(&s_lm_mq[off + g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[off + g + 24u], (em.x >> 24) & 0xFFu);
            atomicMin(&s_lm_mq[off + g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[off + g + 40u], (em.y >>  8) & 0xFFu);
            atomicMin(&s_lm_mq[off + g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[off + g + 56u], (em.y >> 24) & 0xFFu);
        }
    };

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t w_l  = item >> 8;
        const uint32_t x_lo = item & 255u;
        if (w_l != cur_w) { flush_mq_w(cur_w); cur_w = w_l; mh0 = mh1 = mh2 = mh3 = 0x7BFF7BFFu; }
        const uint2* din_w  = dp_in  + (size_t)w_l * 65536u * 8u;
        uint2*       dout_w = dp_out + (size_t)w_l * 65536u * 8u;
        const uint32_t sl0  = w_l << 1;

        // st == 0 (exact full-FP16 h2_argmin_update)
        {
            const uint2 af0 = s_a_flat[(w_l << 8) | lane_id],        af1 = s_a_flat[(w_l << 8) | 32u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 64u | lane_id],  af3 = s_a_flat[(w_l << 8) | 96u | lane_id];
            const uint32_t db = (w_e << 12) | (x_lo << 4) | (hn_e << 3);
            const uint2* dp_p = din_w + (size_t)(((w_e << 8) | x_lo) * 8u + g);
            const uint64_t p0_64 = (uint64_t)((db | g) << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint2 dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
                uint32_t c0, c1;
                c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                c0 = __byte_perm(dpy, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dpy, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                c0 = __byte_perm(dpy, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dpy, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                c0 = __byte_perm(dpy, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dpy, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                c0 = __byte_perm(dpy, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dpy, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dp.x, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dp.x, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x000F000Fu); h2_argmin_update(d1, b23_0, k23_0, 0x000F000Fu);
                c0 = __byte_perm(dp.x, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dp.x, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x000F000Fu); h2_argmin_update(d1, b23_1, k23_1, 0x000F000Fu);
                c0 = __byte_perm(dp.y, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dp.y, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x000F000Fu); h2_argmin_update(d1, b23_2, k23_2, 0x000F000Fu);
                c0 = __byte_perm(dp.y, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dp.y, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x000F000Fu); h2_argmin_update(d1, b23_3, k23_3, 0x000F000Fu);
            }
            const uint32_t mb = (w_e << 4) | (hn_e << 3);
            s_mid[swiz_col(mb + n0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            s_mid[swiz_col(mb + n1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            uint8_t* sp0 = s_bp_sp[0][sl0];
            if (sp0 != nullptr) {
                if (s_bp_pack[sl0]) flush_bp_v13_pack32_n8_b4_cs(sp0, db >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
                else                flush_bp_v13_planar_tail_n8<4>(sp0, s_bp_bt[sl0], db >> 3, k01_0, k23_0, k01_1, k23_1, g, t_in, pol_ef);
            }
            uint8_t* sp1 = s_bp_sp[0][sl0 | 1u];
            if (sp1 != nullptr) {
                if (s_bp_pack[sl0 | 1u]) flush_bp_v13_pack32_n8_b4_cs(sp1, db >> 3, k01_2, k23_2, k01_3, k23_3, lane_id, pol_ef);
                else                     flush_bp_v13_planar_tail_n8<4>(sp1, s_bp_bt[sl0 | 1u], db >> 3, k01_2, k23_2, k01_3, k23_3, g, t_in, pol_ef);
            }
        }
        __syncthreads();

        // st == 1 (4-bit lossless LSB-stamping -> 0 k* regs, 0 spills, 0 k-leakage!)
        {
            const uint2 af0 = s_a_flat[(w_l << 8) | 128u | lane_id], af1 = s_a_flat[(w_l << 8) | 160u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 192u | lane_id], af3 = s_a_flat[(w_l << 8) | 224u | lane_id];
            const uint32_t db = (x_lo << 8) | (w_e << 4) | (hn_e << 3);
            uint32_t sdp_off = s_mid_st1_base;
            const uint64_t p0_64 = (uint64_t)((db | g) << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, dpw = dp.w;
                c0 = __byte_perm(dp.x, dp.x, 0x1010u); c1 = __byte_perm(dp.x, dp.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = d0 & STAMP_MASK; b23_0 = d1 & STAMP_MASK;
                c0 = __byte_perm(dp.y, dp.y, 0x1010u); c1 = __byte_perm(dp.y, dp.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = d0 & STAMP_MASK; b23_1 = d1 & STAMP_MASK;
                c0 = __byte_perm(dp.z, dp.z, 0x1010u); c1 = __byte_perm(dp.z, dp.z, 0x3232u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 2048u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = d0 & STAMP_MASK; b23_2 = d1 & STAMP_MASK;
                c0 = __byte_perm(dpw, dpw, 0x1010u); c1 = __byte_perm(dpw, dpw, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = d0 & STAMP_MASK; b23_3 = d1 & STAMP_MASK;
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, dpw = dp.w;
                c0 = __byte_perm(dp.x, dp.x, 0x1010u); c1 = __byte_perm(dp.x, dp.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(dp.y, dp.y, 0x1010u); c1 = __byte_perm(dp.y, dp.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(dp.z, dp.z, 0x1010u); c1 = __byte_perm(dp.z, dp.z, 0x3232u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 2048u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(dpw, dpw, 0x1010u); c1 = __byte_perm(dpw, dpw, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, ks, STAMP_MASK));
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dp.x, dp.x, 0x1010u); c1 = __byte_perm(dp.x, dp.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, 0x000F000Fu, STAMP_MASK)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, 0x000F000Fu, STAMP_MASK));
                c0 = __byte_perm(dp.y, dp.y, 0x1010u); c1 = __byte_perm(dp.y, dp.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, 0x000F000Fu, STAMP_MASK)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, 0x000F000Fu, STAMP_MASK));
                c0 = __byte_perm(dp.z, dp.z, 0x1010u); c1 = __byte_perm(dp.z, dp.z, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, 0x000F000Fu, STAMP_MASK)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, 0x000F000Fu, STAMP_MASK));
                c0 = __byte_perm(dp.w, dp.w, 0x1010u); c1 = __byte_perm(dp.w, dp.w, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, 0x000F000Fu, STAMP_MASK)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, 0x000F000Fu, STAMP_MASK));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
            mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            st_dp_na_el_u64(&dout_w[(size_t)(db + n0) * 8u + g], h2u4_pos_to_e2m6<4>(h0), pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)(db + n1) * 8u + g], h2u4_pos_to_e2m6<4>(h1), pol_el);
            uint8_t* sp0 = s_bp_sp[1][sl0];
            if (sp0 != nullptr) {
                if (s_bp_pack[sl0]) flush_bp_v13_pack32_n8_b4_cs(sp0, db >> 3, b01_0, b23_0, b01_1, b23_1, lane_id, pol_ef);
                else                flush_bp_v13_planar_tail_n8<4>(sp0, s_bp_bt[sl0], db >> 3, b01_0, b23_0, b01_1, b23_1, g, t_in, pol_ef);
            }
            uint8_t* sp1 = s_bp_sp[1][sl0 | 1u];
            if (sp1 != nullptr) {
                if (s_bp_pack[sl0 | 1u]) flush_bp_v13_pack32_n8_b4_cs(sp1, db >> 3, b01_2, b23_2, b01_3, b23_3, lane_id, pol_ef);
                else                     flush_bp_v13_planar_tail_n8<4>(sp1, s_bp_bt[sl0 | 1u], db >> 3, b01_2, b23_2, b01_3, b23_3, g, t_in, pol_ef);
            }
        }
        __syncthreads();
    }
    flush_mq_w(cur_w);
}

__device__ __noinline__ void v16b_b4_hmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = __shfl_sync(0xFFFFFFFFu, tid >> 5, 0);
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x55EC1000u : 0x9B559000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x00000137u : 0x00000F8Du;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t w_e  = __shfl_sync(0xFFFFFFFFu, warp_id >> 1, 0);
    const uint32_t hn_e = __shfl_sync(0xFFFFFFFFu, warp_id & 1u, 0);
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(w_e, g)]);
    const uint32_t total_items = W_loc * 256u;
    uint32_t cur_w = 0u;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr uint32_t BH2_4      = v13_e2m6_bias_h2<4>();
    constexpr uint32_t STAMP_MASK = 0xFFF0FFF0u;

    auto flush_mq_w = [&](uint32_t wl) {
        mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
        mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
        mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
        mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
        if (t_in == 0u) {
            const uint2 em = h2u4_pos_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
            const uint32_t off = wl << 6;
            atomicMin(&s_lm_mq[off + g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[off + g +  8u], (em.x >>  8) & 0xFFu);
            atomicMin(&s_lm_mq[off + g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[off + g + 24u], (em.x >> 24) & 0xFFu);
            atomicMin(&s_lm_mq[off + g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[off + g + 40u], (em.y >>  8) & 0xFFu);
            atomicMin(&s_lm_mq[off + g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[off + g + 56u], (em.y >> 24) & 0xFFu);
        }
    };

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t w_l   = item >> 8;
        const uint32_t x_mid = item & 255u;
        if (w_l != cur_w) { flush_mq_w(cur_w); cur_w = w_l; mh0 = mh1 = mh2 = mh3 = 0x7BFF7BFFu; }
        const uint2*   din_w  = dp_in  + (size_t)w_l * 65536u * 8u;
        uint2*         dout_w = dp_out + (size_t)w_l * 65536u * 8u;
        const uint32_t sl0    = w_l << 1;

        // st == 0 (exact full-FP16 h2_argmin_update)
        {
            const uint2 af0 = s_a_flat[(w_l << 8) | lane_id],        af1 = s_a_flat[(w_l << 8) | 32u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 64u | lane_id],  af3 = s_a_flat[(w_l << 8) | 96u | lane_id];
            const uint32_t s_base = (x_mid << 8) | (w_e << 4);
            const uint32_t e_init = (((hn_e << 3) | g) << 16) | s_base;
            const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            const uint2* dp_p = din_w + (size_t)s_base * 8u + g;
            uint2 dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
                uint32_t c0, c1;
                c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                c0 = __byte_perm(dpy, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dpy, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                c0 = __byte_perm(dpy, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dpy, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                c0 = __byte_perm(dpy, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dpy, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                c0 = __byte_perm(dpy, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dpy, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dp.x, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dp.x, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x000F000Fu); h2_argmin_update(d1, b23_0, k23_0, 0x000F000Fu);
                c0 = __byte_perm(dp.x, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dp.x, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x000F000Fu); h2_argmin_update(d1, b23_1, k23_1, 0x000F000Fu);
                c0 = __byte_perm(dp.y, 0u, 0x4040u)*16u + BH2_4; c1 = __byte_perm(dp.y, 0u, 0x4141u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x000F000Fu); h2_argmin_update(d1, b23_2, k23_2, 0x000F000Fu);
                c0 = __byte_perm(dp.y, 0u, 0x4242u)*16u + BH2_4; c1 = __byte_perm(dp.y, 0u, 0x4343u)*16u + BH2_4; mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x000F000Fu); h2_argmin_update(d1, b23_3, k23_3, 0x000F000Fu);
            }
            const uint32_t v0 = (hn_e << 3) | n0, v1 = (hn_e << 3) | n1;
            const uint32_t r0 = (w_e << 4) | v0, r1 = (w_e << 4) | v1;
            s_mid[swiz_col(r0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            s_mid[swiz_col(r1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            const uint32_t g8 = (((x_mid << 4) | w_e) << 1) | hn_e;
            uint8_t* const bp0_0 = s_bp_sp[0][sl0];
            uint8_t* const bp0_1 = s_bp_sp[0][sl0 | 1u];
            if (bp0_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
            if (bp0_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_1, g8, k01_2, k23_2, k01_3, k23_3, lane_id, pol_ef);
        }
        __syncthreads();

        // st == 1 (4-bit lossless LSB-stamping -> 0 k* regs, 0 spills, 0 k-leakage!)
        {
            const uint2 af0 = s_a_flat[(w_l << 8) | 128u | lane_id], af1 = s_a_flat[(w_l << 8) | 160u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 192u | lane_id], af3 = s_a_flat[(w_l << 8) | 224u | lane_id];
            const uint32_t e_init = (((hn_e << 3) | g) << 16) | (w_e << 12) | (x_mid << 4);
            const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint32_t sdp_off = s_mid_st1_base;
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, cw = cur.w;
                c0 = __byte_perm(cur.x, cur.x, 0x1010u); c1 = __byte_perm(cur.x, cur.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = d0 & STAMP_MASK; b23_0 = d1 & STAMP_MASK;
                c0 = __byte_perm(cur.y, cur.y, 0x1010u); c1 = __byte_perm(cur.y, cur.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = d0 & STAMP_MASK; b23_1 = d1 & STAMP_MASK;
                c0 = __byte_perm(cur.z, cur.z, 0x1010u); c1 = __byte_perm(cur.z, cur.z, 0x3232u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 2048u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = d0 & STAMP_MASK; b23_2 = d1 & STAMP_MASK;
                c0 = __byte_perm(cw, cw, 0x1010u); c1 = __byte_perm(cw, cw, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = d0 & STAMP_MASK; b23_3 = d1 & STAMP_MASK;
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, cw = cur.w;
                c0 = __byte_perm(cur.x, cur.x, 0x1010u); c1 = __byte_perm(cur.x, cur.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(cur.y, cur.y, 0x1010u); c1 = __byte_perm(cur.y, cur.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(cur.z, cur.z, 0x1010u); c1 = __byte_perm(cur.z, cur.z, 0x3232u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 2048u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, ks, STAMP_MASK));
                c0 = __byte_perm(cw, cw, 0x1010u); c1 = __byte_perm(cw, cw, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, ks, STAMP_MASK)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, ks, STAMP_MASK));
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(cur.x, cur.x, 0x1010u); c1 = __byte_perm(cur.x, cur.x, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, 0x000F000Fu, STAMP_MASK)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, 0x000F000Fu, STAMP_MASK));
                c0 = __byte_perm(cur.y, cur.y, 0x1010u); c1 = __byte_perm(cur.y, cur.y, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, 0x000F000Fu, STAMP_MASK)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, 0x000F000Fu, STAMP_MASK));
                c0 = __byte_perm(cur.z, cur.z, 0x1010u); c1 = __byte_perm(cur.z, cur.z, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, 0x000F000Fu, STAMP_MASK)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, 0x000F000Fu, STAMP_MASK));
                c0 = __byte_perm(cur.w, cur.w, 0x1010u); c1 = __byte_perm(cur.w, cur.w, 0x3232u); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, 0x000F000Fu, STAMP_MASK)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, 0x000F000Fu, STAMP_MASK));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            const uint32_t u0 = (hn_e << 3) | n0, u1 = (hn_e << 3) | n1;
            const uint32_t st0 = (u0 << 12) | (w_e << 8) | x_mid;
            const uint32_t st1 = (u1 << 12) | (w_e << 8) | x_mid;
            st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], h2u4_pos_to_e2m6<4>(h0), pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], h2u4_pos_to_e2m6<4>(h1), pol_el);
            mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
            mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            const uint32_t g8 = (((w_e << 8) | x_mid) << 1) | hn_e;
            uint8_t* const bp1_0 = s_bp_sp[1][sl0];
            uint8_t* const bp1_1 = s_bp_sp[1][sl0 | 1u];
            if (bp1_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_0, g8, b01_0, b23_0, b01_1, b23_1, lane_id, pol_ef);
            if (bp1_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_1, g8, b01_2, b23_2, b01_3, b23_3, lane_id, pol_ef);
        }
        __syncthreads();
    }
    flush_mq_w(cur_w);
}
