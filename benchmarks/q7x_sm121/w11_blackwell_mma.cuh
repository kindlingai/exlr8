#pragma once
// ============================================================================
// w11_blackwell_mma.cuh — Wave 11 Blackwell sm_121a Zero-LUT 6-Insn OTF
//                         Scaled-13b QMMA.16816.F16.E4M3.E4M3 DP Sweep Engine
// ============================================================================
// Drop-in #include inside q7x_hotswap_v18.cu (right after #include "v18_qmma_trackA.cuh"
// and right before k_pair_fwd_g_w).
//
// BREAKTHROUGH ARCHITECTURE (ZERO GLOBAL LUT, 0 MiB L2 CONTENTION, >FP16 PRECISION):
//   1. ZERO Global LUT (0 MiB L2, 0 LDG.E.CONSTANT):
//        Eliminates V18.0 Track A's 4 MiB / 8 MiB LUT L2 thrash completely while
//        replacing V16.2's 17-instruction 2-SHFL HMMA.1688 OTF generator with a
//        6-instruction ZERO-SHFL software-pipelined 1-coordinate OTF generator:
//          IADD3 + IADD3.X + LOP3 + POPC + LEA + LDS(s_w11_b0[7])
//        Every lane t_in = j in {0,1,2,3} computes ONLY coordinate c_j = a_j - 3
//        and fetches a 32-bit word from a 28-byte (7-entry, mathematically
//        0-bank-conflict) SMEM table:
//          s_w11_b0[a] = [e4(c), e4(c/8), e4(c/64), e4(c^2)]
//        All 28/28 bytes are 100.000% NORMAL, BIT-EXACT FP8 E4M3 (0 subnormals).
//   2. 13-Bit Scaled Precision (> IEEE-FP16, 0 subnormal loss on Kimi `down`!):
//        A-fragment packs [e4(x0), e4(8*r1), e4(64*r2), 1.0_e4] for v = -2*q_j:
//          dot = sum_{j=0..3} (c_j^2 + (x0_j + x1_j/8 + x2_j/64)*c_j)
//        Exact FP16 shift (-shift_m) is factored OUT of the inner k-loop (exact
//        post-loop HADD2 on st==0, pre-shifted s_mid on st==1/2 for B=3) — ZERO
//        E4M3 shift truncation, ZERO 380.0 clamping, ZERO -0.0625 fudge factor!
//   3. 8-Cycle QMMA.16816 Throughput (2x lower TC floor than QMMA.16832/IMMA/OMMA)
//      + Full Multi-Tile Pipelining (0 NOPs, 0 serialized 28-cycle HMMA stalls!):
//        - B=3 3-Step (64 KiB in-place SMEM + Wave-6 M-split) & 2-Step fallback:
//            st==0: 4-wide pipelined QMMA.16816 + exact FP16 argmin + post-loop shift
//            st==1/2: 4-wide pipelined QMMA.16816 + lossless +0.5 3-bit stamp (0xFFF8)
//        - B=4 2-Step (64 KiB Zero-PRMT pre-splatted s_mid reusing existing 64 KiB!):
//            st==0: 4-wide pipelined QMMA.16816 + exact FP16 argmin + pre-splat store
//            st==1: 4-wide pipelined QMMA.16816 + ZERO PRMTs (2x LDS.128 direct to C!)
//                   + exact FP16 argmin (W11_B4_ST1_STAMP=0 default; =1 optional 4b stamp)
//        - B=5 2-Step (96 KiB s_mid, 0 extra static SMEM, 0 spills fixing V18.0's 20!):
//            st==0 & st==1: 3-wide pipelined QMMA.16816 + exact FP16 argmin
//   4. 100% V18.0 DP/BP Layout Compatibility & Exact 39/39 STB_GLOBAL ABI:
//        Independent per-width compile-time switches for clean silicon A/B:
//          - W11_MMA_B3 (default 1)
//          - W11_MMA_B4 (default 1)
//          - W11_MMA_B5 (default 1)
//          - W11_B4_ST1_STAMP (default 0: exact FP16 argmin; 1: +0.5 4-bit stamp)
//          - W11_B4_ZERO_PRMT (default 1: 64 KiB zero-PRMT s_mid; requires 64 KiB SMEM_B4)
//          - W11_B5_ST1_STAMP (default 0: exact FP16 argmin; 1: +0.5 5-bit stamp)
// ============================================================================

#ifndef W11_MMA_B3
#define W11_MMA_B3 1
#endif

#ifndef W11_MMA_B4
#define W11_MMA_B4 1
#endif

#ifndef W11_MMA_B5
#define W11_MMA_B5 1
#endif

#ifndef W11_B4_ST1_STAMP
#define W11_B4_ST1_STAMP 0
#endif

#ifndef W11_B4_ZERO_PRMT
#define W11_B4_ZERO_PRMT 1
#endif

#ifndef W11_B5_ST1_STAMP
#define W11_B5_ST1_STAMP 0
#endif

// ============================================================================
// Section 1: Low-Level sm_121a PTX Primitives & 28-Byte 0-Conflict Table
// ============================================================================

// Exact 28-byte SMEM table: a in 0..6 -> c = a - 3 in {-3,-2,-1,0,+1,+2,+3}
//   byte 0 = e4(c), byte 1 = e4(c/8), byte 2 = e4(c/64), byte 3 = e4(c^2)
//   Verified 28/28 bit-exact, 0 subnormals, mathematically 0 bank conflicts!
__device__ __forceinline__ void w11_init_smem_b0_table(uint32_t* s_b0_e4, uint32_t tid) {
    if (tid < 7u) {
        static constexpr uint32_t tbl[7] = {
            0x5194ACC4u, // a=0, c=-3: [-3.0, -0.375, -0.046875, 9.0]
            0x4890A8C0u, // a=1, c=-2: [-2.0, -0.250, -0.031250, 4.0]
            0x3888A0B8u, // a=2, c=-1: [-1.0, -0.125, -0.015625, 1.0]
            0x00000000u, // a=3, c= 0: [ 0.0,  0.000,  0.000000, 0.0]
            0x38082038u, // a=4, c=+1: [+1.0, +0.125, +0.015625, 1.0]
            0x48102840u, // a=5, c=+2: [+2.0, +0.250, +0.031250, 4.0]
            0x51142C44u, // a=6, c=+3: [+3.0, +0.375, +0.046875, 9.0]
        };
        s_b0_e4[tid] = tbl[tid];
    }
}

__device__ __forceinline__ void w11_qmma_16816(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t b0,
    uint32_t c01, uint32_t c23)
{
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%5, %6};\n"
        : "=r"(d01), "=r"(d23)
        : "r"(a0), "r"(a1), "r"(b0), "r"(c01), "r"(c23));
}

__device__ __forceinline__ uint32_t w11_h2_min(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t w11_h2_add(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t w11_lop3_stamp(uint32_t d, uint32_t ks, uint32_t mask_keep) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(d), "r"(mask_keep), "r"(ks));
    return r;
}

__device__ __forceinline__ void w11_h2_argmin(
    uint32_t cand, uint32_t& best, uint32_t& bk, uint32_t k_splat)
{
    uint32_t m;
    asm("set.lt.u32.f16x2 %0, %1, %2;\n" : "=r"(m) : "r"(cand), "r"(best));
    asm("min.f16x2 %0, %1, %2;\n"        : "=r"(best) : "r"(best), "r"(cand));
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;\n" : "=r"(bk) : "r"(m), "r"(k_splat), "r"(bk));
}

__device__ __forceinline__ uint16_t w11_cvt_f16x2_e4m3x2(uint32_t h2) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(h2));
    return out;
}

__device__ __forceinline__ uint32_t w11_cvt_e4m3x2_f16x2(uint16_t e2) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(e2));
    return out;
}

__device__ __forceinline__ float w11_e4_round(float v) {
    const uint32_t h = (uint32_t)__half_as_ushort(__float2half_rn(v));
    const uint16_t e = w11_cvt_f16x2_e4m3x2(h);
    return __half2float(__ushort_as_half((uint16_t)(w11_cvt_e4m3x2_f16x2(e) & 0xFFFFu)));
}

__device__ __forceinline__ uint32_t w11_pack_h2_f(float lo, float hi) {
    return (uint32_t)__half_as_ushort(__float2half_rn(lo))
         | ((uint32_t)__half_as_ushort(__float2half_rn(hi)) << 16);
}

__device__ __forceinline__ uint2 w11_ld_dp_na_u64(const uint2* p) {
    uint2 v;
    asm("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
        : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t w11_ld_dp_na_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.L1::no_allocate.u32 %0, [%1];"
        : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t w11_lds_u32(uint32_t off) {
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(off));
    return v;
}

__device__ __forceinline__ uint2 w11_lds_u64(uint32_t off) {
    uint2 v;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(off));
    return v;
}

__device__ __forceinline__ uint8_t* w11_lds_ptr(uint32_t off) {
    uint64_t v;
    asm("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(off));
    return reinterpret_cast<uint8_t*>(v);
}

__device__ __forceinline__ void w11_sts_u128(uint32_t off, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(off), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void w11_atom_min_u32(uint32_t off, uint32_t v) {
    asm volatile("red.shared.min.u32 [%0], %1;" :: "r"(off), "r"(v) : "memory");
}

// ============================================================================
// Section 2: Zero-LUT 6-Insn Software-Pipelined OTF Helpers
// ============================================================================

template <uint32_t STEP_E>
__device__ __forceinline__ void w11_otf_delta(uint32_t t_in, uint32_t& d_lo, uint32_t& d_hi) {
    constexpr uint64_t D0 = ((uint64_t)STEP_E << 12) * 0x13755EC1ull;
    constexpr uint64_t D1 = ((uint64_t)STEP_E << 12) * 0xF8D9B559ull;
    d_lo = (t_in < 2u) ? (uint32_t)(D0 & 0xFFFFFFFFull) : (uint32_t)(D1 & 0xFFFFFFFFull);
    d_hi = (t_in < 2u) ? (uint32_t)(D0 >> 32)           : (uint32_t)(D1 >> 32);
}

__device__ __forceinline__ uint32_t w11_otf_init_b0(
    uint32_t e_init, uint32_t m_otf, uint32_t mask_otf, uint32_t s_b0_off,
    uint32_t& lo, uint32_t& hi)
{
    const uint64_t p0 = (uint64_t)(e_init << 12) * (uint64_t)m_otf;
    lo = (uint32_t)p0;
    hi = (uint32_t)(p0 >> 32);
    const uint32_t a = (uint32_t)__popc(hi & mask_otf);
    return w11_lds_u32(s_b0_off + (a << 2));
}

// Advance (lo, hi) by (d_lo, d_hi) and prefetch next b0 in 6 instructions (0 SHFL, 0 LDG!)
__device__ __forceinline__ uint32_t w11_otf_step_b0(
    uint32_t& lo, uint32_t& hi, uint32_t d_lo, uint32_t d_hi,
    uint32_t mask_otf, uint32_t s_b0_off)
{
    asm("add.cc.u32 %0, %0, %2;\n\taddc.u32 %1, %1, %3;\n"
        : "+r"(lo), "+r"(hi) : "r"(d_lo), "r"(d_hi));
    const uint32_t a = (uint32_t)__popc(hi & mask_otf);
    return w11_lds_u32(s_b0_off + (a << 2));
}

// ============================================================================
// Section 3: 13-Bit Scaled E4M3 A-Fragment & Exact FP16 Shift Builders
// ============================================================================

// Packs ONE 32-bit scaled E4M3 word for coordinate q_j: [e4(x0), e4(8*r1), e4(64*r2), 1.0_e4]
__device__ __forceinline__ uint32_t w11_build_coord_e4(float q_j) {
    const float v  = -2.0f * q_j;
    const float x0 = w11_e4_round(v);
    const float r1 = v - x0;
    const float x1 = w11_e4_round(r1 * 8.0f);
    const float r2 = r1 - x1 * 0.125f;
    const float x2 = w11_e4_round(r2 * 64.0f);
    const uint32_t h01 = (uint32_t)__half_as_ushort(__float2half_rn(x0))
                       | ((uint32_t)__half_as_ushort(__float2half_rn(x1)) << 16);
    const uint32_t h23 = (uint32_t)__half_as_ushort(__float2half_rn(x2))
                       | (0x3C00u << 16); // +1.0h -> 0x38 (1.0_e4)
    return (uint32_t)w11_cvt_f16x2_e4m3x2(h01)
         | ((uint32_t)w11_cvt_f16x2_e4m3x2(h23) << 16);
}

// Builds ONE uint2 m16n8k16 A-fragment pair (rows g, g+8; coord j = t_in) for 16 tiles.
__device__ __forceinline__ uint2 w11_build_a_scaled_e4(
    const float4* __restrict__ X_quads,
    uint32_t tile_base16,
    uint32_t n_tiles,
    uint32_t q_idx,
    uint32_t l_id,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    const uint32_t g    = l_id >> 2;
    const uint32_t t_in = l_id & 3u;
    const uint32_t m0_i = tile_base16 + g;
    const uint32_t m1_i = tile_base16 + g + 8u;
    const uint32_t q0_e = (tile_cuts != nullptr && m0_i < n_tiles)
                        ? ((q_idx + (uint32_t)ld_cg_u8(&tile_cuts[m0_i])) & 63u) : q_idx;
    const uint32_t q1_e = (tile_cuts != nullptr && m1_i < n_tiles)
                        ? ((q_idx + (uint32_t)ld_cg_u8(&tile_cuts[m1_i])) & 63u) : q_idx;
    const float4 q0 = (m0_i < n_tiles)
        ? ld_cg_f4(&X_quads[(size_t)m0_i * 64u + q0_e]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 q1 = (m1_i < n_tiles)
        ? ld_cg_f4(&X_quads[(size_t)m1_i * 64u + q1_e]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float q0_j = (t_in == 0u) ? q0.x : ((t_in == 1u) ? q0.y : ((t_in == 2u) ? q0.z : q0.w));
    const float q1_j = (t_in == 0u) ? q1.x : ((t_in == 1u) ? q1.y : ((t_in == 2u) ? q1.z : q1.w));
    return make_uint2(w11_build_coord_e4(q0_j), w11_build_coord_e4(q1_j));
}

__device__ __forceinline__ float w11_load_quad_lb(
    const float4* __restrict__ X_quads,
    uint32_t m_i,
    uint32_t n_tiles,
    uint32_t q_idx,
    const uint8_t* __restrict__ tile_cuts)
{
    if (m_i >= n_tiles) return 0.0f;
    const uint32_t qe = (tile_cuts != nullptr)
        ? ((q_idx + (uint32_t)ld_cg_u8(&tile_cuts[m_i])) & 63u) : q_idx;
    const float4 q = ld_cg_f4(&X_quads[(size_t)m_i * 64u + qe]);
    const float qn2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    return v13_quad_lb(q) - qn2; // <= 0
}

template <int B>
__device__ __forceinline__ float w11_load_pm(
    const uint32_t* __restrict__ mq_in,
    uint32_t m_i,
    uint32_t mq_i,
    uint32_t n_tiles,
    int t_rel)
{
    if (t_rel <= 0 || m_i >= n_tiles) return 0.0f;
    constexpr uint32_t BIAS_U16 = v13_e2m6_bias_u16<B>();
    constexpr float    BIAS_F   = v13_e2m6_bias_f<B>();
    const uint32_t mq = ld_cg_u32(&mq_in[mq_i]);
    if (mq >= 255u) return 0.0f;
    return __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (mq << 4)))) - BIAS_F;
}

// Build exact FP16 shift pairs for B=3 3-Step (run by 32 idle threads in parallel with s_a_3s!)
//   s_sh_3s[0..31]  = -(BIAS_F + pm + L_0) - L_1 + 0.5078125f  (added after st==0 -> pre-shifts st==1!)
//   s_sh_3s[32..63] = -L_2 + 0.00390625f                        (added after st==1 -> pre-shifts st==2!)
__device__ __forceinline__ void w11_build_b3_3s_shifts(
    uint32_t* __restrict__ s_sh_3s,
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tb64,
    uint32_t n_tiles,
    uint32_t q0_idx, uint32_t q1_idx, uint32_t q2_idx,
    int t_rel,
    uint32_t pair_idx, // 0..31 = (sub_m << 3) | g
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr float BIAS_F = v13_e2m6_bias_f<3>();
    const uint32_t sub_m = pair_idx >> 3;
    const uint32_t g     = pair_idx & 7u;
    const uint32_t m0    = tb64 + (sub_m << 4) + g;
    const uint32_t m1    = m0 + 8u;
    const uint32_t mq0   = (sub_m << 4) + g;
    const uint32_t mq1   = mq0 + 8u;
    const float pm0 = w11_load_pm<3>(mq_in, m0, mq0, n_tiles, t_rel);
    const float pm1 = w11_load_pm<3>(mq_in, m1, mq1, n_tiles, t_rel);
    const float l0_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q0_idx, tile_cuts);
    const float l0_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q0_idx, tile_cuts);
    const float l1_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q1_idx, tile_cuts);
    const float l1_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q1_idx, tile_cuts);
    const float l2_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q2_idx, tile_cuts);
    const float l2_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q2_idx, tile_cuts);
    s_sh_3s[pair_idx]       = w11_pack_h2_f(-(BIAS_F + pm0 + l0_0) - l1_0 + 0.5078125f,
                                            -(BIAS_F + pm1 + l0_1) - l1_1 + 0.5078125f);
    s_sh_3s[32u | pair_idx] = w11_pack_h2_f(-l2_0 + 0.00390625f,
                                            -l2_1 + 0.00390625f);
}

// Build exact FP16 shift pairs for B=3 2-Step fallback (32 threads -> 32 uint32_t in s_sh_2s[0..31])
__device__ __forceinline__ void w11_build_b3_2s_shifts(
    uint32_t* __restrict__ s_sh_2s,
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tb64,
    uint32_t n_tiles,
    uint32_t q0_idx, uint32_t q1_idx,
    int t_rel,
    uint32_t pair_idx, // 0..31
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr float BIAS_F = v13_e2m6_bias_f<3>();
    const uint32_t sub_m = pair_idx >> 3;
    const uint32_t g     = pair_idx & 7u;
    const uint32_t m0    = tb64 + (sub_m << 4) + g;
    const uint32_t m1    = m0 + 8u;
    const uint32_t mq0   = (sub_m << 4) + g;
    const uint32_t mq1   = mq0 + 8u;
    const float pm0  = w11_load_pm<3>(mq_in, m0, mq0, n_tiles, t_rel);
    const float pm1  = w11_load_pm<3>(mq_in, m1, mq1, n_tiles, t_rel);
    const float l0_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q0_idx, tile_cuts);
    const float l0_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q0_idx, tile_cuts);
    const float l1_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q1_idx, tile_cuts);
    const float l1_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q1_idx, tile_cuts);
    s_sh_2s[pair_idx] = w11_pack_h2_f(-(BIAS_F + pm0 + l0_0) - l1_0 + 0.5078125f,
                                      -(BIAS_F + pm1 + l0_1) - l1_1 + 0.5078125f);
}

// Build exact FP16 shift pairs for 2-Step B=4 or B=5
//   When ST1_STAMP == false: sh0 = -(BIAS_F + pm + L_0) [clean s_mid >= 0], sh1 = -L_1 [clean out >= 0]
//   When ST1_STAMP == true : sh0 = -(BIAS_F + pm + L_0) - L_1 + 0.5078125f [pre-shifted s_mid], sh1 = 0
template <int B, bool ST1_STAMP>
__device__ __forceinline__ void w11_build_2s_shifts_pair(
    uint32_t* __restrict__ s_sh_out,
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tile_base,
    uint32_t mq_base,
    uint32_t n_tiles,
    uint32_t q0_idx, uint32_t q1_idx,
    int t_rel,
    uint32_t st_idx,   // 0 or 1
    uint32_t out_slot, // destination index inside s_sh_out
    uint32_t sub_m, uint32_t g,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr float BIAS_F = v13_e2m6_bias_f<B>();
    const uint32_t m0  = tile_base + (sub_m << 4) + g;
    const uint32_t m1  = m0 + 8u;
    const uint32_t mq0 = mq_base + (sub_m << 4) + g;
    const uint32_t mq1 = mq0 + 8u;
    if constexpr (ST1_STAMP) {
        if (st_idx == 0u) {
            const float pm0  = w11_load_pm<B>(mq_in, m0, mq0, n_tiles, t_rel);
            const float pm1  = w11_load_pm<B>(mq_in, m1, mq1, n_tiles, t_rel);
            const float l0_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q0_idx, tile_cuts);
            const float l0_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q0_idx, tile_cuts);
            const float l1_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q1_idx, tile_cuts);
            const float l1_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q1_idx, tile_cuts);
            s_sh_out[out_slot] = w11_pack_h2_f(-(BIAS_F + pm0 + l0_0) - l1_0 + 0.5078125f,
                                               -(BIAS_F + pm1 + l0_1) - l1_1 + 0.5078125f);
        } else {
            s_sh_out[out_slot] = 0u;
        }
    } else {
        if (st_idx == 0u) {
            const float pm0  = w11_load_pm<B>(mq_in, m0, mq0, n_tiles, t_rel);
            const float pm1  = w11_load_pm<B>(mq_in, m1, mq1, n_tiles, t_rel);
            const float l0_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q0_idx, tile_cuts);
            const float l0_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q0_idx, tile_cuts);
            s_sh_out[out_slot] = w11_pack_h2_f(-(BIAS_F + pm0 + l0_0), -(BIAS_F + pm1 + l0_1));
        } else {
            const float l1_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q1_idx, tile_cuts);
            const float l1_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q1_idx, tile_cuts);
            s_sh_out[out_slot] = w11_pack_h2_f(-l1_0, -l1_1);
        }
    }
}

// ============================================================================
// Section 4A: W11 B=3 3-Step In-Place 64 KiB Zero-LUT Scaled-13b QMMA.16816
//             (Peer Stage Split: st0, st12, w6 -> <=56 regs, 0 spills, 0 NOPs!)
//   - 0 MiB global LUT (replaces V18.0's 4 MiB g_q7x_lut_e4!)
//   - st==0: staggered 4-wide QMMA.16816 + exact FP16 argmin + post-loop shift
//   - st==1/2: 4-wide pipelined QMMA.16816 + lossless +0.5 3-bit stamp (0xFFF8)
//   - Wave-6 M-split (x=240..255 across 32 CTAs), 0 spills, <=64 regs!
// ============================================================================

__device__ __noinline__ void w11_b3_qmma_fwd_3s_st0(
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
    w11_otf_delta<1u << 17>(t_in, D_LO, D_HI);
    constexpr size_t   DP_STEP = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();

    const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));

    const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
    const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_p = dp_in + (size_t)s0_b * 8u + g;
    uint2 dp = w11_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dp = w11_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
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
        w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0),
        w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1),
        w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410), sh2),
        w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410), sh3)));
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n1, g) << 4), make_uint4(
        w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0),
        w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1),
        w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632), sh2),
        w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632), sh3)));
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

__device__ __noinline__ void w11_b3_qmma_fwd_3s_st12(
    uint2* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_off,
    uint32_t pk1_bt1,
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
    w11_otf_delta<1u << 17>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    // st == 1 (IN-PLACE!): 4-wide pipelined QMMA.16816 + lossless +0.5 3-bit stamp!
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((128u | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((160u | lane_id) << 3));
        const uint2 af2 = w11_lds_u64(s_a_off + ((192u | lane_id) << 3));
        const uint2 af3 = w11_lds_u64(s_a_off + ((224u | lane_id) << 3));
        const uint32_t c_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t d0_w   = w_lo2_s1 | sub;
            const uint32_t d_base = (c_w << 14) | (x_lo << 6) | (d0_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            const uint32_t s_cd = s_mid_base + (((c_w << 6) | (d0_w << 3)) << 4);
            const uint32_t gd0  = g ^ d0_w;
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(s_cd + (gd0 << 4)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t bi = 0u; bi < 7u; ++bi) {
                const uint32_t ks  = bi | (bi << 16);
                const uint32_t nxt = bi + 1u;
                const uint32_t cb0 = b0;
                const uint32_t dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(s_cd + (nxt << 13) + ((gd0 ^ nxt) << 4)));
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(dpz, dpz, 0x1010), __byte_perm(dpz, dpz, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(dpw, dpw, 0x1010), __byte_perm(dpw, dpw, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.z, dp.z, 0x1010), __byte_perm(dp.z, dp.z, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.w, dp.w, 0x1010), __byte_perm(dp.w, dp.w, 0x3232));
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
            const uint32_t cd_lo = (c_w << 3) | d0_w;
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n0 << 6) | cd_lo, g) << 4), make_uint4(
                w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u, sh0),
                w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u, sh1),
                w11_h2_add((__byte_perm(b01_2, b23_2, 0x5410) & M_KEEP3) | 0x00040004u, sh2),
                w11_h2_add((__byte_perm(b01_3, b23_3, 0x5410) & M_KEEP3) | 0x00040004u, sh3)));
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n1 << 6) | cd_lo, g) << 4), make_uint4(
                w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u, sh0),
                w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u, sh1),
                w11_h2_add((__byte_perm(b01_2, b23_2, 0x7632) & M_KEEP3) | 0x00040004u, sh2),
                w11_h2_add((__byte_perm(b01_3, b23_3, 0x7632) & M_KEEP3) | 0x00040004u, sh3)));
            uint8_t* const sp0 = w11_lds_ptr(s_bp_off + 16u);
            if (sp0 != nullptr) {
                const uint32_t g8  = d_base >> 3;
                const uint64_t pef = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 24u);
                if (sp1 != nullptr) {
                    if (pk1_bt1 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                    else               flush_bp_v13_planar_tail_n8<3>(sp1, pk1_bt1 & 0xFFFFu, g8, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                }
            }
        }
    }
    __syncthreads();

    // st == 2: constant +1024 B stride, 4-wide pipelined QMMA.16816 + lossless +0.5 3-bit stamp!
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    {
        const uint2 af0 = w11_lds_u64(s_a_off + ((256u | lane_id) << 3));
        const uint2 af1 = w11_lds_u64(s_a_off + ((288u | lane_id) << 3));
        const uint2 af2 = w11_lds_u64(s_a_off + ((320u | lane_id) << 3));
        const uint2 af3 = w11_lds_u64(s_a_off + ((352u | lane_id) << 3));
        const uint32_t d0_w = w_hi3;
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t d1_w   = w_lo2_s1 | sub;
            const uint32_t d_base = (x_lo << 9) | (d0_w << 6) | (d1_w << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s((d1_w << 6) | d0_w, g) << 4);
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0;
                const uint32_t dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(dpz, dpz, 0x1010), __byte_perm(dpz, dpz, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(dpw, dpw, 0x1010), __byte_perm(dpw, dpw, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.z, dp.z, 0x1010), __byte_perm(dp.z, dp.z, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.w, dp.w, 0x1010), __byte_perm(dp.w, dp.w, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            mh0 = w11_h2_min(mh0, w11_h2_min(h0.x, h1.x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0.y, h1.y));
            mh2 = w11_h2_min(mh2, w11_h2_min(h0.z, h1.z)); mh3 = w11_h2_min(mh3, w11_h2_min(h0.w, h1.w));
            const uint64_t pel = v13_l2_policy_evict_last();
            st_dp_na_el_u64(&dp_out[(size_t)(d_base | n0) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
            st_dp_na_el_u64(&dp_out[(size_t)(d_base | n1) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
            uint8_t* const sp0 = w11_lds_ptr(s_bp_off + 32u);
            if (sp0 != nullptr) {
                const uint32_t g8  = d_base >> 3;
                const uint64_t pef = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 40u);
                if (sp1 != nullptr) {
                    if (pk1_bt1 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                    else               flush_bp_v13_planar_tail_n8<3>(sp1, pk1_bt1 & 0xFFFFu, g8, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                }
            }
        }
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = v18_h2u4_halfshift_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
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

__device__ __noinline__ void w11_b3_qmma_fwd_3s_w6(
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
    w11_otf_delta<1u << 17>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    const uint32_t full_end = 256u - (256u % gridDim.x);
    const uint32_t x_lo     = full_end + (blockIdx.x >> 1);
    const uint32_t half     = blockIdx.x & 1u;
    const uint32_t a_half   = half << 6;
    const uint32_t sh_half  = half << 4;
    const uint32_t* dp_in_u32  = reinterpret_cast<const uint32_t*>(dp_in);
    uint32_t*       dp_out_u32 = reinterpret_cast<uint32_t*>(dp_out);
    const uint32_t  g2_bit     = (g & 2u) << 2;
    constexpr size_t DP_STEP_U32 = (size_t)(1u << 14) * 16u;

    // st == 0 (2 QMMAs, exact argmin)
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
            uint32_t dpx = w11_ld_dp_na_u32(dp_p); dp_p += DP_STEP_U32;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dw = dpx;
                b0  = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                dpx = w11_ld_dp_na_u32(dp_p); dp_p += DP_STEP_U32;
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(dw,0u,0x4040u)*16u+BH2_3, __byte_perm(dw,0u,0x4141u)*16u+BH2_3);
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(dw,0u,0x4242u)*16u+BH2_3, __byte_perm(dw,0u,0x4343u)*16u+BH2_3);
                w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
                w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
            }
            {
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, __byte_perm(dpx,0u,0x4141u)*16u+BH2_3);
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, __byte_perm(dpx,0u,0x4343u)*16u+BH2_3);
                w11_h2_argmin(d0a, b01_0, k01_0, 0x00070007u); w11_h2_argmin(d1a, b23_0, k23_0, 0x00070007u);
                w11_h2_argmin(d0b, b01_1, k01_1, 0x00070007u); w11_h2_argmin(d1b, b23_1, k23_1, 0x00070007u);
            }
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((sh_half | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((sh_half | 8u | g) << 2));
            const uint32_t sl_base = (b_w << 6) | (c_w << 3);
            const uint32_t o0 = s_mid_base + (swiz_b3_3s_u2(sl_base | n0, g) << 3);
            const uint32_t o1 = s_mid_base + (swiz_b3_3s_u2(sl_base | n1, g) << 3);
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0),
                "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0)),
                "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1)) : "memory");
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1),
                "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0)),
                "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1)) : "memory");
            uint8_t* const sp = w11_lds_ptr(s_bp_off + (half << 3));
            if (sp != nullptr) {
                const uint64_t pef = v13_l2_policy_evict_first();
                if (half == 0u || (pk1_bt1 >> 16)) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pef);
                else                               flush_bp_v13_planar_tail_n8<3>(sp, pk1_bt1 & 0xFFFFu, s0_b, k01_0, k23_0, k01_1, k23_1, g, t_in, pef);
            }
        }
    }
    __syncthreads();

    // st == 1 IN-PLACE (2 QMMAs, 3-bit stamp)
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
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
            }
            __syncwarp();
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((32u | sh_half | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((32u | sh_half | 8u | g) << 2));
            const uint32_t cd_lo = (c_w << 3) | d0_w;
            const uint32_t o0 = s_mid_base + (swiz_b3_3s_u2((n0 << 6) | cd_lo, g) << 3);
            const uint32_t o1 = s_mid_base + (swiz_b3_3s_u2((n1 << 6) | cd_lo, g) << 3);
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0),
                "r"(w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u, sh0)),
                "r"(w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u, sh1)) : "memory");
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1),
                "r"(w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u, sh0)),
                "r"(w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u, sh1)) : "memory");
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

    // st == 2 (2 QMMAs, constant +1024 B stride, 3-bit stamp)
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
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
            }
            const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410), h0y = __byte_perm(b01_1, b23_1, 0x5410);
            const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632), h1y = __byte_perm(b01_1, b23_1, 0x7632);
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

__device__ __forceinline__ void w11_b3_qmma_fwd_3s(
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
        w11_b3_qmma_fwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, pk1_bt1, x_lo << 1);
        w11_b3_qmma_fwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, pk1_bt1, (x_lo << 1) | 1u);
        __syncthreads();
        w11_b3_qmma_fwd_3s_st12(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, pk1_bt1, x_lo);
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        w11_b3_qmma_fwd_3s_w6(dp_in, dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, pk1_bt1);
        __syncthreads();
    }
}

__device__ __noinline__ void w11_b3_qmma_bwd_3s_st0(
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
    w11_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_3 = v13_e2m6_bias_h2<3>();

    const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));

    const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0((g << 17) | s_base, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_p = dp_in + (size_t)s_base * 8u + g;
    uint2 dp = w11_ld_dp_na_u64(dp_p); dp_p += 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dp = w11_ld_dp_na_u64(dp_p); dp_p += 8u;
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
        w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0),
        w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1),
        w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410), sh2),
        w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410), sh3)));
    w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n1, g) << 4), make_uint4(
        w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0),
        w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1),
        w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632), sh2),
        w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632), sh3)));
    const uint32_t g8  = (x_mid << 6) | (d0_w << 3) | d1_w;
    const uint64_t pef = v13_l2_policy_evict_first();
    uint8_t* const sp0 = w11_lds_ptr(s_bp_off);
    uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 8u);
    if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef);
    if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pef);
}

template <bool IS_LAST = false>
__device__ __noinline__ void w11_b3_qmma_bwd_3s_st12(
    uint2* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_off,
    uint32_t x_mid,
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
    w11_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    // st == 1 IN-PLACE (4-wide pipelined + 3-bit stamp)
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
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(cz, cz, 0x1010), __byte_perm(cz, cz, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(cw, cw, 0x1010), __byte_perm(cw, cw, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010), __byte_perm(cur.z, cur.z, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010), __byte_perm(cur.w, cur.w, 0x3232));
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
                w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u, sh0),
                w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u, sh1),
                w11_h2_add((__byte_perm(b01_2, b23_2, 0x5410) & M_KEEP3) | 0x00040004u, sh2),
                w11_h2_add((__byte_perm(b01_3, b23_3, 0x5410) & M_KEEP3) | 0x00040004u, sh3)));
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n1 << 6) | dc_lo, g) << 4), make_uint4(
                w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u, sh0),
                w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u, sh1),
                w11_h2_add((__byte_perm(b01_2, b23_2, 0x7632) & M_KEEP3) | 0x00040004u, sh2),
                w11_h2_add((__byte_perm(b01_3, b23_3, 0x7632) & M_KEEP3) | 0x00040004u, sh3)));
            const uint32_t g8  = (c_w << 11) | (x_mid << 3) | d0_w;
            const uint64_t pef = v13_l2_policy_evict_first();
            uint8_t* const sp0 = w11_lds_ptr(s_bp_off + 16u);
            uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 24u);
            if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
        }
    }
    __syncthreads();

    // st == 2 (4-wide pipelined + 3-bit stamp + fused IS_LAST!)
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
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(cz, cz, 0x1010), __byte_perm(cz, cz, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(cw, cw, 0x1010), __byte_perm(cw, cw, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010), __byte_perm(cur.z, cur.z, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010), __byte_perm(cur.w, cur.w, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t g8  = (b_w << 11) | (c_w << 8) | x_mid;
            const uint32_t st0 = (n0 << 14) | g8;
            const uint32_t st1 = (n1 << 14) | g8;
            const uint64_t pel = v13_l2_policy_evict_last();
            if constexpr (IS_LAST) {
                const uint2 dpf0 = w11_ld_dp_na_u64(&dp_f_in[(size_t)st0 * 8u + g]);
                const uint2 dpf1 = w11_ld_dp_na_u64(&dp_f_in[(size_t)st1 * 8u + g]);
                uint4 t0, t1;
                st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h0, dpf0, t0), pel);
                st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h1, dpf1, t1), pel);
                mh0 = w11_h2_min(mh0, w11_h2_min(t0.x, t1.x)); mh1 = w11_h2_min(mh1, w11_h2_min(t0.y, t1.y));
                mh2 = w11_h2_min(mh2, w11_h2_min(t0.z, t1.z)); mh3 = w11_h2_min(mh3, w11_h2_min(t0.w, t1.w));
            } else {
                st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
                st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
                mh0 = w11_h2_min(mh0, w11_h2_min(h0.x, h1.x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0.y, h1.y));
                mh2 = w11_h2_min(mh2, w11_h2_min(h0.z, h1.z)); mh3 = w11_h2_min(mh3, w11_h2_min(h0.w, h1.w));
            }
            const uint64_t pef = v13_l2_policy_evict_first();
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
        const uint2 em = IS_LAST ? v16_tot2b_h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3))
                                 : v18_h2u4_halfshift_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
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
__device__ __noinline__ void w11_b3_qmma_bwd_3s_w6(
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
    w11_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    const uint32_t full_end = 256u - (256u % gridDim.x);
    const uint32_t x_mid    = full_end + (blockIdx.x >> 1);
    const uint32_t half     = blockIdx.x & 1u;
    const uint32_t a_half   = half << 6;
    const uint32_t sh_half  = half << 4;
    const uint32_t* dp_in_u32  = reinterpret_cast<const uint32_t*>(dp_in);
    const uint32_t* dp_f_u32   = reinterpret_cast<const uint32_t*>(dp_f_in);
    uint32_t*       dp_out_u32 = reinterpret_cast<uint32_t*>(dp_out);
    const uint32_t  g2_bit     = (g & 2u) << 2;

    // st == 0 (2 QMMAs, exact argmin)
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
            uint32_t dpx = w11_ld_dp_na_u32(dp_p); dp_p += 16u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dw = dpx;
                b0  = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                dpx = w11_ld_dp_na_u32(dp_p); dp_p += 16u;
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(dw,0u,0x4040u)*16u+BH2_3, __byte_perm(dw,0u,0x4141u)*16u+BH2_3);
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(dw,0u,0x4242u)*16u+BH2_3, __byte_perm(dw,0u,0x4343u)*16u+BH2_3);
                w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
                w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
            }
            {
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, __byte_perm(dpx,0u,0x4141u)*16u+BH2_3);
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, __byte_perm(dpx,0u,0x4343u)*16u+BH2_3);
                w11_h2_argmin(d0a, b01_0, k01_0, 0x00070007u); w11_h2_argmin(d1a, b23_0, k23_0, 0x00070007u);
                w11_h2_argmin(d0b, b01_1, k01_1, 0x00070007u); w11_h2_argmin(d1b, b23_1, k23_1, 0x00070007u);
            }
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((sh_half | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((sh_half | 8u | g) << 2));
            const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
            const uint32_t o0 = s_mid_base + (swiz_b3_3s_u2(sl_base | n0, g) << 3);
            const uint32_t o1 = s_mid_base + (swiz_b3_3s_u2(sl_base | n1, g) << 3);
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0),
                "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0)),
                "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1)) : "memory");
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1),
                "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0)),
                "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1)) : "memory");
            uint8_t* const sp = w11_lds_ptr(s_bp_off + (half << 3));
            if (sp != nullptr) {
                const uint32_t g8  = (x_mid << 6) | (d0_w << 3) | d1_w;
                const uint64_t pef = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef);
            }
        }
    }
    __syncthreads();

    // st == 1 IN-PLACE (2 QMMAs, 3-bit stamp)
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
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
            }
            __syncwarp();
            const uint32_t sh0 = w11_lds_u32(s_sh_off + ((32u | sh_half | g) << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((32u | sh_half | 8u | g) << 2));
            const uint32_t dc_lo = (d0_w << 3) | c_w;
            const uint32_t o0 = s_mid_base + (swiz_b3_3s_u2((n0 << 6) | dc_lo, g) << 3);
            const uint32_t o1 = s_mid_base + (swiz_b3_3s_u2((n1 << 6) | dc_lo, g) << 3);
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0),
                "r"(w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u, sh0)),
                "r"(w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u, sh1)) : "memory");
            asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1),
                "r"(w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u, sh0)),
                "r"(w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u, sh1)) : "memory");
            uint8_t* const sp = w11_lds_ptr(s_bp_off + ((2u + half) << 3));
            if (sp != nullptr) {
                const uint32_t g8  = (c_w << 11) | (x_mid << 3) | d0_w;
                const uint64_t pef = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            }
        }
    }
    __syncthreads();

    // st == 2 (2 QMMAs, constant +1024 B stride + fused IS_LAST!)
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
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
            }
            const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410), h0y = __byte_perm(b01_1, b23_1, 0x5410);
            const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632), h1y = __byte_perm(b01_1, b23_1, 0x7632);
            const uint32_t g8  = (b_w << 11) | (c_w << 8) | x_mid;
            const uint32_t st0 = (n0 << 14) | g8;
            const uint32_t st1 = (n1 << 14) | g8;
            const size_t idx0  = (size_t)st0 * 16u + (g << 1) + half;
            const size_t idx1  = (size_t)st1 * 16u + (g << 1) + half;
            const uint64_t pel = v13_l2_policy_evict_last();
            if constexpr (IS_LAST) {
                const uint32_t dpf0 = w11_ld_dp_na_u32(&dp_f_u32[idx0]);
                const uint32_t dpf1 = w11_ld_dp_na_u32(&dp_f_u32[idx1]);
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
                const uint64_t pef = v13_l2_policy_evict_first();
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
__device__ __forceinline__ void w11_b3_qmma_bwd_3s(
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
        w11_b3_qmma_bwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, x_mid << 1);
        w11_b3_qmma_bwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, (x_mid << 1) | 1u);
        __syncthreads();
        w11_b3_qmma_bwd_3s_st12<IS_LAST>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, x_mid, dp_f_in);
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        w11_b3_qmma_bwd_3s_w6<IS_LAST>(dp_in, dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, dp_f_in);
        __syncthreads();
    }
}

// ============================================================================
// Section 4B: W11 B=3 2-Step Fallback (4x256 Sub-CTAs, odd-mod-3 steps!)
// ============================================================================

__device__ __noinline__ void w11_b3_qmma_fwd_2s_core(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint32_t s_dyn_off,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_sp_off,
    uint32_t pk1_bt1)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w11_otf_delta<1u << 17>(t_in, D_LO, D_HI);

    const uint32_t x_sub   = __shfl_sync(0xFFFFFFFFu, warp_id >> 3, 0);
    const uint32_t w_idx   = warp_id & 7u;
    const uint32_t sub_bar = x_sub + 1u;
    const uint32_t sub_id  = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_str = gridDim.x << 2;
    const uint32_t s_mid_o = s_dyn_off + (x_sub << 13);
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr size_t   DP_STEP = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    #pragma unroll 1
    for (uint32_t x_lo = sub_id; x_lo < 2048u; x_lo += sub_str) {
        // st == 0 (exact argmin + pre-shift for st==1)
        {
            const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
            const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));
            const uint2 af2 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
            const uint2 af3 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));
            const uint32_t d_base = (w_idx << 14) | (x_lo << 3);
            const uint32_t s0_b   = (w_idx << 11) | x_lo;
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            const uint2* dp_p = dp_in + (size_t)s0_b * 8u + g;
            uint2 dp = w11_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                dp = w11_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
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
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4141u)*16u+BH2_3);
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.x,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4343u)*16u+BH2_3);
                w11_h2_argmin(d0a, b01_0, k01_0, 0x00070007u); w11_h2_argmin(d1a, b23_0, k23_0, 0x00070007u);
                w11_h2_argmin(d0b, b01_1, k01_1, 0x00070007u); w11_h2_argmin(d1b, b23_1, k23_1, 0x00070007u);
                w11_qmma_16816(d0a, d1a, af2.x, af2.y, b0, __byte_perm(dp.y,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4141u)*16u+BH2_3);
                w11_qmma_16816(d0b, d1b, af3.x, af3.y, b0, __byte_perm(dp.y,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4343u)*16u+BH2_3);
                w11_h2_argmin(d0a, b01_2, k01_2, 0x00070007u); w11_h2_argmin(d1a, b23_2, k23_2, 0x00070007u);
                w11_h2_argmin(d0b, b01_3, k01_3, 0x00070007u); w11_h2_argmin(d1b, b23_3, k23_3, 0x00070007u);
            }
            const uint32_t sh0 = w11_lds_u32(s_sh_off + (g << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((8u  | g) << 2));
            const uint32_t sh2 = w11_lds_u32(s_sh_off + ((16u | g) << 2));
            const uint32_t sh3 = w11_lds_u32(s_sh_off + ((24u | g) << 2));
            const uint32_t m_b = w_idx << 3;
            w11_sts_u128(s_mid_o + (swiz_col(m_b + n0, g) << 4), make_uint4(
                w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0),
                w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1),
                w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410), sh2),
                w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410), sh3)));
            w11_sts_u128(s_mid_o + (swiz_col(m_b + n1, g) << 4), make_uint4(
                w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0),
                w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1),
                w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632), sh2),
                w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632), sh3)));
            uint8_t* const sp0_0 = w11_lds_ptr(s_bp_sp_off);
            if (sp0_0 != nullptr) {
                const uint32_t bp_off = (t_in << 3) | g;
                const uint64_t pef    = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_0) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pef);
                uint8_t* const sp0_1 = w11_lds_ptr(s_bp_sp_off + 8u);
                if (sp0_1 != nullptr) {
                    if (pk1_bt1 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_1) + bp_off, s0_b, k01_2, k23_2, k01_3, k23_3, t_in, pef);
                    else               flush_bp_v13_planar_tail_n8<3>(sp0_1, pk1_bt1 & 0xFFFFu, s0_b, k01_2, k23_2, k01_3, k23_3, g, t_in, pef);
                }
            }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");

        // st == 1 (4-wide pipelined + 3-bit stamp)
        {
            const uint2 af0 = w11_lds_u64(s_a_off + ((128u | lane_id) << 3));
            const uint2 af1 = w11_lds_u64(s_a_off + ((160u | lane_id) << 3));
            const uint2 af2 = w11_lds_u64(s_a_off + ((192u | lane_id) << 3));
            const uint2 af3 = w11_lds_u64(s_a_off + ((224u | lane_id) << 3));
            const uint32_t d_base = (x_lo << 6) | (w_idx << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_o + (swiz_col(w_idx, g) << 4);
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(dpz, dpz, 0x1010), __byte_perm(dpz, dpz, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(dpw, dpw, 0x1010), __byte_perm(dpw, dpw, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.z, dp.z, 0x1010), __byte_perm(dp.z, dp.z, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.w, dp.w, 0x1010), __byte_perm(dp.w, dp.w, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            mh0 = w11_h2_min(mh0, w11_h2_min(h0.x, h1.x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0.y, h1.y));
            mh2 = w11_h2_min(mh2, w11_h2_min(h0.z, h1.z)); mh3 = w11_h2_min(mh3, w11_h2_min(h0.w, h1.w));
            const uint64_t pel = v13_l2_policy_evict_last();
            st_dp_na_el_u64(&dp_out[(size_t)(d_base + n0) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
            st_dp_na_el_u64(&dp_out[(size_t)(d_base + n1) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
            uint8_t* const sp1_0 = w11_lds_ptr(s_bp_sp_off + 32u);
            if (sp1_0 != nullptr) {
                const uint32_t bp_off = (t_in << 3) | g;
                const uint64_t pef    = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_0) + bp_off, d_base >> 3, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                uint8_t* const sp1_1 = w11_lds_ptr(s_bp_sp_off + 40u);
                if (sp1_1 != nullptr) {
                    if (pk1_bt1 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_1) + bp_off, d_base >> 3, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                    else               flush_bp_v13_planar_tail_n8<3>(sp1_1, pk1_bt1 & 0xFFFFu, d_base >> 3, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                }
            }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }

    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = v18_h2u4_halfshift_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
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

__device__ __forceinline__ void w11_b3_qmma_fwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_2s,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint8_t* __restrict__ s_bp_pack,
    const uint32_t* __restrict__ s_bp_bt)
{
    w11_b3_qmma_fwd_2s_core(
        dp_in, dp_out,
        (uint32_t)__cvta_generic_to_shared(s_dyn_smem),
        (uint32_t)__cvta_generic_to_shared(s_a_flat),
        (uint32_t)__cvta_generic_to_shared(s_sh_2s),
        (uint32_t)__cvta_generic_to_shared(s_b0_e4),
        (uint32_t)__cvta_generic_to_shared(s_lm_mq),
        (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]),
        (((uint32_t)s_bp_pack[1]) << 16) | (s_bp_bt[1] & 0xFFFFu));
}

template <bool IS_LAST = false>
__device__ __noinline__ void w11_b3_qmma_bwd_2s_core(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint32_t s_dyn_off,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_sp_off,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w11_otf_delta<1u>(t_in, D_LO, D_HI);

    const uint32_t x_sub   = __shfl_sync(0xFFFFFFFFu, warp_id >> 3, 0);
    const uint32_t w_idx   = warp_id & 7u;
    const uint32_t sub_bar = x_sub + 1u;
    const uint32_t sub_id  = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_str = gridDim.x << 2;
    const uint32_t s_mid_o = s_dyn_off + (x_sub << 13);
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    #pragma unroll 1
    for (uint32_t x_mid = sub_id; x_mid < 2048u; x_mid += sub_str) {
        // st == 0 (exact argmin + pre-shift)
        {
            const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
            const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));
            const uint2 af2 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
            const uint2 af3 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));
            const uint32_t s_base = (x_mid << 6) | (w_idx << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0((g << 17) | s_base, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            const uint2* dp_p = dp_in + (size_t)s_base * 8u + g;
            uint2 dp = w11_ld_dp_na_u64(dp_p); dp_p += 8u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
                b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
                dp = w11_ld_dp_na_u64(dp_p); dp_p += 8u;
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
                uint32_t d0a, d1a, d0b, d1b;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4141u)*16u+BH2_3);
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.x,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4343u)*16u+BH2_3);
                w11_h2_argmin(d0a, b01_0, k01_0, 0x00070007u); w11_h2_argmin(d1a, b23_0, k23_0, 0x00070007u);
                w11_h2_argmin(d0b, b01_1, k01_1, 0x00070007u); w11_h2_argmin(d1b, b23_1, k23_1, 0x00070007u);
                w11_qmma_16816(d0a, d1a, af2.x, af2.y, b0, __byte_perm(dp.y,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4141u)*16u+BH2_3);
                w11_qmma_16816(d0b, d1b, af3.x, af3.y, b0, __byte_perm(dp.y,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4343u)*16u+BH2_3);
                w11_h2_argmin(d0a, b01_2, k01_2, 0x00070007u); w11_h2_argmin(d1a, b23_2, k23_2, 0x00070007u);
                w11_h2_argmin(d0b, b01_3, k01_3, 0x00070007u); w11_h2_argmin(d1b, b23_3, k23_3, 0x00070007u);
            }
            const uint32_t sh0 = w11_lds_u32(s_sh_off + (g << 2));
            const uint32_t sh1 = w11_lds_u32(s_sh_off + ((8u  | g) << 2));
            const uint32_t sh2 = w11_lds_u32(s_sh_off + ((16u | g) << 2));
            const uint32_t sh3 = w11_lds_u32(s_sh_off + ((24u | g) << 2));
            const uint32_t r0 = (w_idx << 3) | n0, r1 = (w_idx << 3) | n1;
            w11_sts_u128(s_mid_o + (swiz_col(r0, g) << 4), make_uint4(
                w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0),
                w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1),
                w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410), sh2),
                w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410), sh3)));
            w11_sts_u128(s_mid_o + (swiz_col(r1, g) << 4), make_uint4(
                w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0),
                w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1),
                w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632), sh2),
                w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632), sh3)));
            const uint32_t g8     = (x_mid << 3) | w_idx;
            const uint32_t bp_off = (t_in << 3) | g;
            const uint64_t pef    = v13_l2_policy_evict_first();
            uint8_t* const sp0_0  = w11_lds_ptr(s_bp_sp_off);
            uint8_t* const sp0_1  = w11_lds_ptr(s_bp_sp_off + 8u);
            if (sp0_0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef);
            if (sp0_1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_1) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");

        // st == 1 (4-wide pipelined + 3-bit stamp + fused IS_LAST!)
        {
            const uint2 af0 = w11_lds_u64(s_a_off + ((128u | lane_id) << 3));
            const uint2 af1 = w11_lds_u64(s_a_off + ((160u | lane_id) << 3));
            const uint2 af2 = w11_lds_u64(s_a_off + ((192u | lane_id) << 3));
            const uint2 af3 = w11_lds_u64(s_a_off + ((224u | lane_id) << 3));
            const uint32_t e_init = (g << 17) | (w_idx << 14) | (x_mid << 3);
            uint32_t otf_lo, otf_hi;
            uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_o + (swiz_col(w_idx, g) << 4);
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
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(cz, cz, 0x1010), __byte_perm(cz, cz, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(cw, cw, 0x1010), __byte_perm(cw, cw, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010), __byte_perm(cur.z, cur.z, 0x3232));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010), __byte_perm(cur.w, cur.w, 0x3232));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t g8  = (w_idx << 11) | x_mid;
            const uint32_t st0 = (n0 << 14) | g8;
            const uint32_t st1 = (n1 << 14) | g8;
            const uint64_t pel = v13_l2_policy_evict_last();
            if constexpr (IS_LAST) {
                const uint2 dpf0 = w11_ld_dp_na_u64(&dp_f_in[(size_t)st0 * 8u + g]);
                const uint2 dpf1 = w11_ld_dp_na_u64(&dp_f_in[(size_t)st1 * 8u + g]);
                uint4 t0, t1;
                st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h0, dpf0, t0), pel);
                st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h1, dpf1, t1), pel);
                mh0 = w11_h2_min(mh0, w11_h2_min(t0.x, t1.x)); mh1 = w11_h2_min(mh1, w11_h2_min(t0.y, t1.y));
                mh2 = w11_h2_min(mh2, w11_h2_min(t0.z, t1.z)); mh3 = w11_h2_min(mh3, w11_h2_min(t0.w, t1.w));
            } else {
                st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
                st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
                mh0 = w11_h2_min(mh0, w11_h2_min(h0.x, h1.x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0.y, h1.y));
                mh2 = w11_h2_min(mh2, w11_h2_min(h0.z, h1.z)); mh3 = w11_h2_min(mh3, w11_h2_min(h0.w, h1.w));
            }
            const uint32_t bp_off = (t_in << 3) | g;
            const uint64_t pef    = v13_l2_policy_evict_first();
            uint8_t* const sp1_0  = w11_lds_ptr(s_bp_sp_off + 32u);
            uint8_t* const sp1_1  = w11_lds_ptr(s_bp_sp_off + 40u);
            if (sp1_0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            if (sp1_1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }

    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = IS_LAST ? v16_tot2b_h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3))
                                 : v18_h2u4_halfshift_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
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
__device__ __forceinline__ void w11_b3_qmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_sh_2s,
    const uint32_t* __restrict__ s_b0_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint2* __restrict__ dp_f_in = nullptr)
{
    w11_b3_qmma_bwd_2s_core<IS_LAST>(
        dp_in, dp_out,
        (uint32_t)__cvta_generic_to_shared(s_dyn_smem),
        (uint32_t)__cvta_generic_to_shared(s_a_flat),
        (uint32_t)__cvta_generic_to_shared(s_sh_2s),
        (uint32_t)__cvta_generic_to_shared(s_b0_e4),
        (uint32_t)__cvta_generic_to_shared(s_lm_mq),
        (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]),
        dp_f_in);
}

// ============================================================================
// Section 4C: W11 B=4 2-Step Zero-LUT Scaled-13b QMMA.16816 + 64 KiB Zero-PRMT
//             (Peer Stage Split: st0 & st1 at ~51 regs -> 0 spills, 0 NOPs!)
//   - 0 MiB global LUT (0 L2 contention with 16 MiB DP banks!)
//   - st==0: 6-insn Zero-SHFL OTF + staggered 4-wide QMMA.16816 + exact argmin
//            + pre-splat store into 64 KiB s_mid_a (0..32K) / s_mid_b (32..64K)
//   - st==1: 6-insn Zero-SHFL OTF + 4-wide pipelined QMMA.16816 + ZERO PRMTs
//            (2x LDS.128 directly into C!) + exact FP16 argmin (default) or
//            optional +0.5 4-bit stamp (W11_B4_ST1_STAMP=1)!
// ============================================================================

__device__ __noinline__ void w11_b4_qmma_fwd_st0(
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
    w11_otf_delta<1u << 16>(t_in, D_LO, D_HI);
    constexpr size_t   DP_STEP = (size_t)(1u << 12) * 8u;
    constexpr uint32_t BH2_4   = v13_e2m6_bias_h2<4>();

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
    uint2 dp = w11_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dp = w11_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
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
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1);
    const uint32_t h0_2 = w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410), sh2);
    const uint32_t h0_3 = w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410), sh3);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1);
    const uint32_t h1_2 = w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632), sh2);
    const uint32_t h1_3 = w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632), sh3);
    const uint32_t mb = (w_e << 4) | (hn_e << 3);
    const uint32_t o0 = s_mid_base + (swiz_col(mb + n0, g) << 4);
    const uint32_t o1 = s_mid_base + (swiz_col(mb + n1, g) << 4);
    if constexpr (W11_B4_ZERO_PRMT != 0) {
        w11_sts_u128(o0,          make_uint4(__byte_perm(h0_0,h0_0,0x1010), __byte_perm(h0_0,h0_0,0x3232), __byte_perm(h0_1,h0_1,0x1010), __byte_perm(h0_1,h0_1,0x3232)));
        w11_sts_u128(o0 + 32768u, make_uint4(__byte_perm(h0_2,h0_2,0x1010), __byte_perm(h0_2,h0_2,0x3232), __byte_perm(h0_3,h0_3,0x1010), __byte_perm(h0_3,h0_3,0x3232)));
        w11_sts_u128(o1,          make_uint4(__byte_perm(h1_0,h1_0,0x1010), __byte_perm(h1_0,h1_0,0x3232), __byte_perm(h1_1,h1_1,0x1010), __byte_perm(h1_1,h1_1,0x3232)));
        w11_sts_u128(o1 + 32768u, make_uint4(__byte_perm(h1_2,h1_2,0x1010), __byte_perm(h1_2,h1_2,0x3232), __byte_perm(h1_3,h1_3,0x1010), __byte_perm(h1_3,h1_3,0x3232)));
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

__device__ __noinline__ void w11_b4_qmma_fwd_st1(
    uint2* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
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
    w11_otf_delta<1u << 16>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP4 = 0xFFF0FFF0u;

    const uint32_t a_w = s_a_off + (w_l << 11) + 1024u;
    const uint2 af0 = w11_lds_u64(a_w + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_w + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(a_w + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(a_w + ((96u | lane_id) << 3));
    const uint32_t db = (x_lo << 8) | (w_e << 4) | (hn_e << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(db | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    uint32_t sdp_off = s_mid_base + (swiz_col(w_e, g) << 4);
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    if constexpr (W11_B4_ZERO_PRMT != 0) {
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
    } else {
        uint4 dp;
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
        sdp_off += 2048u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
            const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
            b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
            w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(dpx,dpx,0x1010), __byte_perm(dpx,dpx,0x3232));
            w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(dpy,dpy,0x1010), __byte_perm(dpy,dpy,0x3232));
            w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(dpz,dpz,0x1010), __byte_perm(dpz,dpz,0x3232));
            w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(dpw,dpw,0x1010), __byte_perm(dpw,dpw,0x3232));
            if constexpr (W11_B4_ST1_STAMP != 0) {
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP4));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP4));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP4)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP4));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP4)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP4));
            } else {
                w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
                w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
                w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
                w11_h2_argmin(d0d, b01_3, k01_3, ks); w11_h2_argmin(d1d, b23_3, k23_3, ks);
            }
        }
        {
            uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
            w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,dp.x,0x1010), __byte_perm(dp.x,dp.x,0x3232));
            w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y,dp.y,0x1010), __byte_perm(dp.y,dp.y,0x3232));
            w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.z,dp.z,0x1010), __byte_perm(dp.z,dp.z,0x3232));
            w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.w,dp.w,0x1010), __byte_perm(dp.w,dp.w,0x3232));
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
    }
    uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
    uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
    if constexpr (W11_B4_ST1_STAMP == 0) {
        const uint32_t sh_w = s_sh_off + (w_l << 8) + 128u;
        const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
        const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
        const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
        const uint32_t sh3 = w11_lds_u32(sh_w + ((24u | g) << 2));
        h0.x = w11_h2_add(h0.x, sh0); h0.y = w11_h2_add(h0.y, sh1); h0.z = w11_h2_add(h0.z, sh2); h0.w = w11_h2_add(h0.w, sh3);
        h1.x = w11_h2_add(h1.x, sh0); h1.y = w11_h2_add(h1.y, sh1); h1.z = w11_h2_add(h1.z, sh2); h1.w = w11_h2_add(h1.w, sh3);
    }
    uint2* const dout_w = dp_out + (size_t)w_l * 65536u * 8u;
    const uint64_t pel  = v13_l2_policy_evict_last();
    if constexpr (W11_B4_ST1_STAMP != 0) {
        st_dp_na_el_u64(&dout_w[(size_t)(db + n0) * 8u + g], v18_h2u4_halfshift_to_e2m6<4>(h0), pel);
        st_dp_na_el_u64(&dout_w[(size_t)(db + n1) * 8u + g], v18_h2u4_halfshift_to_e2m6<4>(h1), pel);
    } else {
        st_dp_na_el_u64(&dout_w[(size_t)(db + n0) * 8u + g], h2u4_to_e2m6<4>(h0), pel);
        st_dp_na_el_u64(&dout_w[(size_t)(db + n1) * 8u + g], h2u4_to_e2m6<4>(h1), pel);
    }
    const uint32_t sl0 = w_l << 1;
    const uint64_t pef = v13_l2_policy_evict_first();
    const uint32_t rk01_0 = (W11_B4_ST1_STAMP != 0) ? b01_0 : k01_0;
    const uint32_t rk23_0 = (W11_B4_ST1_STAMP != 0) ? b23_0 : k23_0;
    const uint32_t rk01_1 = (W11_B4_ST1_STAMP != 0) ? b01_1 : k01_1;
    const uint32_t rk23_1 = (W11_B4_ST1_STAMP != 0) ? b23_1 : k23_1;
    const uint32_t rk01_2 = (W11_B4_ST1_STAMP != 0) ? b01_2 : k01_2;
    const uint32_t rk23_2 = (W11_B4_ST1_STAMP != 0) ? b23_2 : k23_2;
    const uint32_t rk01_3 = (W11_B4_ST1_STAMP != 0) ? b01_3 : k01_3;
    const uint32_t rk23_3 = (W11_B4_ST1_STAMP != 0) ? b23_3 : k23_3;
    uint8_t* const sp0 = w11_lds_ptr(s_bp_sp_off + 32u + (sl0 << 3));
    if (sp0 != nullptr) {
        uint32_t pk0; asm("ld.shared.u8 %0, [%1];" : "=r"(pk0) : "r"(s_bp_pk_off + sl0));
        if (pk0) flush_bp_v13_pack32_n8_b4_cs(sp0, db >> 3, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
        else     flush_bp_v13_planar_tail_n8<4>(sp0, w11_lds_u32(s_bp_bt_off + (sl0 << 2)), db >> 3, rk01_0, rk23_0, rk01_1, rk23_1, g, t_in, pef);
    }
    uint8_t* const sp1 = w11_lds_ptr(s_bp_sp_off + 32u + ((sl0 | 1u) << 3));
    if (sp1 != nullptr) {
        uint32_t pk1; asm("ld.shared.u8 %0, [%1];" : "=r"(pk1) : "r"(s_bp_pk_off + (sl0 | 1u)));
        if (pk1) flush_bp_v13_pack32_n8_b4_cs(sp1, db >> 3, rk01_2, rk23_2, rk01_3, rk23_3, lane_id, pef);
        else     flush_bp_v13_planar_tail_n8<4>(sp1, w11_lds_u32(s_bp_bt_off + ((sl0 | 1u) << 2)), db >> 3, rk01_2, rk23_2, rk01_3, rk23_3, g, t_in, pef);
    }
    uint32_t mh0 = w11_h2_min(h0.x, h1.x), mh1 = w11_h2_min(h0.y, h1.y);
    uint32_t mh2 = w11_h2_min(h0.z, h1.z), mh3 = w11_h2_min(h0.w, h1.w);
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = (W11_B4_ST1_STAMP != 0)
                       ? v18_h2u4_halfshift_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3))
                       : h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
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

__device__ __forceinline__ void w11_b4_qmma_fwd_2s(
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
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        w11_b4_qmma_fwd_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item);
        __syncthreads();
        w11_b4_qmma_fwd_st1(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item);
        __syncthreads();
    }
}

__device__ __noinline__ void w11_b4_qmma_bwd_st0(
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
    w11_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_4 = v13_e2m6_bias_h2<4>();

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
    uint2 dp = w11_ld_dp_na_u64(dp_p); dp_p += 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        dp = w11_ld_dp_na_u64(dp_p); dp_p += 8u;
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
    const uint32_t h0_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0);
    const uint32_t h0_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1);
    const uint32_t h0_2 = w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410), sh2);
    const uint32_t h0_3 = w11_h2_add(__byte_perm(b01_3, b23_3, 0x5410), sh3);
    const uint32_t h1_0 = w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0);
    const uint32_t h1_1 = w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1);
    const uint32_t h1_2 = w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632), sh2);
    const uint32_t h1_3 = w11_h2_add(__byte_perm(b01_3, b23_3, 0x7632), sh3);
    const uint32_t r0 = (w_e << 4) | (hn_e << 3) | n0;
    const uint32_t r1 = (w_e << 4) | (hn_e << 3) | n1;
    const uint32_t o0 = s_mid_base + (swiz_col(r0, g) << 4);
    const uint32_t o1 = s_mid_base + (swiz_col(r1, g) << 4);
    if constexpr (W11_B4_ZERO_PRMT != 0) {
        w11_sts_u128(o0,          make_uint4(__byte_perm(h0_0,h0_0,0x1010), __byte_perm(h0_0,h0_0,0x3232), __byte_perm(h0_1,h0_1,0x1010), __byte_perm(h0_1,h0_1,0x3232)));
        w11_sts_u128(o0 + 32768u, make_uint4(__byte_perm(h0_2,h0_2,0x1010), __byte_perm(h0_2,h0_2,0x3232), __byte_perm(h0_3,h0_3,0x1010), __byte_perm(h0_3,h0_3,0x3232)));
        w11_sts_u128(o1,          make_uint4(__byte_perm(h1_0,h1_0,0x1010), __byte_perm(h1_0,h1_0,0x3232), __byte_perm(h1_1,h1_1,0x1010), __byte_perm(h1_1,h1_1,0x3232)));
        w11_sts_u128(o1 + 32768u, make_uint4(__byte_perm(h1_2,h1_2,0x1010), __byte_perm(h1_2,h1_2,0x3232), __byte_perm(h1_3,h1_3,0x1010), __byte_perm(h1_3,h1_3,0x3232)));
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

template <bool IS_LAST = false>
__device__ __noinline__ void w11_b4_qmma_bwd_st1(
    uint2* __restrict__ dp_out,
    uint32_t s_mid_base,
    uint32_t s_a_off,
    uint32_t s_sh_off,
    uint32_t s_b0_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_sp_off,
    uint32_t item,
    const uint2* __restrict__ dp_f_in = nullptr)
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

    if constexpr (W11_B4_ZERO_PRMT != 0) {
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
    } else {
        uint4 cur;
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
        sdp_off += 2048u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
            const uint32_t cb0 = b0, cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
            b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
            w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, __byte_perm(cx,cx,0x1010), __byte_perm(cx,cx,0x3232));
            w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, __byte_perm(cy,cy,0x1010), __byte_perm(cy,cy,0x3232));
            w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, __byte_perm(cz,cz,0x1010), __byte_perm(cz,cz,0x3232));
            w11_qmma_16816(d0d, d1d, af3.x, af3.y, cb0, __byte_perm(cw,cw,0x1010), __byte_perm(cw,cw,0x3232));
            if constexpr (W11_B4_ST1_STAMP != 0) {
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP4));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP4));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP4)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP4));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, ks, M_KEEP4)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, ks, M_KEEP4));
            } else {
                w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
                w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
                w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
                w11_h2_argmin(d0d, b01_3, k01_3, ks); w11_h2_argmin(d1d, b23_3, k23_3, ks);
            }
        }
        {
            uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
            w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x,cur.x,0x1010), __byte_perm(cur.x,cur.x,0x3232));
            w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y,cur.y,0x1010), __byte_perm(cur.y,cur.y,0x3232));
            w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z,cur.z,0x1010), __byte_perm(cur.z,cur.z,0x3232));
            w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w,cur.w,0x1010), __byte_perm(cur.w,cur.w,0x3232));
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
    }
    uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
    uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
    if constexpr (W11_B4_ST1_STAMP == 0) {
        const uint32_t sh_w = s_sh_off + (w_l << 8) + 128u;
        const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
        const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
        const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
        const uint32_t sh3 = w11_lds_u32(sh_w + ((24u | g) << 2));
        h0.x = w11_h2_add(h0.x, sh0); h0.y = w11_h2_add(h0.y, sh1); h0.z = w11_h2_add(h0.z, sh2); h0.w = w11_h2_add(h0.w, sh3);
        h1.x = w11_h2_add(h1.x, sh0); h1.y = w11_h2_add(h1.y, sh1); h1.z = w11_h2_add(h1.z, sh2); h1.w = w11_h2_add(h1.w, sh3);
    }
    const uint32_t u0 = (hn_e << 3) | n0, u1 = (hn_e << 3) | n1;
    const uint32_t st0 = (u0 << 12) | (w_e << 8) | x_mid;
    const uint32_t st1 = (u1 << 12) | (w_e << 8) | x_mid;
    uint2* const dout_w = dp_out + (size_t)w_l * 65536u * 8u;
    const uint64_t pel  = v13_l2_policy_evict_last();
    uint32_t mh0, mh1, mh2, mh3;
    if constexpr (IS_LAST) {
        const uint2* dpf_w = dp_f_in + (size_t)w_l * 65536u * 8u;
        const uint2  dpf0  = w11_ld_dp_na_u64(&dpf_w[(size_t)st0 * 8u + g]);
        const uint2  dpf1  = w11_ld_dp_na_u64(&dpf_w[(size_t)st1 * 8u + g]);
        uint4 t0, t1;
        if constexpr (W11_B4_ST1_STAMP != 0) {
            st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<4>(h0, dpf0, t0), pel);
            st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<4>(h1, dpf1, t1), pel);
        } else {
            st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<4, false>(h0, dpf0, t0), pel);
            st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<4, false>(h1, dpf1, t1), pel);
        }
        mh0 = w11_h2_min(t0.x, t1.x); mh1 = w11_h2_min(t0.y, t1.y);
        mh2 = w11_h2_min(t0.z, t1.z); mh3 = w11_h2_min(t0.w, t1.w);
    } else {
        if constexpr (W11_B4_ST1_STAMP != 0) {
            st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], v18_h2u4_halfshift_to_e2m6<4>(h0), pel);
            st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], v18_h2u4_halfshift_to_e2m6<4>(h1), pel);
        } else {
            st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], h2u4_to_e2m6<4>(h0), pel);
            st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], h2u4_to_e2m6<4>(h1), pel);
        }
        mh0 = w11_h2_min(h0.x, h1.x); mh1 = w11_h2_min(h0.y, h1.y);
        mh2 = w11_h2_min(h0.z, h1.z); mh3 = w11_h2_min(h0.w, h1.w);
    }
    const uint32_t g8  = (((w_e << 8) | x_mid) << 1) | hn_e;
    const uint64_t pef = v13_l2_policy_evict_first();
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
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = w11_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = IS_LAST
            ? v16_tot2b_h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3))
            : ((W11_B4_ST1_STAMP != 0) ? v18_h2u4_halfshift_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3))
                                       : h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3)));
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
__device__ __forceinline__ void w11_b4_qmma_bwd_2s(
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
    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        w11_b4_qmma_bwd_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, item);
        __syncthreads();
        w11_b4_qmma_bwd_st1<IS_LAST>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, item, dp_f_in);
        __syncthreads();
    }
}

// ============================================================================
// Section 4D: W11 B=5 2-Step Zero-LUT Scaled-13b QMMA.16816 (Peer Stage Split!)
//   - Peer __noinline__ st0 & st1 (~48 regs each -> 0 B / 0 B spills, 0 NOPs,
//     0 R2UR inside inner loops! Fixes ALL 20 local spills of V18.0 B=5!)
//   - 0 MiB global LUT, 0 extra static SMEM (s_sh_b5 reuses s_mq_tmp+48!)
//   - Exact FP16 argmin on BOTH st==0 & st==1 (W11_B5_ST1_STAMP=0 default!)
// ============================================================================

__device__ __noinline__ void w11_b5_qmma_fwd_st0(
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
    w11_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();

    const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
    const uint32_t db0 = (warp_id << 10) | (x_lo << 5) | (sub << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(db0 | g, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_lp = dp_in + ((size_t)w_l * 32768u + (size_t)((warp_id << 5) | x_lo)) * 8u + g;
    uint2 dlo = w11_ld_dp_na_u64(dp_lp); dp_lp += 1024u * 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
    uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, lx = dlo.x, ly = dlo.y;
        const uint32_t c0 = __byte_perm(lx,0u,0x4040u)*16u+BH2_5, c1 = __byte_perm(lx,0u,0x4141u)*16u+BH2_5;
        const uint32_t c2 = __byte_perm(lx,0u,0x4242u)*16u+BH2_5, c3 = __byte_perm(lx,0u,0x4343u)*16u+BH2_5;
        const uint32_t c4 = __byte_perm(ly,0u,0x4040u)*16u+BH2_5, c5 = __byte_perm(ly,0u,0x4141u)*16u+BH2_5;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        dlo = w11_ld_dp_na_u64(dp_lp); dp_lp += 1024u * 8u;
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
        w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
    }
    {
        const uint32_t c0 = __byte_perm(dlo.x,0u,0x4040u)*16u+BH2_5, c1 = __byte_perm(dlo.x,0u,0x4141u)*16u+BH2_5;
        const uint32_t c2 = __byte_perm(dlo.x,0u,0x4242u)*16u+BH2_5, c3 = __byte_perm(dlo.x,0u,0x4343u)*16u+BH2_5;
        const uint32_t c4 = __byte_perm(dlo.y,0u,0x4040u)*16u+BH2_5, c5 = __byte_perm(dlo.y,0u,0x4141u)*16u+BH2_5;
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
        "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0 << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410), sh2)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1 << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632), sh2)) : "memory");
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v13_pack40_n8_b5_cs(bp0_w, db0 >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
        flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, db0 >> 3, k01_2, k23_2, g, t_in, lane_id, pef);
    }
}

__device__ __noinline__ void w11_b5_qmma_fwd_st1(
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
    w11_otf_delta<1u << 15>(t_in, D_LO, D_HI);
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
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
    uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, lx = dlo.x, ly = dlo.y, lz = dhi;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
        const uint32_t c0 = __byte_perm(lx,lx,0x1010), c1 = __byte_perm(lx,lx,0x3232);
        const uint32_t c2 = __byte_perm(ly,ly,0x1010), c3 = __byte_perm(ly,ly,0x3232);
        const uint32_t c4 = __byte_perm(lz,lz,0x1010), c5 = __byte_perm(lz,lz,0x3232);
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        if constexpr (W11_B5_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP5)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP5));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP5)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP5));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP5)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
            w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
            w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        }
    }
    {
        const uint32_t c0 = __byte_perm(dlo.x,dlo.x,0x1010), c1 = __byte_perm(dlo.x,dlo.x,0x3232);
        const uint32_t c2 = __byte_perm(dlo.y,dlo.y,0x1010), c3 = __byte_perm(dlo.y,dlo.y,0x3232);
        const uint32_t c4 = __byte_perm(dhi,dhi,0x1010),     c5 = __byte_perm(dhi,dhi,0x3232);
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
    uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410), r0y = __byte_perm(b01_1, b23_1, 0x5410), h0z = __byte_perm(b01_2, b23_2, 0x5410);
    uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632), r1y = __byte_perm(b01_1, b23_1, 0x7632), h1z = __byte_perm(b01_2, b23_2, 0x7632);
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

__device__ __forceinline__ void w11_b5_qmma_fwd_2s(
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
            w11_b5_qmma_fwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        if (threadIdx.x < 48u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w11_b5_qmma_fwd_st1(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        __syncthreads();
        if (threadIdx.x < 48u) atomicMin(&g_mq_out[(item >> 5) * 48u + threadIdx.x], s_mq_sh[threadIdx.x]);
        __syncthreads();
    }
}

__device__ __noinline__ void w11_b5_qmma_bwd_st0(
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
    w11_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();

    const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
    const uint32_t s_base = (x_mid << 10) | (warp_id << 5);
    const uint32_t e_init = (((sub << 3) | g) << 15) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w11_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, otf_lo, otf_hi);
    const uint2* dp_lp = dp_in + ((size_t)w_l * 32768u + (size_t)s_base) * 8u + g;
    uint2 dlo = w11_ld_dp_na_u64(dp_lp); dp_lp += 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
    uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, lx = dlo.x, ly = dlo.y;
        const uint32_t c0 = __byte_perm(lx,0u,0x4040u)*16u+BH2_5, c1 = __byte_perm(lx,0u,0x4141u)*16u+BH2_5;
        const uint32_t c2 = __byte_perm(lx,0u,0x4242u)*16u+BH2_5, c3 = __byte_perm(lx,0u,0x4343u)*16u+BH2_5;
        const uint32_t c4 = __byte_perm(ly,0u,0x4040u)*16u+BH2_5, c5 = __byte_perm(ly,0u,0x4141u)*16u+BH2_5;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        dlo = w11_ld_dp_na_u64(dp_lp); dp_lp += 8u;
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
        w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
        w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
    }
    {
        const uint32_t c0 = __byte_perm(dlo.x,0u,0x4040u)*16u+BH2_5, c1 = __byte_perm(dlo.x,0u,0x4141u)*16u+BH2_5;
        const uint32_t c2 = __byte_perm(dlo.x,0u,0x4242u)*16u+BH2_5, c3 = __byte_perm(dlo.x,0u,0x4343u)*16u+BH2_5;
        const uint32_t c4 = __byte_perm(dlo.y,0u,0x4040u)*16u+BH2_5, c5 = __byte_perm(dlo.y,0u,0x4141u)*16u+BH2_5;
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
        "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x5410), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x5410), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0 << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2, b23_2, 0x5410), sh2)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1 << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0, b23_0, 0x7632), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1, b23_1, 0x7632), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1 << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2, b23_2, 0x7632), sh2)) : "memory");
    const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v13_pack40_n8_b5_cs(bp0_w, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
        flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, g8, k01_2, k23_2, g, t_in, lane_id, pef);
    }
}

template <bool IS_LAST = false>
__device__ __noinline__ void w11_b5_qmma_bwd_st1(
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
    w11_otf_delta<1u>(t_in, D_LO, D_HI);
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
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
    uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, lx = dlo.x, ly = dlo.y, lz = dhi;
        b0 = w11_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
        const uint32_t c0 = __byte_perm(lx,lx,0x1010), c1 = __byte_perm(lx,lx,0x3232);
        const uint32_t c2 = __byte_perm(ly,ly,0x1010), c3 = __byte_perm(ly,ly,0x3232);
        const uint32_t c4 = __byte_perm(lz,lz,0x1010), c5 = __byte_perm(lz,lz,0x3232);
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, cb0, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, cb0, c4, c5);
        if constexpr (W11_B5_ST1_STAMP != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, ks, M_KEEP5)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, ks, M_KEEP5));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, ks, M_KEEP5)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, ks, M_KEEP5));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, ks, M_KEEP5)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, ks, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0, k01_0, ks); w11_h2_argmin(d1a, b23_0, k23_0, ks);
            w11_h2_argmin(d0b, b01_1, k01_1, ks); w11_h2_argmin(d1b, b23_1, k23_1, ks);
            w11_h2_argmin(d0c, b01_2, k01_2, ks); w11_h2_argmin(d1c, b23_2, k23_2, ks);
        }
    }
    {
        const uint32_t c0 = __byte_perm(dlo.x,dlo.x,0x1010), c1 = __byte_perm(dlo.x,dlo.x,0x3232);
        const uint32_t c2 = __byte_perm(dlo.y,dlo.y,0x1010), c3 = __byte_perm(dlo.y,dlo.y,0x3232);
        const uint32_t c4 = __byte_perm(dhi,dhi,0x1010),     c5 = __byte_perm(dhi,dhi,0x3232);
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
    uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410), r0y = __byte_perm(b01_1, b23_1, 0x5410), h0z = __byte_perm(b01_2, b23_2, 0x5410);
    uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632), r1y = __byte_perm(b01_1, b23_1, 0x7632), h1z = __byte_perm(b01_2, b23_2, 0x7632);
    if constexpr (W11_B5_ST1_STAMP == 0) {
        const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u + 24u) * 4u;
        const uint32_t sh0 = w11_lds_u32(sh_w + (g << 2));
        const uint32_t sh1 = w11_lds_u32(sh_w + ((8u  | g) << 2));
        const uint32_t sh2 = w11_lds_u32(sh_w + ((16u | g) << 2));
        r0x = w11_h2_add(r0x, sh0); r0y = w11_h2_add(r0y, sh1); h0z = w11_h2_add(h0z, sh2);
        r1x = w11_h2_add(r1x, sh0); r1y = w11_h2_add(r1y, sh1); h1z = w11_h2_add(h1z, sh2);
    }
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    const uint32_t st0 = (((sub << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1 = (((sub << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    uint2* const dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel   = v13_l2_policy_evict_last();
    uint32_t mh0, mh1, mh2;
    if constexpr (IS_LAST) {
        const uint2* dpf_lo = dp_f_in + (size_t)w_l * 32768u * 8u;
        const uint2  dpf0   = w11_ld_dp_na_u64(&dpf_lo[(size_t)st0 * 8u + g]);
        const uint2  dpf1   = w11_ld_dp_na_u64(&dpf_lo[(size_t)st1 * 8u + g]);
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
        const uint64_t pef = v13_l2_policy_evict_first();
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
__device__ __forceinline__ void w11_b5_qmma_bwd_2s(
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
            w11_b5_qmma_bwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
        }
        if (threadIdx.x < 48u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t sub = 0u; sub < 4u; ++sub) {
            w11_b5_qmma_bwd_st1<IS_LAST>(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub, dp_f_in);
        }
        __syncthreads();
        if (threadIdx.x < 48u) atomicMin(&g_mq_out[(item >> 5) * 48u + threadIdx.x], s_mq_sh[threadIdx.x]);
        __syncthreads();
    }
}
