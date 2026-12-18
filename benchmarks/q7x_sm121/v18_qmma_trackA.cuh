#pragma once
// ============================================================================
// v18_qmma_trackA.cuh — V18 Blackwell sm_121a Track A Direct E4M3 QMMA.16816
//                       Production Forward + Backward DP Kernel Suite
// ============================================================================
// Drop-in #include inside q7x_hotswap_v18.cu (right after #include "v16_2_parts.cuh"
// and right before k_pair_fwd_g_w).
//
// 100% V16.2 DP/BP Layout Compatibility — ZERO quality loss, 0 spills, <=64 regs:
//   1. 4 MiB n2-embedded E4M3 LUT (g_q7x_lut_e4[1<<20]) for B=3 & B=4:
//        All 7 E4M3 codebook bytes {-3..+3} ({0xC4,0xC0,0xB8,0x00,0x38,0x40,0x44})
//        have bits [1:0] == 0b00. Embedding 6-bit n2 in [0..36] into bits [1:0],
//        [9:8], [17:16] decodes on sm_121a in ONLY 3 ALU + 1 predicated LDS
//        (LOP3 + LOP3 + IDP.4A.S8.S8 + @P LDS) via __ldg() (LDG.E.CONSTANT):
//        ZERO POPC, ZERO SHFL, ZERO SEL, ZERO R2UR!
//   2. 8 MiB Zero-ALU Direct E4M3+n2 LUT (g_q7x_lut_e4n2[1<<21]) for B=5:
//        Interleaved [e4w, (n2_hi, n2_lo, 1.0_e4, 1.0_e4)] loaded directly via
//        __ldg() (LDG.E.CONSTANT): ZERO decode ALU, ZERO LDS, ZERO R2UR!
//   3. Exact 3-Slice Direct E4M3 QMMA.16816 (K=16: t0=s0, t1=s1, t2=[1,1,sh0,sh1], t3=s2):
//        - B=3 3-step Fwd & Bwd (+ Wave-6 M-split) & 2-step odd-mod-3 fallback:
//            +0.5 3-bit LSB stamp (0xFFF8) on ALL stages, unbiased 0x0004 mid-clear
//            into SMEM, lossless halfshift-to-E2M6 & fused IS_LAST 2*BIAS DP_tot!
//        - B=4 2-step Fwd & Bwd:
//            Exact FP16 argmin on st==0 + +0.5 4-bit LSB stamp (0xFFF0) on st==1,
//            lossless halfshift-to-E2M6 & fused IS_LAST 2*BIAS DP_tot!
//        - B=5 2-step Fwd & Bwd:
//            8M Zero-ALU LUT + EXACT FP16 argmin on BOTH st==0 and st==1,
//            exact h2pair_to_e2m6<5> & fused IS_LAST v16_bwd_fuse_last_dp_tot_b5!
//
// Independent per-width compile-time switches (for silicon A/B):
//   - V18_QMMA_B3 (default 1)
//   - V18_QMMA_B4 (default 1)
//   - V18_QMMA_B5 (default 1)
// ============================================================================

#ifndef V18_QMMA_B3
#define V18_QMMA_B3 1
#endif

#ifndef V18_QMMA_B4
#define V18_QMMA_B4 1
#endif

#ifndef V18_QMMA_B5
#define V18_QMMA_B5 1
#endif

// ============================================================================
// Section 1: Low-Level Blackwell sm_121a PTX Primitives & Memory Helpers
// ============================================================================

__device__ __forceinline__ void v18_qmma_16816(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1, uint32_t b0,
    uint32_t c01, uint32_t c23)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%5, %6};\n"
        : "=r"(d01), "=r"(d23)
        : "r"(a0), "r"(a1), "r"(b0), "r"(c01), "r"(c23));
}

__device__ __forceinline__ uint32_t v18_h2_min(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t v18_lop3_stamp(uint32_t d, uint32_t ks, uint32_t mask_keep) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(d), "r"(mask_keep), "r"(ks));
    return r;
}

__device__ __forceinline__ void v18_h2_argmin(
    uint32_t cand, uint32_t& best, uint32_t& bk, uint32_t k_splat)
{
    uint32_t m;
    asm("set.lt.u32.f16x2 %0, %1, %2;\n" : "=r"(m) : "r"(cand), "r"(best));
    asm("min.f16x2 %0, %1, %2;\n"        : "=r"(best) : "r"(best), "r"(cand));
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;\n" : "=r"(bk) : "r"(m), "r"(k_splat), "r"(bk));
}

__device__ __forceinline__ uint16_t v18_cvt_f16x2_e4m3x2(uint32_t h2) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(h2));
    return out;
}

__device__ __forceinline__ uint32_t v18_cvt_e4m3x2_f16x2(uint16_t e2) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(e2));
    return out;
}

// Read-only LUT load via __ldg -> LDG.E.CONSTANT (L1+L2 cached, 0 desc regs -> 0 R2UR!)
__device__ __forceinline__ uint32_t v18_ld_lut(const uint32_t* p) {
    return __ldg(p);
}

// DP read with L1::no_allocate (L2-coherent after grid_barrier_v13, 0 desc regs -> 0 R2UR!)
__device__ __forceinline__ uint2 v18_ld_dp_na_u64(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

__device__ __forceinline__ uint32_t v18_ld_dp_na_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v) : "l"(p));
    return v;
}

// Direct 32-bit SMEM-offset load/store/atomic helpers (keeps __noinline__ cores <=12 ABI regs -> 0 stack, 0 R2UR!)
__device__ __forceinline__ uint32_t v18_lds_u32(uint32_t off) {
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(off));
    return v;
}

__device__ __forceinline__ uint2 v18_lds_u64(uint32_t off) {
    uint2 v;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(off));
    return v;
}

__device__ __forceinline__ uint8_t* v18_lds_ptr(uint32_t off) {
    uint64_t v;
    asm("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(off));
    return reinterpret_cast<uint8_t*>(v);
}

__device__ __forceinline__ void v18_sts_u32(uint32_t off, uint32_t v) {
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(off), "r"(v) : "memory");
}

__device__ __forceinline__ void v18_sts_u64(uint32_t off, uint2 v) {
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(off), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void v18_sts_u128(uint32_t off, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(off), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void v18_atom_min_s32(uint32_t off, uint32_t v) {
    asm volatile("red.shared.min.u32 [%0], %1;" :: "r"(off), "r"(v) : "memory");
}

// ============================================================================
// Section 2: 4 MiB n2-Embedded E4M3 LUT + 8 MiB Zero-ALU LUT Helpers
// ============================================================================

static __device__ uint32_t g_v18_e4_lut_ready;

// Pack exact E4M3 bytes (bits[1:0]==00 for all c in {-3..+3}) + 6-bit n2 in [0..36]
__device__ __forceinline__ uint32_t v18_pack_e4n2_4m(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
    static constexpr uint8_t C_E4[7] = { 0xC4, 0xC0, 0xB8, 0x00, 0x38, 0x40, 0x44 };
    const int c0 = (int)a0 - 3, c1 = (int)a1 - 3, c2 = (int)a2 - 3, c3 = (int)a3 - 3;
    const uint32_t n2 = (uint32_t)(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
    const uint32_t e4w = (uint32_t)C_E4[a0]
                       | ((uint32_t)C_E4[a1] << 8)
                       | ((uint32_t)C_E4[a2] << 16)
                       | ((uint32_t)C_E4[a3] << 24);
    return e4w | (n2 & 3u) | (((n2 >> 2) & 3u) << 8) | (((n2 >> 4) & 3u) << 16);
}

// Pack exact 37/37 [n2_hi_e4, n2_lo_e4, 1.0_e4, 1.0_e4] word for Direct E4M3 t_in==2
__device__ __forceinline__ uint32_t v18_pack_n2_e4_word(uint32_t n2) {
    const float fn = (float)n2;
    const uint32_t h0 = (uint32_t)__half_as_ushort(__float2half_rn(fn));
    const uint16_t e0 = v18_cvt_f16x2_e4m3x2(h0);
    const float n2h = __half2float(__ushort_as_half((uint16_t)(v18_cvt_e4m3x2_f16x2(e0) & 0xFFFFu)));
    const float n2l = fn - n2h;
    const uint32_t hl = (uint32_t)__half_as_ushort(__float2half_rn(n2l));
    const uint16_t el = v18_cvt_f16x2_e4m3x2(hl);
    return (uint32_t)(e0 & 0xFFu)
         | (((uint32_t)(el & 0xFFu)) << 8)
         | (0x38u << 16)
         | (0x38u << 24);
}

// Populate 37-entry SMEM table s_n2_e4[0..36] = [n2_hi, n2_lo, 1.0_e4, 1.0_e4] (37/37 exact!)
__device__ __forceinline__ void v18_init_smem_n2_table(uint32_t* s_n2_e4, uint32_t tid) {
    if (tid < 40u) {
        s_n2_e4[tid] = v18_pack_n2_e4_word((tid <= 36u) ? tid : 0u);
    }
}

// One-time GPU-wide initializer for g_q7x_lut_e4 (4 MiB n2-embedded) and g_q7x_lut_e4n2 (8 MiB direct).
// Uses L1-bypassing st_cg_u32 + GPU release/acquire fence so subsequent __ldg() reads are 100% coherent!
__device__ __forceinline__ void v18_init_e4_luts() {
    __shared__ uint32_t s_v18_lut_st;
    if (threadIdx.x == 0u) {
        const uint32_t st = ld_acquire_gpu_u32(&g_v18_e4_lut_ready);
        if (st == 2u) {
            s_v18_lut_st = 2u;
        } else {
            s_v18_lut_st = atomicCAS(&g_v18_e4_lut_ready, 0u, 1u);
        }
    }
    __syncthreads();
    if (s_v18_lut_st == 2u) return;

    if (s_v18_lut_st == 0u) {
        #pragma unroll 1
        for (uint32_t e = threadIdx.x; e < (1u << 20); e += blockDim.x) {
            const uint32_t x  = e << 12;
            const uint32_t u0 = __umulhi(x, 0x13755EC1u);
            const uint32_t u1 = __umulhi(x, 0xF8D9B559u);
            const uint32_t a0 = (uint32_t)__popc( u0       & 0x3Fu);
            const uint32_t a1 = (uint32_t)__popc((u0 >> 8) & 0x3Fu);
            const uint32_t a2 = (uint32_t)__popc( u1       & 0x3Fu);
            const uint32_t a3 = (uint32_t)__popc((u1 >> 8) & 0x3Fu);
            const uint32_t packed = v18_pack_e4n2_4m(a0, a1, a2, a3);
            const uint32_t e4w    = packed & 0xFCFCFCFCu;
            const int c0 = (int)a0 - 3, c1 = (int)a1 - 3, c2 = (int)a2 - 3, c3 = (int)a3 - 3;
            const uint32_t n2  = (uint32_t)(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
            const uint32_t n2w = v18_pack_n2_e4_word(n2);
            st_cg_u32(&g_q7x_lut_e4[e],                 packed);
            st_cg_u32(&g_q7x_lut_e4n2[(e << 1) | 0u],   e4w);
            st_cg_u32(&g_q7x_lut_e4n2[(e << 1) | 1u],   n2w);
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0u) {
            st_release_gpu_u32(&g_v18_e4_lut_ready, 2u);
        }
    } else {
        if (threadIdx.x == 0u) {
            while (ld_relaxed_gpu_u32(&g_v18_e4_lut_ready) != 2u) {
                __nanosleep(64);
            }
            asm volatile("fence.acquire.gpu;" ::: "memory");
        }
    }
    __syncthreads();
}

// 3 ALU + 1 predicated LDS decode on sm_121a (0 SEL, 0 SHFL, 0 POPC, 0 nz_sub!)
__device__ __forceinline__ uint32_t v18_decode_e4n2_4m(uint32_t w, bool is_t2, uint32_t s_n2_off) {
    const uint32_t e4  = w & 0xFCFCFCFCu;
    const uint32_t off = (uint32_t)__dp4a((int)(w & 0x03030303u), 0x00401004, (int)s_n2_off);
    uint32_t out = e4;
    if (is_t2) {
        asm("ld.shared.u32 %0, [%1];" : "=r"(out) : "r"(off));
    }
    return out;
}

// ============================================================================
// Section 3: Exact 3-Slice Direct E4M3 A-Fragment Builder & Half-Shift E2M6
// ============================================================================

__device__ __forceinline__ float v18_e4_round(float v) {
    const uint32_t h = (uint32_t)__half_as_ushort(__float2half_rn(v));
    const uint16_t e = v18_cvt_f16x2_e4m3x2(h);
    return __half2float(__ushort_as_half((uint16_t)(v18_cvt_e4m3x2_f16x2(e) & 0xFFFFu)));
}

__device__ __forceinline__ uint32_t v18_pack_e4x4(float v0, float v1, float v2, float v3) {
    const uint32_t h01 = (uint32_t)__half_as_ushort(__float2half_rn(v0))
                       | ((uint32_t)__half_as_ushort(__float2half_rn(v1)) << 16);
    const uint32_t h23 = (uint32_t)__half_as_ushort(__float2half_rn(v2))
                       | ((uint32_t)__half_as_ushort(__float2half_rn(v3)) << 16);
    return (uint32_t)v18_cvt_f16x2_e4m3x2(h01) | ((uint32_t)v18_cvt_f16x2_e4m3x2(h23) << 16);
}

// Builds ONE 32-bit Direct E4M3 K=16 fragment word for 1 tile (sub-lane t_in in 0..3).
//   K=16 layout: t0=s0(-2q), t1=s1(r1), t2=[1.0, 1.0, sh0, sh1], t3=s2(r2).
//   prev_bias_sub  : (BIAS_F + pm) on st==0; +0.5f if st_prev was +0.5 shifted; else 0.0f.
//   stamp_shift_add: +0.5f for lossless +0.5 LSB stamping (guarantees d >= +0.5); 0.0f for exact.
__device__ __forceinline__ uint32_t v18_build_q_e4_word(
    float4 q, uint32_t t_in, float prev_bias_sub, float stamp_shift_add)
{
    if (t_in == 2u) {
        const float qn2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        const float lb  = v13_quad_lb(q) - qn2;
        const float sh  = fmaxf(-380.0f, fminf(380.0f, prev_bias_sub + lb - stamp_shift_add - 0.0625f));
        const float sh0 = v18_e4_round(-sh);
        const float sh1 = v18_e4_round(-sh - sh0);
        return v18_pack_e4x4(1.0f, 1.0f, sh0, sh1);
    }
    float x0[4], x1[4], x2[4];
    const float v[4] = { -2.0f * q.x, -2.0f * q.y, -2.0f * q.z, -2.0f * q.w };
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        x0[d] = v18_e4_round(v[d]);
        const float r1 = v[d] - x0[d];
        x1[d] = v18_e4_round(r1);
        x2[d] = v18_e4_round(r1 - x1[d]);
    }
    if (t_in == 0u) return v18_pack_e4x4(x0[0], x0[1], x0[2], x0[3]);
    if (t_in == 1u) return v18_pack_e4x4(x1[0], x1[1], x1[2], x1[3]);
    return v18_pack_e4x4(x2[0], x2[1], x2[2], x2[3]);
}

// Builds ONE uint2 m16n8k16 A-fragment pair (rows g and g+8, cols 4*t_in..4*t_in+3) for 16 tiles.
//   is_step0       : true on st==0 (subtracts BIAS_F + mq_in[tile] from E2M6 dp_in)
//   prev_stamp_sub : subtracted when !is_step0 (+0.5f if st_prev used +0.5 stamp, 0.0f if exact)
//   stamp_shift_add: +0.5f if THIS stage uses +0.5 LSB stamp, 0.0f if THIS stage uses exact argmin
template <int B>
__device__ __forceinline__ uint2 v18_build_a_e4_nt(
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tile_base16,
    uint32_t mq_base16,
    uint32_t n_tiles,
    uint32_t q_idx,
    int t_rel,
    uint32_t l_id,
    bool is_step0,
    float prev_stamp_sub,
    float stamp_shift_add,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr uint32_t BIAS_U16 = v13_e2m6_bias_u16<B>();
    constexpr float    BIAS_F   = v13_e2m6_bias_f<B>();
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

    float pb0 = prev_stamp_sub;
    float pb1 = prev_stamp_sub;
    if (is_step0) {
        float pm0 = 0.0f, pm1 = 0.0f;
        if (t_rel > 0) {
            if (m0_i < n_tiles) {
                const uint32_t m0 = ld_cg_u32(&mq_in[mq_base16 + g]);
                if (m0 < 255u) pm0 = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (m0 << 4)))) - BIAS_F;
            }
            if (m1_i < n_tiles) {
                const uint32_t m1 = ld_cg_u32(&mq_in[mq_base16 + g + 8u]);
                if (m1 < 255u) pm1 = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (m1 << 4)))) - BIAS_F;
            }
        }
        pb0 = BIAS_F + pm0;
        pb1 = BIAS_F + pm1;
    }

    uint2 out;
    out.x = v18_build_q_e4_word(q0, t_in, pb0, stamp_shift_add);
    out.y = v18_build_q_e4_word(q1, t_in, pb1, stamp_shift_add);
    return out;
}

// Fast E2M6 pack for +0.5 shifted FP16 outputs (supports all 3 v13_e2m6_mode<B>() settings!)
//   mode 0 (BIAS=4.0): clamp [0.5, 60.0]  + 3.5 -> [4.0, 63.5]  -> E2M6 [0..255]
//   mode 1 (BIAS=2.0): clamp [0.5, 30.25] + 1.5 -> [2.0, 31.75] -> E2M6 [0..255]
//   mode 2 (BIAS=1.0): clamp [0.5, 15.375]+ 0.5 -> [1.0, 15.875]-> E2M6 [0..255]
template <int B>
__device__ __forceinline__ constexpr uint32_t v18_halfshift_hmax_h2() {
    return (v13_e2m6_mode<B>() == 2) ? 0x4BB04BB0u
         : ((v13_e2m6_mode<B>() == 1) ? 0x4F904F90u : 0x53805380u);
}

template <int B>
__device__ __forceinline__ constexpr uint32_t v18_halfshift_hadd_h2() {
    return (v13_e2m6_mode<B>() == 2) ? 0x38003800u
         : ((v13_e2m6_mode<B>() == 1) ? 0x3E003E00u : 0x43004300u);
}

template <int B>
__device__ __forceinline__ uint32_t v18_h2pair_halfshift_to_e2m6(uint32_t h0, uint32_t h1) {
    constexpr uint32_t HMIN2 = 0x38003800u; // +0.5
    constexpr uint32_t HMAX2 = v18_halfshift_hmax_h2<B>();
    constexpr uint32_t HADD2 = v18_halfshift_hadd_h2<B>();
    constexpr uint32_t SUB2  = v13_e2m6_sub_h2<B>();
    uint32_t a, b;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(h0), "r"(HMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HMAX2));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HADD2));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(h1), "r"(HMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HMAX2));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HADD2));
    return __byte_perm((a - SUB2) >> 4, (b - SUB2) >> 4, 0x6420u);
}

template <int B>
__device__ __forceinline__ uint2 v18_h2u4_halfshift_to_e2m6(uint4 h) {
    return make_uint2(v18_h2pair_halfshift_to_e2m6<B>(h.x, h.y),
                      v18_h2pair_halfshift_to_e2m6<B>(h.z, h.w));
}

// Shift +0.5-stamped Backward FP16 output cleanly into [BIAS_F, BIAS_F + HMAX] for exact 2*BIAS DP_tot!
template <int B>
__device__ __forceinline__ uint32_t v18_bwd_halfshift_clamp_h2(uint32_t hb) {
    constexpr uint32_t HMIN2 = 0x38003800u; // +0.5
    constexpr uint32_t HMAX2 = v18_halfshift_hmax_h2<B>();
    constexpr uint32_t HADD2 = v18_halfshift_hadd_h2<B>();
    uint32_t b_sh;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b_sh) : "r"(hb),   "r"(HMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b_sh) : "r"(b_sh), "r"(HMAX2));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(b_sh) : "r"(b_sh), "r"(HADD2));
    return b_sh;
}

template <int B>
__device__ __forceinline__ uint32_t v18_bwd_fuse_last_dp_tot_halfshift_u2(
    uint32_t hx, uint32_t hy, uint32_t dpf_u32, uint32_t& tx, uint32_t& ty)
{
    constexpr uint32_t BH2   = v13_e2m6_bias_h2<B>();
    constexpr uint32_t TSUB2 = v16_e2m6_tot2b_sub_h2<B>();
    const uint32_t fx = __byte_perm(dpf_u32, 0u, 0x4140u) * 16u + BH2;
    const uint32_t fy = __byte_perm(dpf_u32, 0u, 0x4342u) * 16u + BH2;
    const uint32_t bx = v18_bwd_halfshift_clamp_h2<B>(hx);
    const uint32_t by = v18_bwd_halfshift_clamp_h2<B>(hy);
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(tx) : "r"(fx), "r"(bx));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(ty) : "r"(fy), "r"(by));
    return __byte_perm((tx - TSUB2) >> 4, (ty - TSUB2) >> 4, 0x6420u);
}

template <int B>
__device__ __forceinline__ uint2 v18_bwd_fuse_last_dp_tot_halfshift_u4(
    uint4 hb, uint2 dpf_u2, uint4& tot_out)
{
    const uint32_t qx = v18_bwd_fuse_last_dp_tot_halfshift_u2<B>(hb.x, hb.y, dpf_u2.x, tot_out.x, tot_out.y);
    const uint32_t qy = v18_bwd_fuse_last_dp_tot_halfshift_u2<B>(hb.z, hb.w, dpf_u2.y, tot_out.z, tot_out.w);
    return make_uint2(qx, qy);
}

// ============================================================================
// Section 4A: Track A B=3 3-Step In-Place 64 KiB Forward & Backward QMMA.16816
//   - +0.5 3-bit LSB stamping (0xFFF8) on ALL 3 stages (st==0, 1, 2)
//   - Wave-6 M-split (x_lo/x_mid = 240..255 across 32 CTAs -> 96.1% SM bal!)
//   - 4M n2-embedded LUT via __ldg() (0 POPC, 0 SHFL, 0 R2UR, 0 spills!)
// ============================================================================

__device__ __noinline__ void v18_nt_b3_qmma_fwd_3s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ lut_e4_packed,
    const uint32_t* __restrict__ s_n2_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const* __restrict__ s_bp_flat,
    uint32_t pk1,
    uint32_t bt1)
{
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane_id    = tid & 31u;
    const uint32_t g          = lane_id >> 2;
    const uint32_t t_in       = lane_id & 3u;
    const bool     is_t2      = (t_in == 2u);
    const uint32_t n0         = t_in << 1;
    const uint32_t n1         = n0 | 1u;
    const uint32_t s_n2_off   = (uint32_t)__cvta_generic_to_shared(s_n2_e4);
    const uint32_t s_mid_base = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t bp_off     = (t_in << 3) | g;
    const uint32_t w_hi3      = warp_id >> 2;
    const uint32_t w_lo2_s1   = (warp_id & 3u) << 1;
    constexpr size_t   DP_STEP = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;

    const uint32_t rem_items = 256u % gridDim.x;
    const bool     do_msplit = (rem_items > 0u) && ((rem_items << 1) <= gridDim.x);
    const uint32_t full_end  = do_msplit ? (256u - rem_items) : 256u;

    // ------------------------------------------------------------------------
    // Waves 1..5: Full M=64 (x_lo = 0..239 for gridDim.x==48)
    // ------------------------------------------------------------------------
    #pragma unroll 1
    for (uint32_t x_lo = blockIdx.x; x_lo < full_end; x_lo += gridDim.x) {
        // st == 0: dp_in[(a,b,c,x_lo)] -> s_mid[slot(b,c,d0)]
        {
            const uint2 af0 = s_a_flat[lane_id],       af1 = s_a_flat[32u | lane_id];
            const uint2 af2 = s_a_flat[64u | lane_id], af3 = s_a_flat[96u | lane_id];
            const uint32_t b_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
                const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
                const uint32_t* lp    = lut_e4_packed + (d_base | g);
                const uint2*    dp_p  = dp_in + (size_t)s0_b * 8u + g;
                uint32_t w = v18_ld_lut(lp); lp += (1u << 17);
                uint2   dp = v18_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += (1u << 17);
                    const uint32_t dpx = dp.x, dpy = dp.y;
                    dp = v18_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, __byte_perm(dpx,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, __byte_perm(dpx,0u,0x4343u)*16u+BH2_3);
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dpy,0u,0x4040u)*16u+BH2_3, __byte_perm(dpy,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dpy,0u,0x4242u)*16u+BH2_3, __byte_perm(dpy,0u,0x4343u)*16u+BH2_3);
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.x,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4343u)*16u+BH2_3);
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.y,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.y,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4343u)*16u+BH2_3);
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
                }
                const uint32_t sl_base = (b_w << 6) | (c_w << 3);
                s_mid[swiz_b3_3s(sl_base | n0, g)] = make_uint4(
                    (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_2, b23_2, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_3, b23_3, 0x5410) & M_KEEP3) | 0x00040004u);
                s_mid[swiz_b3_3s(sl_base | n1, g)] = make_uint4(
                    (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_2, b23_2, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_3, b23_3, 0x7632) & M_KEEP3) | 0x00040004u);
                uint8_t* const sp0 = s_bp_flat[0];
                if (sp0 != nullptr) {
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, s0_b, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                    uint8_t* const sp1 = s_bp_flat[1];
                    if (sp1 != nullptr) {
                        if (pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, s0_b, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                        else     flush_bp_v13_planar_tail_n8<3>(sp1, bt1, s0_b, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                    }
                }
            }
        }
        __syncthreads();

        // st == 1 (IN-PLACE!): reads s_mid[slot(0..7, c, d0)], overwrites s_mid[slot(d1, c, d0)]
        {
            const uint2 af0 = s_a_flat[128u | lane_id], af1 = s_a_flat[160u | lane_id];
            const uint2 af2 = s_a_flat[192u | lane_id], af3 = s_a_flat[224u | lane_id];
            const uint32_t c_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d0_w   = w_lo2_s1 | sub;
                const uint32_t d_base = (c_w << 14) | (x_lo << 6) | (d0_w << 3);
                const uint32_t* lp    = lut_e4_packed + (d_base | g);
                const uint32_t s_cd   = s_mid_base + (((c_w << 6) | (d0_w << 3)) << 4);
                const uint32_t gd0    = g ^ d0_w;
                uint32_t w = v18_ld_lut(lp); lp += (1u << 17);
                uint4 dp;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(s_cd + (gd0 << 4)));
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t bi = 0u; bi < 7u; ++bi) {
                    const uint32_t ks  = bi | (bi << 16);
                    const uint32_t nxt = bi + 1u;
                    const uint32_t b0  = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += (1u << 17);
                    const uint32_t dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(s_cd + (nxt << 13) + ((gd0 ^ nxt) << 4)));
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dpz, dpz, 0x1010), __byte_perm(dpz, dpz, 0x3232));
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dpw, dpw, 0x1010), __byte_perm(dpw, dpw, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.z, dp.z, 0x1010), __byte_perm(dp.z, dp.z, 0x3232));
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.w, dp.w, 0x1010), __byte_perm(dp.w, dp.w, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
                }
                __syncwarp();
                const uint32_t cd_lo = (c_w << 3) | d0_w;
                s_mid[swiz_b3_3s((n0 << 6) | cd_lo, g)] = make_uint4(
                    (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_2, b23_2, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_3, b23_3, 0x5410) & M_KEEP3) | 0x00040004u);
                s_mid[swiz_b3_3s((n1 << 6) | cd_lo, g)] = make_uint4(
                    (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_2, b23_2, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_3, b23_3, 0x7632) & M_KEEP3) | 0x00040004u);
                uint8_t* const sp0 = s_bp_flat[2];
                if (sp0 != nullptr) {
                    const uint32_t g8  = d_base >> 3;
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                    uint8_t* const sp1 = s_bp_flat[3];
                    if (sp1 != nullptr) {
                        if (pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                        else     flush_bp_v13_planar_tail_n8<3>(sp1, bt1, g8, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                    }
                }
            }
        }
        __syncthreads();

        // st == 2: reads s_mid[slot(d1, 0..7, d0)] (constant +1024 B stride!), halfshift E2M6 out
        {
            const uint2 af0 = s_a_flat[256u | lane_id], af1 = s_a_flat[288u | lane_id];
            const uint2 af2 = s_a_flat[320u | lane_id], af3 = s_a_flat[352u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d1_w   = w_lo2_s1 | sub;
                const uint32_t d_base = (x_lo << 9) | (d0_w << 6) | (d1_w << 3);
                const uint32_t* lp    = lut_e4_packed + (d_base | g);
                uint32_t sdp_off      = s_mid_base + (swiz_b3_3s((d1_w << 6) | d0_w, g) << 4);
                uint32_t w = v18_ld_lut(lp); lp += (1u << 17);
                uint4 dp;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += (1u << 17);
                    const uint32_t dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dpz, dpz, 0x1010), __byte_perm(dpz, dpz, 0x3232));
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dpw, dpw, 0x1010), __byte_perm(dpw, dpw, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.z, dp.z, 0x1010), __byte_perm(dp.z, dp.z, 0x3232));
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.w, dp.w, 0x1010), __byte_perm(dp.w, dp.w, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
                }
                const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
                const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
                mh0 = v18_h2_min(mh0, v18_h2_min(h0.x, h1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(h0.y, h1.y));
                mh2 = v18_h2_min(mh2, v18_h2_min(h0.z, h1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(h0.w, h1.w));
                const uint64_t pel = v13_l2_policy_evict_last();
                st_dp_na_el_u64(&dp_out[(size_t)(d_base | n0) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
                st_dp_na_el_u64(&dp_out[(size_t)(d_base | n1) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
                uint8_t* const sp0 = s_bp_flat[4];
                if (sp0 != nullptr) {
                    const uint32_t g8  = d_base >> 3;
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                    uint8_t* const sp1 = s_bp_flat[5];
                    if (sp1 != nullptr) {
                        if (pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                        else     flush_bp_v13_planar_tail_n8<3>(sp1, bt1, g8, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                    }
                }
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Wave 6 M-Split: x_lo = 240..255 across 32 CTAs (half=0: 0..31, half=1: 32..63)
    // ------------------------------------------------------------------------
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        const uint32_t x_lo   = full_end + (blockIdx.x >> 1);
        const uint32_t half   = blockIdx.x & 1u;
        const uint32_t a_half = half << 6;
        const uint32_t* dp_in_u32  = reinterpret_cast<const uint32_t*>(dp_in);
        uint32_t*       dp_out_u32 = reinterpret_cast<uint32_t*>(dp_out);
        uint2* const    s_mid_u2   = reinterpret_cast<uint2*>(s_mid);
        const uint32_t  g2_bit     = (g & 2u) << 2;
        constexpr size_t DP_STEP_U32 = (size_t)(1u << 14) * 16u;

        // st == 0 (2 QMMAs)
        {
            const uint2 af0 = s_a_flat[a_half | lane_id], af1 = s_a_flat[a_half | 32u | lane_id];
            const uint32_t b_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
                const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
                const uint32_t* lp    = lut_e4_packed + (d_base | g);
                const uint32_t* dp_p  = dp_in_u32 + (size_t)s0_b * 16u + (g << 1) + half;
                uint32_t w   = v18_ld_lut(lp); lp += (1u << 17);
                uint32_t dpx = v18_ld_dp_na_u32(dp_p); dp_p += DP_STEP_U32;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += (1u << 17);
                    const uint32_t dw = dpx;
                    dpx = v18_ld_dp_na_u32(dp_p); dp_p += DP_STEP_U32;
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dw,0u,0x4040u)*16u+BH2_3, __byte_perm(dw,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dw,0u,0x4242u)*16u+BH2_3, __byte_perm(dw,0u,0x4343u)*16u+BH2_3);
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, __byte_perm(dpx,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, __byte_perm(dpx,0u,0x4343u)*16u+BH2_3);
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                }
                const uint32_t sl_base = (b_w << 6) | (c_w << 3);
                s_mid_u2[swiz_b3_3s_u2(sl_base | n0, g)] = make_uint2(
                    (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u);
                s_mid_u2[swiz_b3_3s_u2(sl_base | n1, g)] = make_uint2(
                    (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u);
                uint8_t* const sp = s_bp_flat[half];
                if (sp != nullptr) {
                    const uint64_t pef = v13_l2_policy_evict_first();
                    if (half == 0u || pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, s0_b, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                    else                   flush_bp_v13_planar_tail_n8<3>(sp, bt1, s0_b, b01_0, b23_0, b01_1, b23_1, g, t_in, pef);
                }
            }
        }
        __syncthreads();

        // st == 1 IN-PLACE (2 QMMAs)
        {
            const uint2 af0 = s_a_flat[128u | a_half | lane_id], af1 = s_a_flat[128u | a_half | 32u | lane_id];
            const uint32_t c_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d0_w   = w_lo2_s1 | sub;
                const uint32_t d_base = (c_w << 14) | (x_lo << 6) | (d0_w << 3);
                const uint32_t* lp    = lut_e4_packed + (d_base | g);
                const uint32_t s_cd   = s_mid_base + (((c_w << 7) | (d0_w << 4) | g2_bit) << 3);
                const uint32_t gd0    = g ^ d0_w;
                uint32_t w = v18_ld_lut(lp); lp += (1u << 17);
                uint2 dp;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + (gd0 << 3)));
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t bi = 0u; bi < 7u; ++bi) {
                    const uint32_t ks  = bi | (bi << 16);
                    const uint32_t nxt = bi + 1u;
                    const uint32_t b0  = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += (1u << 17);
                    const uint32_t dpx = dp.x, dpy = dp.y;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + (nxt << 13) + ((gd0 ^ nxt) << 3)));
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                }
                __syncwarp();
                const uint32_t cd_lo = (c_w << 3) | d0_w;
                s_mid_u2[swiz_b3_3s_u2((n0 << 6) | cd_lo, g)] = make_uint2(
                    (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u);
                s_mid_u2[swiz_b3_3s_u2((n1 << 6) | cd_lo, g)] = make_uint2(
                    (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u);
                uint8_t* const sp = s_bp_flat[2u + half];
                if (sp != nullptr) {
                    const uint32_t g8  = d_base >> 3;
                    const uint64_t pef = v13_l2_policy_evict_first();
                    if (half == 0u || pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                    else                   flush_bp_v13_planar_tail_n8<3>(sp, bt1, g8, b01_0, b23_0, b01_1, b23_1, g, t_in, pef);
                }
            }
        }
        __syncthreads();

        // st == 2 (2 QMMAs, constant +1024 B stride)
        {
            const uint2 af0 = s_a_flat[256u | a_half | lane_id], af1 = s_a_flat[256u | a_half | 32u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d1_w   = w_lo2_s1 | sub;
                const uint32_t d_base = (x_lo << 9) | (d0_w << 6) | (d1_w << 3);
                const uint32_t* lp    = lut_e4_packed + (d_base | g);
                uint32_t sdp_off      = s_mid_base + (swiz_b3_3s_u2((d1_w << 6) | d0_w, g) << 3);
                uint32_t w = v18_ld_lut(lp); lp += (1u << 17);
                uint2 dp;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += (1u << 17);
                    const uint32_t dpx = dp.x, dpy = dp.y;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                }
                const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410), h0y = __byte_perm(b01_1, b23_1, 0x5410);
                const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632), h1y = __byte_perm(b01_1, b23_1, 0x7632);
                if (half == 0u) {
                    mh0 = v18_h2_min(mh0, v18_h2_min(h0x, h1x)); mh1 = v18_h2_min(mh1, v18_h2_min(h0y, h1y));
                } else {
                    mh2 = v18_h2_min(mh2, v18_h2_min(h0x, h1x)); mh3 = v18_h2_min(mh3, v18_h2_min(h0y, h1y));
                }
                const uint64_t pel = v13_l2_policy_evict_last();
                st_dp_na_el_u32(&dp_out_u32[(size_t)(d_base | n0) * 16u + (g << 1) + half], v18_h2pair_halfshift_to_e2m6<3>(h0x, h0y), pel);
                st_dp_na_el_u32(&dp_out_u32[(size_t)(d_base | n1) * 16u + (g << 1) + half], v18_h2pair_halfshift_to_e2m6<3>(h1x, h1y), pel);
                uint8_t* const sp = s_bp_flat[4u + half];
                if (sp != nullptr) {
                    const uint32_t g8  = d_base >> 3;
                    const uint64_t pef = v13_l2_policy_evict_first();
                    if (half == 0u || pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                    else                   flush_bp_v13_planar_tail_n8<3>(sp, bt1, g8, b01_0, b23_0, b01_1, b23_1, g, t_in, pef);
                }
            }
        }
        __syncthreads();
    }

    mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = v18_h2u4_halfshift_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __noinline__ void v18_nt_b3_qmma_bwd_3s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ lut_e4_packed,
    const uint32_t* __restrict__ s_n2_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const* __restrict__ s_bp_flat,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane_id    = tid & 31u;
    const uint32_t g          = lane_id >> 2;
    const uint32_t t_in       = lane_id & 3u;
    const bool     is_t2      = (t_in == 2u);
    const uint32_t n0         = t_in << 1;
    const uint32_t n1         = n0 | 1u;
    const uint32_t s_n2_off   = (uint32_t)__cvta_generic_to_shared(s_n2_e4);
    const uint32_t s_mid_base = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t bp_off     = (t_in << 3) | g;
    const uint32_t w_hi3      = warp_id >> 2;
    const uint32_t w_lo2_s1   = (warp_id & 3u) << 1;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;

    const uint32_t rem_items = 256u % gridDim.x;
    const bool     do_msplit = (rem_items > 0u) && ((rem_items << 1) <= gridDim.x);
    const uint32_t full_end  = do_msplit ? (256u - rem_items) : 256u;

    // ------------------------------------------------------------------------
    // Waves 1..5: Full M=64 (x_mid = 0..239 for gridDim.x==48)
    // ------------------------------------------------------------------------
    #pragma unroll 1
    for (uint32_t x_mid = blockIdx.x; x_mid < full_end; x_mid += gridDim.x) {
        // st == 0: dp_in[(x_mid,d0,d1,y)] -> s_mid[slot(d1,d0,c)]
        {
            const uint2 af0 = s_a_flat[lane_id],       af1 = s_a_flat[32u | lane_id];
            const uint2 af2 = s_a_flat[64u | lane_id], af3 = s_a_flat[96u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d1_w   = w_lo2_s1 | sub;
                const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
                const uint32_t* lp    = lut_e4_packed + ((g << 17) | s_base);
                const uint2*    dp_p  = dp_in + (size_t)s_base * 8u + g;
                uint32_t w = v18_ld_lut(lp); lp += 1u;
                uint2   dp = v18_ld_dp_na_u64(dp_p); dp_p += 8u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += 1u;
                    const uint32_t dpx = dp.x, dpy = dp.y;
                    dp = v18_ld_dp_na_u64(dp_p); dp_p += 8u;
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, __byte_perm(dpx,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, __byte_perm(dpx,0u,0x4343u)*16u+BH2_3);
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dpy,0u,0x4040u)*16u+BH2_3, __byte_perm(dpy,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dpy,0u,0x4242u)*16u+BH2_3, __byte_perm(dpy,0u,0x4343u)*16u+BH2_3);
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.x,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4343u)*16u+BH2_3);
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.y,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.y,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4343u)*16u+BH2_3);
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
                }
                const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
                s_mid[swiz_b3_3s(sl_base | n0, g)] = make_uint4(
                    (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_2, b23_2, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_3, b23_3, 0x5410) & M_KEEP3) | 0x00040004u);
                s_mid[swiz_b3_3s(sl_base | n1, g)] = make_uint4(
                    (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_2, b23_2, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_3, b23_3, 0x7632) & M_KEEP3) | 0x00040004u);
                const uint32_t g8  = (x_mid << 6) | (d0_w << 3) | d1_w;
                const uint64_t pef = v13_l2_policy_evict_first();
                uint8_t* const sp0 = s_bp_flat[0];
                uint8_t* const sp1 = s_bp_flat[1];
                if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
            }
        }
        __syncthreads();

        // st == 1 (IN-PLACE!): reads s_mid[slot(0..7, d0, c)], overwrites s_mid[slot(b, d0, c)]
        {
            const uint2 af0 = s_a_flat[128u | lane_id], af1 = s_a_flat[160u | lane_id];
            const uint2 af2 = s_a_flat[192u | lane_id], af3 = s_a_flat[224u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t e_init = (g << 17) | (c_w << 14) | (x_mid << 6) | (d0_w << 3);
                const uint32_t* lp    = lut_e4_packed + e_init;
                const uint32_t s_dc   = s_mid_base + (((d0_w << 6) | (c_w << 3)) << 4);
                const uint32_t gc     = g ^ c_w;
                uint32_t w = v18_ld_lut(lp); lp += 1u;
                uint4 cur;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(s_dc + (gc << 4)));
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t d1_i = 0u; d1_i < 7u; ++d1_i) {
                    const uint32_t ks  = d1_i | (d1_i << 16);
                    const uint32_t nxt = d1_i + 1u;
                    const uint32_t b0  = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += 1u;
                    const uint32_t cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(s_dc + (nxt << 13) + ((gc ^ nxt) << 4)));
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cz, cz, 0x1010), __byte_perm(cz, cz, 0x3232));
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cw, cw, 0x1010), __byte_perm(cw, cw, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010), __byte_perm(cur.z, cur.z, 0x3232));
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010), __byte_perm(cur.w, cur.w, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
                }
                __syncwarp();
                const uint32_t dc_lo = (d0_w << 3) | c_w;
                s_mid[swiz_b3_3s((n0 << 6) | dc_lo, g)] = make_uint4(
                    (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_2, b23_2, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_3, b23_3, 0x5410) & M_KEEP3) | 0x00040004u);
                s_mid[swiz_b3_3s((n1 << 6) | dc_lo, g)] = make_uint4(
                    (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_2, b23_2, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_3, b23_3, 0x7632) & M_KEEP3) | 0x00040004u);
                const uint32_t g8  = (c_w << 11) | (x_mid << 3) | d0_w;
                const uint64_t pef = v13_l2_policy_evict_first();
                uint8_t* const sp0 = s_bp_flat[2];
                uint8_t* const sp1 = s_bp_flat[3];
                if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
            }
        }
        __syncthreads();

        // st == 2: reads s_mid[slot(b, 0..7, c)] (constant +1024 B stride!), halfshift E2M6 / fused IS_LAST DP_tot!
        {
            const uint2 af0 = s_a_flat[256u | lane_id], af1 = s_a_flat[288u | lane_id];
            const uint2 af2 = s_a_flat[320u | lane_id], af3 = s_a_flat[352u | lane_id];
            const uint32_t b_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t e_init = (g << 17) | (b_w << 14) | (c_w << 11) | (x_mid << 3);
                const uint32_t* lp    = lut_e4_packed + e_init;
                uint32_t sdp_off      = s_mid_base + (swiz_b3_3s((b_w << 6) | c_w, g) << 4);
                uint32_t w = v18_ld_lut(lp); lp += 1u;
                uint4 cur;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += 1u;
                    const uint32_t cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cz, cz, 0x1010), __byte_perm(cz, cz, 0x3232));
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cw, cw, 0x1010), __byte_perm(cw, cw, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                    v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010), __byte_perm(cur.z, cur.z, 0x3232));
                    v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010), __byte_perm(cur.w, cur.w, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                    b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                    b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
                }
                const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
                const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
                const uint32_t g8  = (b_w << 11) | (c_w << 8) | x_mid;
                const uint32_t st0 = (n0 << 14) | g8;
                const uint32_t st1 = (n1 << 14) | g8;
                const uint64_t pel = v13_l2_policy_evict_last();
                if constexpr (IS_LAST) {
                    const uint2 dpf0 = v18_ld_dp_na_u64(&dp_f_in[(size_t)st0 * 8u + g]);
                    const uint2 dpf1 = v18_ld_dp_na_u64(&dp_f_in[(size_t)st1 * 8u + g]);
                    uint4 t0, t1;
                    st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h0, dpf0, t0), pel);
                    st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h1, dpf1, t1), pel);
                    mh0 = v18_h2_min(mh0, v18_h2_min(t0.x, t1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(t0.y, t1.y));
                    mh2 = v18_h2_min(mh2, v18_h2_min(t0.z, t1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(t0.w, t1.w));
                } else {
                    st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
                    st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
                    mh0 = v18_h2_min(mh0, v18_h2_min(h0.x, h1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(h0.y, h1.y));
                    mh2 = v18_h2_min(mh2, v18_h2_min(h0.z, h1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(h0.w, h1.w));
                }
                const uint64_t pef = v13_l2_policy_evict_first();
                uint8_t* const sp0 = s_bp_flat[4];
                uint8_t* const sp1 = s_bp_flat[5];
                if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Wave 6 M-Split: x_mid = 240..255 across 32 CTAs (half=0: 0..31, half=1: 32..63)
    // ------------------------------------------------------------------------
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        const uint32_t x_mid  = full_end + (blockIdx.x >> 1);
        const uint32_t half   = blockIdx.x & 1u;
        const uint32_t a_half = half << 6;
        const uint32_t* dp_in_u32  = reinterpret_cast<const uint32_t*>(dp_in);
        const uint32_t* dp_f_u32   = reinterpret_cast<const uint32_t*>(dp_f_in);
        uint32_t*       dp_out_u32 = reinterpret_cast<uint32_t*>(dp_out);
        uint2* const    s_mid_u2   = reinterpret_cast<uint2*>(s_mid);
        const uint32_t  g2_bit     = (g & 2u) << 2;

        // st == 0 (2 QMMAs)
        {
            const uint2 af0 = s_a_flat[a_half | lane_id], af1 = s_a_flat[a_half | 32u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d1_w   = w_lo2_s1 | sub;
                const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
                const uint32_t* lp    = lut_e4_packed + ((g << 17) | s_base);
                const uint32_t* dp_p  = dp_in_u32 + (size_t)s_base * 16u + (g << 1) + half;
                uint32_t w   = v18_ld_lut(lp); lp += 1u;
                uint32_t dpx = v18_ld_dp_na_u32(dp_p); dp_p += 16u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += 1u;
                    const uint32_t dw = dpx;
                    dpx = v18_ld_dp_na_u32(dp_p); dp_p += 16u;
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dw,0u,0x4040u)*16u+BH2_3, __byte_perm(dw,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dw,0u,0x4242u)*16u+BH2_3, __byte_perm(dw,0u,0x4343u)*16u+BH2_3);
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, __byte_perm(dpx,0u,0x4141u)*16u+BH2_3);
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, __byte_perm(dpx,0u,0x4343u)*16u+BH2_3);
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                }
                const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
                s_mid_u2[swiz_b3_3s_u2(sl_base | n0, g)] = make_uint2(
                    (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u);
                s_mid_u2[swiz_b3_3s_u2(sl_base | n1, g)] = make_uint2(
                    (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u);
                uint8_t* const sp = s_bp_flat[half];
                if (sp != nullptr) {
                    const uint32_t g8  = (x_mid << 6) | (d0_w << 3) | d1_w;
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                }
            }
        }
        __syncthreads();

        // st == 1 IN-PLACE (2 QMMAs)
        {
            const uint2 af0 = s_a_flat[128u | a_half | lane_id], af1 = s_a_flat[128u | a_half | 32u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t e_init = (g << 17) | (c_w << 14) | (x_mid << 6) | (d0_w << 3);
                const uint32_t* lp    = lut_e4_packed + e_init;
                const uint32_t s_dc   = s_mid_base + (((d0_w << 7) | (c_w << 4) | g2_bit) << 3);
                const uint32_t gc     = g ^ c_w;
                uint32_t w = v18_ld_lut(lp); lp += 1u;
                uint2 cur;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + (gc << 3)));
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t d1_i = 0u; d1_i < 7u; ++d1_i) {
                    const uint32_t ks  = d1_i | (d1_i << 16);
                    const uint32_t nxt = d1_i + 1u;
                    const uint32_t b0  = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += 1u;
                    const uint32_t cx = cur.x, cy = cur.y;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + (nxt << 13) + ((gc ^ nxt) << 3)));
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                }
                __syncwarp();
                const uint32_t dc_lo = (d0_w << 3) | c_w;
                s_mid_u2[swiz_b3_3s_u2((n0 << 6) | dc_lo, g)] = make_uint2(
                    (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u);
                s_mid_u2[swiz_b3_3s_u2((n1 << 6) | dc_lo, g)] = make_uint2(
                    (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                    (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u);
                uint8_t* const sp = s_bp_flat[2u + half];
                if (sp != nullptr) {
                    const uint32_t g8  = (c_w << 11) | (x_mid << 3) | d0_w;
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                }
            }
        }
        __syncthreads();

        // st == 2 (2 QMMAs, constant +1024 B stride + fused IS_LAST!)
        {
            const uint2 af0 = s_a_flat[256u | a_half | lane_id], af1 = s_a_flat[256u | a_half | 32u | lane_id];
            const uint32_t b_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t e_init = (g << 17) | (b_w << 14) | (c_w << 11) | (x_mid << 3);
                const uint32_t* lp    = lut_e4_packed + e_init;
                uint32_t sdp_off      = s_mid_base + (swiz_b3_3s_u2((b_w << 6) | c_w, g) << 3);
                uint32_t w = v18_ld_lut(lp); lp += 1u;
                uint2 cur;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    w = v18_ld_lut(lp); lp += 1u;
                    const uint32_t cx = cur.x, cy = cur.y;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
                    sdp_off += 1024u;
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                }
                {
                    const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                    uint32_t d0a, d1a, d0b, d1b;
                    v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                    v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                    b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                    b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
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
                    const uint32_t dpf0 = v18_ld_dp_na_u32(&dp_f_u32[idx0]);
                    const uint32_t dpf1 = v18_ld_dp_na_u32(&dp_f_u32[idx1]);
                    uint32_t t0x, t0y, t1x, t1y;
                    st_dp_na_el_u32(&dp_out_u32[idx0], v18_bwd_fuse_last_dp_tot_halfshift_u2<3>(h0x, h0y, dpf0, t0x, t0y), pel);
                    st_dp_na_el_u32(&dp_out_u32[idx1], v18_bwd_fuse_last_dp_tot_halfshift_u2<3>(h1x, h1y, dpf1, t1x, t1y), pel);
                    if (half == 0u) {
                        mh0 = v18_h2_min(mh0, v18_h2_min(t0x, t1x)); mh1 = v18_h2_min(mh1, v18_h2_min(t0y, t1y));
                    } else {
                        mh2 = v18_h2_min(mh2, v18_h2_min(t0x, t1x)); mh3 = v18_h2_min(mh3, v18_h2_min(t0y, t1y));
                    }
                } else {
                    st_dp_na_el_u32(&dp_out_u32[idx0], v18_h2pair_halfshift_to_e2m6<3>(h0x, h0y), pel);
                    st_dp_na_el_u32(&dp_out_u32[idx1], v18_h2pair_halfshift_to_e2m6<3>(h1x, h1y), pel);
                    if (half == 0u) {
                        mh0 = v18_h2_min(mh0, v18_h2_min(h0x, h1x)); mh1 = v18_h2_min(mh1, v18_h2_min(h0y, h1y));
                    } else {
                        mh2 = v18_h2_min(mh2, v18_h2_min(h0x, h1x)); mh3 = v18_h2_min(mh3, v18_h2_min(h0y, h1y));
                    }
                }
                uint8_t* const sp = s_bp_flat[4u + half];
                if (sp != nullptr) {
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                }
            }
        }
        __syncthreads();
    }

    mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = IS_LAST ? v16_tot2b_h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3))
                                 : v18_h2u4_halfshift_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}

// ============================================================================
// Section 4B: Track A B=3 2-Step Fallback (4x256 Sub-CTAs, odd-mod-3 steps!)
// ============================================================================

__device__ __noinline__ void v18_nt_b3_qmma_fwd_2s_core(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint32_t s_dyn_off,
    uint32_t s_a_off,
    uint32_t s_n2_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_sp_off,
    uint32_t pk1_bt1)
{
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t g       = lane_id >> 2;
    const uint32_t t_in    = lane_id & 3u;
    const bool     is_t2   = (t_in == 2u);
    const uint32_t n0      = t_in << 1;
    const uint32_t n1      = n0 | 1u;

    const uint32_t x_sub   = __shfl_sync(0xFFFFFFFFu, warp_id >> 3, 0);
    const uint32_t w_idx   = warp_id & 7u;
    const uint32_t sub_bar = x_sub + 1u;
    const uint32_t sub_id  = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_str = gridDim.x << 2;
    const uint32_t s_mid_o = s_dyn_off + (x_sub << 13); // 512 uint4s = 8192 B per sub-CTA
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr size_t   DP_STEP = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    #pragma unroll 1
    for (uint32_t x_lo = sub_id; x_lo < 2048u; x_lo += sub_str) {
        // st == 0
        {
            const uint2 af0 = v18_lds_u64(s_a_off + (lane_id << 3));
            const uint2 af1 = v18_lds_u64(s_a_off + ((32u | lane_id) << 3));
            const uint2 af2 = v18_lds_u64(s_a_off + ((64u | lane_id) << 3));
            const uint2 af3 = v18_lds_u64(s_a_off + ((96u | lane_id) << 3));
            const uint32_t d_base = (w_idx << 14) | (x_lo << 3);
            const uint32_t s0_b   = (w_idx << 11) | x_lo;
            const uint32_t* lp    = g_q7x_lut_e4 + (d_base | g);
            const uint2*    dp_p  = dp_in + (size_t)s0_b * 8u + g;
            uint32_t w = v18_ld_lut(lp); lp += (1u << 17);
            uint2   dp = v18_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
            uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
            uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                w = v18_ld_lut(lp); lp += (1u << 17);
                const uint32_t dpx = dp.x, dpy = dp.y;
                dp = v18_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, __byte_perm(dpx,0u,0x4141u)*16u+BH2_3);
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, __byte_perm(dpx,0u,0x4343u)*16u+BH2_3);
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dpy,0u,0x4040u)*16u+BH2_3, __byte_perm(dpy,0u,0x4141u)*16u+BH2_3);
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dpy,0u,0x4242u)*16u+BH2_3, __byte_perm(dpy,0u,0x4343u)*16u+BH2_3);
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4141u)*16u+BH2_3);
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.x,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4343u)*16u+BH2_3);
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.y,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4141u)*16u+BH2_3);
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.y,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4343u)*16u+BH2_3);
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint32_t m_b = w_idx << 3;
            v18_sts_u128(s_mid_o + (swiz_col(m_b + n0, g) << 4), make_uint4(
                (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_2, b23_2, 0x5410) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_3, b23_3, 0x5410) & M_KEEP3) | 0x00040004u));
            v18_sts_u128(s_mid_o + (swiz_col(m_b + n1, g) << 4), make_uint4(
                (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_2, b23_2, 0x7632) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_3, b23_3, 0x7632) & M_KEEP3) | 0x00040004u));
            uint8_t* const sp0_0 = v18_lds_ptr(s_bp_sp_off);
            if (sp0_0 != nullptr) {
                const uint32_t bp_off = (t_in << 3) | g;
                const uint64_t pef    = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_0) + bp_off, s0_b, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                uint8_t* const sp0_1 = v18_lds_ptr(s_bp_sp_off + 8u);
                if (sp0_1 != nullptr) {
                    if (pk1_bt1 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_1) + bp_off, s0_b, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                    else               flush_bp_v13_planar_tail_n8<3>(sp0_1, pk1_bt1 & 0xFFFFu, s0_b, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                }
            }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");

        // st == 1
        {
            const uint2 af0 = v18_lds_u64(s_a_off + ((128u | lane_id) << 3));
            const uint2 af1 = v18_lds_u64(s_a_off + ((160u | lane_id) << 3));
            const uint2 af2 = v18_lds_u64(s_a_off + ((192u | lane_id) << 3));
            const uint2 af3 = v18_lds_u64(s_a_off + ((224u | lane_id) << 3));
            const uint32_t d_base = (x_lo << 6) | (w_idx << 3);
            const uint32_t* lp    = g_q7x_lut_e4 + (d_base | g);
            uint32_t sdp_off      = s_mid_o + (swiz_col(w_idx, g) << 4);
            uint32_t w = v18_ld_lut(lp); lp += (1u << 17);
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
            uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
            uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                w = v18_ld_lut(lp); lp += (1u << 17);
                const uint32_t dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dpz, dpz, 0x1010), __byte_perm(dpz, dpz, 0x3232));
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dpw, dpw, 0x1010), __byte_perm(dpw, dpw, 0x3232));
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.z, dp.z, 0x1010), __byte_perm(dp.z, dp.z, 0x3232));
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.w, dp.w, 0x1010), __byte_perm(dp.w, dp.w, 0x3232));
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            mh0 = v18_h2_min(mh0, v18_h2_min(h0.x, h1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(h0.y, h1.y));
            mh2 = v18_h2_min(mh2, v18_h2_min(h0.z, h1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(h0.w, h1.w));
            const uint64_t pel = v13_l2_policy_evict_last();
            st_dp_na_el_u64(&dp_out[(size_t)(d_base + n0) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
            st_dp_na_el_u64(&dp_out[(size_t)(d_base + n1) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
            uint8_t* const sp1_0 = v18_lds_ptr(s_bp_sp_off + 32u);
            if (sp1_0 != nullptr) {
                const uint32_t bp_off = (t_in << 3) | g;
                const uint64_t pef    = v13_l2_policy_evict_first();
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_0) + bp_off, d_base >> 3, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                uint8_t* const sp1_1 = v18_lds_ptr(s_bp_sp_off + 40u);
                if (sp1_1 != nullptr) {
                    if (pk1_bt1 >> 16) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_1) + bp_off, d_base >> 3, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                    else               flush_bp_v13_planar_tail_n8<3>(sp1_1, pk1_bt1 & 0xFFFFu, d_base >> 3, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                }
            }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }

    mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = v18_h2u4_halfshift_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        v18_atom_min_s32(s_lm_mq_off + ((g      ) << 2),  em.x        & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g +  8u) << 2), (em.x >>  8) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 16u) << 2), (em.x >> 16) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 24u) << 2), (em.x >> 24) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 32u) << 2),  em.y        & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 40u) << 2), (em.y >>  8) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 48u) << 2), (em.y >> 16) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 56u) << 2), (em.y >> 24) & 0xFFu);
    }
}

__device__ __forceinline__ void v18_nt_b3_qmma_fwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ lut_e4_packed,
    const uint32_t* __restrict__ s_n2_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint8_t* __restrict__ s_bp_pack,
    const uint32_t* __restrict__ s_bp_bt)
{
    (void)lut_e4_packed;
    v18_nt_b3_qmma_fwd_2s_core(
        dp_in, dp_out,
        (uint32_t)__cvta_generic_to_shared(s_dyn_smem),
        (uint32_t)__cvta_generic_to_shared(s_a_flat),
        (uint32_t)__cvta_generic_to_shared(s_n2_e4),
        (uint32_t)__cvta_generic_to_shared(s_lm_mq),
        (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]),
        (((uint32_t)s_bp_pack[1]) << 16) | (s_bp_bt[1] & 0xFFFFu));
}

template <bool IS_LAST = false>
__device__ __noinline__ void v18_nt_b3_qmma_bwd_2s_core(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint32_t s_dyn_off,
    uint32_t s_a_off,
    uint32_t s_n2_off,
    uint32_t s_lm_mq_off,
    uint32_t s_bp_sp_off,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t g       = lane_id >> 2;
    const uint32_t t_in    = lane_id & 3u;
    const bool     is_t2   = (t_in == 2u);
    const uint32_t n0      = t_in << 1;
    const uint32_t n1      = n0 | 1u;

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
        // st == 0
        {
            const uint2 af0 = v18_lds_u64(s_a_off + (lane_id << 3));
            const uint2 af1 = v18_lds_u64(s_a_off + ((32u | lane_id) << 3));
            const uint2 af2 = v18_lds_u64(s_a_off + ((64u | lane_id) << 3));
            const uint2 af3 = v18_lds_u64(s_a_off + ((96u | lane_id) << 3));
            const uint32_t s_base = (x_mid << 6) | (w_idx << 3);
            const uint32_t* lp    = g_q7x_lut_e4 + ((g << 17) | s_base);
            const uint2*    dp_p  = dp_in + (size_t)s_base * 8u + g;
            uint32_t w = v18_ld_lut(lp); lp += 1u;
            uint2   dp = v18_ld_dp_na_u64(dp_p); dp_p += 8u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
            uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
            uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                w = v18_ld_lut(lp); lp += 1u;
                const uint32_t dpx = dp.x, dpy = dp.y;
                dp = v18_ld_dp_na_u64(dp_p); dp_p += 8u;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_3, __byte_perm(dpx,0u,0x4141u)*16u+BH2_3);
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_3, __byte_perm(dpx,0u,0x4343u)*16u+BH2_3);
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dpy,0u,0x4040u)*16u+BH2_3, __byte_perm(dpy,0u,0x4141u)*16u+BH2_3);
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dpy,0u,0x4242u)*16u+BH2_3, __byte_perm(dpy,0u,0x4343u)*16u+BH2_3);
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4141u)*16u+BH2_3);
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.x,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.x,0u,0x4343u)*16u+BH2_3);
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.y,0u,0x4040u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4141u)*16u+BH2_3);
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.y,0u,0x4242u)*16u+BH2_3, __byte_perm(dp.y,0u,0x4343u)*16u+BH2_3);
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint32_t r0 = (w_idx << 3) | n0, r1 = (w_idx << 3) | n1;
            v18_sts_u128(s_mid_o + (swiz_col(r0, g) << 4), make_uint4(
                (__byte_perm(b01_0, b23_0, 0x5410) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_1, b23_1, 0x5410) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_2, b23_2, 0x5410) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_3, b23_3, 0x5410) & M_KEEP3) | 0x00040004u));
            v18_sts_u128(s_mid_o + (swiz_col(r1, g) << 4), make_uint4(
                (__byte_perm(b01_0, b23_0, 0x7632) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_1, b23_1, 0x7632) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_2, b23_2, 0x7632) & M_KEEP3) | 0x00040004u,
                (__byte_perm(b01_3, b23_3, 0x7632) & M_KEEP3) | 0x00040004u));
            const uint32_t g8     = (x_mid << 3) | w_idx;
            const uint32_t bp_off = (t_in << 3) | g;
            const uint64_t pef    = v13_l2_policy_evict_first();
            uint8_t* const sp0_0  = v18_lds_ptr(s_bp_sp_off);
            uint8_t* const sp0_1  = v18_lds_ptr(s_bp_sp_off + 8u);
            if (sp0_0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            if (sp0_1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");

        // st == 1
        {
            const uint2 af0 = v18_lds_u64(s_a_off + ((128u | lane_id) << 3));
            const uint2 af1 = v18_lds_u64(s_a_off + ((160u | lane_id) << 3));
            const uint2 af2 = v18_lds_u64(s_a_off + ((192u | lane_id) << 3));
            const uint2 af3 = v18_lds_u64(s_a_off + ((224u | lane_id) << 3));
            const uint32_t e_init = (g << 17) | (w_idx << 14) | (x_mid << 3);
            const uint32_t* lp    = g_q7x_lut_e4 + e_init;
            uint32_t sdp_off      = s_mid_o + (swiz_col(w_idx, g) << 4);
            uint32_t w = v18_ld_lut(lp); lp += 1u;
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
            uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
            uint32_t b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                w = v18_ld_lut(lp); lp += 1u;
                const uint32_t cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cz, cz, 0x1010), __byte_perm(cz, cz, 0x3232));
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cw, cw, 0x1010), __byte_perm(cw, cw, 0x3232));
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP3));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP3));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP3));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP3));
            }
            {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010), __byte_perm(cur.z, cur.z, 0x3232));
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010), __byte_perm(cur.w, cur.w, 0x3232));
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t g8  = (w_idx << 11) | x_mid;
            const uint32_t st0 = (n0 << 14) | g8;
            const uint32_t st1 = (n1 << 14) | g8;
            const uint64_t pel = v13_l2_policy_evict_last();
            if constexpr (IS_LAST) {
                const uint2 dpf0 = v18_ld_dp_na_u64(&dp_f_in[(size_t)st0 * 8u + g]);
                const uint2 dpf1 = v18_ld_dp_na_u64(&dp_f_in[(size_t)st1 * 8u + g]);
                uint4 t0, t1;
                st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h0, dpf0, t0), pel);
                st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<3>(h1, dpf1, t1), pel);
                mh0 = v18_h2_min(mh0, v18_h2_min(t0.x, t1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(t0.y, t1.y));
                mh2 = v18_h2_min(mh2, v18_h2_min(t0.z, t1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(t0.w, t1.w));
            } else {
                st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
                st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
                mh0 = v18_h2_min(mh0, v18_h2_min(h0.x, h1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(h0.y, h1.y));
                mh2 = v18_h2_min(mh2, v18_h2_min(h0.z, h1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(h0.w, h1.w));
            }
            const uint32_t bp_off = (t_in << 3) | g;
            const uint64_t pef    = v13_l2_policy_evict_first();
            uint8_t* const sp1_0  = v18_lds_ptr(s_bp_sp_off + 32u);
            uint8_t* const sp1_1  = v18_lds_ptr(s_bp_sp_off + 40u);
            if (sp1_0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            if (sp1_1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }

    mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = IS_LAST ? v16_tot2b_h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3))
                                 : v18_h2u4_halfshift_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        v18_atom_min_s32(s_lm_mq_off + ((g      ) << 2),  em.x        & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g +  8u) << 2), (em.x >>  8) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 16u) << 2), (em.x >> 16) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 24u) << 2), (em.x >> 24) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 32u) << 2),  em.y        & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 40u) << 2), (em.y >>  8) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 48u) << 2), (em.y >> 16) & 0xFFu);
        v18_atom_min_s32(s_lm_mq_off + ((g + 56u) << 2), (em.y >> 24) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __forceinline__ void v18_nt_b3_qmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ lut_e4_packed,
    const uint32_t* __restrict__ s_n2_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint2* __restrict__ dp_f_in = nullptr)
{
    (void)lut_e4_packed;
    v18_nt_b3_qmma_bwd_2s_core<IS_LAST>(
        dp_in, dp_out,
        (uint32_t)__cvta_generic_to_shared(s_dyn_smem),
        (uint32_t)__cvta_generic_to_shared(s_a_flat),
        (uint32_t)__cvta_generic_to_shared(s_n2_e4),
        (uint32_t)__cvta_generic_to_shared(s_lm_mq),
        (uint32_t)__cvta_generic_to_shared(&s_bp_sp[0][0]),
        dp_f_in);
}

// ============================================================================
// Section 4C: Track A B=4 2-Step Forward & Backward QMMA.16816
//   - st==0: EXACT FP16 argmin (unshifted, stamp_shift_add = 0.0f)
//   - st==1: +0.5 4-bit LSB stamp (0xFFF0, stamp_shift_add = +0.5f)
//   - 4M n2-embedded LUT via __ldg() (0 POPC, 0 SHFL, 0 R2UR, 0 spills!)
// ============================================================================

__device__ __noinline__ void v18_nt_b4_qmma_fwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ lut_e4_packed,
    const uint32_t* __restrict__ s_n2_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint8_t* __restrict__ s_bp_pack,
    const uint32_t* __restrict__ s_bp_bt,
    uint32_t W_loc)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const bool     is_t2    = (t_in == 2u);
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t s_n2_off = (uint32_t)__cvta_generic_to_shared(s_n2_e4);
    const uint32_t s_st1_b  = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(w_e, g)]);
    constexpr size_t   DP_STEP = (size_t)(1u << 12) * 8u;
    constexpr uint32_t BH2_4   = v13_e2m6_bias_h2<4>();
    constexpr uint32_t M_KEEP4 = 0xFFF0FFF0u;
    const uint32_t total_items = W_loc * 256u;
    uint32_t cur_w = 0u;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;

    auto flush_mq_w = [&](uint32_t wl) {
        mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
        mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
        mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
        mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
        if (t_in == 0u) {
            const uint2 em = v18_h2u4_halfshift_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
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

        // st == 0: Exact FP16 SMEM (2x2 pipelined QMMA.16816 -> 0 spills with live mh0..mh3!)
        {
            const uint2* din_w = dp_in + (size_t)w_l * 65536u * 8u;
            const uint2 af0 = s_a_flat[(w_l << 8) | lane_id],        af1 = s_a_flat[(w_l << 8) | 32u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 64u | lane_id],  af3 = s_a_flat[(w_l << 8) | 96u | lane_id];
            const uint32_t db = (w_e << 12) | (x_lo << 4) | (hn_e << 3);
            const uint32_t* lp = lut_e4_packed + (db | g);
            const uint2* dp_p  = din_w + (size_t)(((w_e << 8) | x_lo) * 8u + g);
            uint32_t w = v18_ld_lut(lp); lp += 65536u;
            uint2   dp = v18_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                w = v18_ld_lut(lp); lp += 65536u;
                const uint32_t dpx = dp.x, dpy = dp.y;
                dp = v18_ld_dp_na_u64(dp_p); dp_p += DP_STEP;
                uint32_t d0a, d1a, d0b, d1b;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_4, __byte_perm(dpx,0u,0x4141u)*16u+BH2_4);
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_4, __byte_perm(dpx,0u,0x4343u)*16u+BH2_4);
                v18_h2_argmin(d0a, b01_0, k01_0, ks); v18_h2_argmin(d1a, b23_0, k23_0, ks);
                v18_h2_argmin(d0b, b01_1, k01_1, ks); v18_h2_argmin(d1b, b23_1, k23_1, ks);
                v18_qmma_16816(d0a, d1a, af2.x, af2.y, b0, __byte_perm(dpy,0u,0x4040u)*16u+BH2_4, __byte_perm(dpy,0u,0x4141u)*16u+BH2_4);
                v18_qmma_16816(d0b, d1b, af3.x, af3.y, b0, __byte_perm(dpy,0u,0x4242u)*16u+BH2_4, __byte_perm(dpy,0u,0x4343u)*16u+BH2_4);
                v18_h2_argmin(d0a, b01_2, k01_2, ks); v18_h2_argmin(d1a, b23_2, k23_2, ks);
                v18_h2_argmin(d0b, b01_3, k01_3, ks); v18_h2_argmin(d1b, b23_3, k23_3, ks);
            }
            {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                uint32_t d0a, d1a, d0b, d1b;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,0u,0x4040u)*16u+BH2_4, __byte_perm(dp.x,0u,0x4141u)*16u+BH2_4);
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.x,0u,0x4242u)*16u+BH2_4, __byte_perm(dp.x,0u,0x4343u)*16u+BH2_4);
                v18_h2_argmin(d0a, b01_0, k01_0, 0x000F000Fu); v18_h2_argmin(d1a, b23_0, k23_0, 0x000F000Fu);
                v18_h2_argmin(d0b, b01_1, k01_1, 0x000F000Fu); v18_h2_argmin(d1b, b23_1, k23_1, 0x000F000Fu);
                v18_qmma_16816(d0a, d1a, af2.x, af2.y, b0, __byte_perm(dp.y,0u,0x4040u)*16u+BH2_4, __byte_perm(dp.y,0u,0x4141u)*16u+BH2_4);
                v18_qmma_16816(d0b, d1b, af3.x, af3.y, b0, __byte_perm(dp.y,0u,0x4242u)*16u+BH2_4, __byte_perm(dp.y,0u,0x4343u)*16u+BH2_4);
                v18_h2_argmin(d0a, b01_2, k01_2, 0x000F000Fu); v18_h2_argmin(d1a, b23_2, k23_2, 0x000F000Fu);
                v18_h2_argmin(d0b, b01_3, k01_3, 0x000F000Fu); v18_h2_argmin(d1b, b23_3, k23_3, 0x000F000Fu);
            }
            const uint32_t mb = (w_e << 4) | (hn_e << 3);
            s_mid[swiz_col(mb + n0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            s_mid[swiz_col(mb + n1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t sl0 = w_l << 1;
            const uint64_t pef = v13_l2_policy_evict_first();
            uint8_t* const sp0 = s_bp_sp[0][sl0];
            if (sp0 != nullptr) {
                if (s_bp_pack[sl0]) flush_bp_v13_pack32_n8_b4_cs(sp0, db >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
                else                flush_bp_v13_planar_tail_n8<4>(sp0, s_bp_bt[sl0], db >> 3, k01_0, k23_0, k01_1, k23_1, g, t_in, pef);
            }
            uint8_t* const sp1 = s_bp_sp[0][sl0 | 1u];
            if (sp1 != nullptr) {
                if (s_bp_pack[sl0 | 1u]) flush_bp_v13_pack32_n8_b4_cs(sp1, db >> 3, k01_2, k23_2, k01_3, k23_3, lane_id, pef);
                else                     flush_bp_v13_planar_tail_n8<4>(sp1, s_bp_bt[sl0 | 1u], db >> 3, k01_2, k23_2, k01_3, k23_3, g, t_in, pef);
            }
        }
        __syncthreads();

        // st == 1: +0.5 4-bit LSB stamp (0xFFF0, 0 HSET2, 4-wide pipelined QMMA.16816!)
        {
            const uint2 af0 = s_a_flat[(w_l << 8) | 128u | lane_id], af1 = s_a_flat[(w_l << 8) | 160u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 192u | lane_id], af3 = s_a_flat[(w_l << 8) | 224u | lane_id];
            const uint32_t db = (x_lo << 8) | (w_e << 4) | (hn_e << 3);
            const uint32_t* lp = lut_e4_packed + (db | g);
            uint32_t sdp_off = s_st1_b;
            uint32_t w = v18_ld_lut(lp); lp += 65536u;
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                w = v18_ld_lut(lp); lp += 65536u;
                const uint32_t dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 2048u;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dpz, dpz, 0x1010), __byte_perm(dpz, dpz, 0x3232));
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dpw, dpw, 0x1010), __byte_perm(dpw, dpw, 0x3232));
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP4)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP4));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP4)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP4));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP4)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP4));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP4)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP4));
            }
            {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(dp.z, dp.z, 0x1010), __byte_perm(dp.z, dp.z, 0x3232));
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(dp.w, dp.w, 0x1010), __byte_perm(dp.w, dp.w, 0x3232));
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x000F000Fu, M_KEEP4)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x000F000Fu, M_KEEP4));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x000F000Fu, M_KEEP4)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x000F000Fu, M_KEEP4));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x000F000Fu, M_KEEP4)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x000F000Fu, M_KEEP4));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x000F000Fu, M_KEEP4)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x000F000Fu, M_KEEP4));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            mh0 = v18_h2_min(mh0, v18_h2_min(h0.x, h1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(h0.y, h1.y));
            mh2 = v18_h2_min(mh2, v18_h2_min(h0.z, h1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(h0.w, h1.w));
            uint2* const dout_w = dp_out + (size_t)w_l * 65536u * 8u;
            const uint64_t pel  = v13_l2_policy_evict_last();
            st_dp_na_el_u64(&dout_w[(size_t)(db + n0) * 8u + g], v18_h2u4_halfshift_to_e2m6<4>(h0), pel);
            st_dp_na_el_u64(&dout_w[(size_t)(db + n1) * 8u + g], v18_h2u4_halfshift_to_e2m6<4>(h1), pel);
            const uint32_t sl0 = w_l << 1;
            const uint64_t pef = v13_l2_policy_evict_first();
            uint8_t* const sp0 = s_bp_sp[1][sl0];
            if (sp0 != nullptr) {
                if (s_bp_pack[sl0]) flush_bp_v13_pack32_n8_b4_cs(sp0, db >> 3, b01_0, b23_0, b01_1, b23_1, lane_id, pef);
                else                flush_bp_v13_planar_tail_n8<4>(sp0, s_bp_bt[sl0], db >> 3, b01_0, b23_0, b01_1, b23_1, g, t_in, pef);
            }
            uint8_t* const sp1 = s_bp_sp[1][sl0 | 1u];
            if (sp1 != nullptr) {
                if (s_bp_pack[sl0 | 1u]) flush_bp_v13_pack32_n8_b4_cs(sp1, db >> 3, b01_2, b23_2, b01_3, b23_3, lane_id, pef);
                else                     flush_bp_v13_planar_tail_n8<4>(sp1, s_bp_bt[sl0 | 1u], db >> 3, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
            }
        }
        __syncthreads();
    }
    flush_mq_w(cur_w);
}

template <bool IS_LAST = false>
__device__ __noinline__ void v18_nt_b4_qmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ lut_e4_packed,
    const uint32_t* __restrict__ s_n2_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    uint32_t W_loc,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const bool     is_t2    = (t_in == 2u);
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t w_e      = warp_id >> 1;
    const uint32_t hn_e     = warp_id & 1u;
    const uint32_t s_n2_off = (uint32_t)__cvta_generic_to_shared(s_n2_e4);
    const uint32_t s_st1_b  = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(w_e, g)]);
    constexpr uint32_t BH2_4   = v13_e2m6_bias_h2<4>();
    constexpr uint32_t M_KEEP4 = 0xFFF0FFF0u;
    const uint32_t total_items = W_loc * 256u;
    uint32_t cur_w = 0u;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;

    auto flush_mq_w = [&](uint32_t wl) {
        mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
        mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
        mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
        mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = v18_h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
        if (t_in == 0u) {
            const uint2 em = IS_LAST ? v16_tot2b_h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3))
                                     : v18_h2u4_halfshift_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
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

        // st == 0: Exact FP16 SMEM (contiguous lp += 1u L1-hit stream, 2x2 pipelined -> 0 spills!)
        {
            const uint2* din_w = dp_in + (size_t)w_l * 65536u * 8u;
            const uint2 af0 = s_a_flat[(w_l << 8) | lane_id],        af1 = s_a_flat[(w_l << 8) | 32u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 64u | lane_id],  af3 = s_a_flat[(w_l << 8) | 96u | lane_id];
            const uint32_t s_base = (x_mid << 8) | (w_e << 4);
            const uint32_t e_init = (((hn_e << 3) | g) << 16) | s_base;
            const uint32_t* lp    = lut_e4_packed + e_init;
            const uint2*    dp_p  = din_w + (size_t)s_base * 8u + g;
            uint32_t w = v18_ld_lut(lp); lp += 1u;
            uint2   dp = v18_ld_dp_na_u64(dp_p); dp_p += 8u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                w = v18_ld_lut(lp); lp += 1u;
                const uint32_t dpx = dp.x, dpy = dp.y;
                dp = v18_ld_dp_na_u64(dp_p); dp_p += 8u;
                uint32_t d0a, d1a, d0b, d1b;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dpx,0u,0x4040u)*16u+BH2_4, __byte_perm(dpx,0u,0x4141u)*16u+BH2_4);
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dpx,0u,0x4242u)*16u+BH2_4, __byte_perm(dpx,0u,0x4343u)*16u+BH2_4);
                v18_h2_argmin(d0a, b01_0, k01_0, ks); v18_h2_argmin(d1a, b23_0, k23_0, ks);
                v18_h2_argmin(d0b, b01_1, k01_1, ks); v18_h2_argmin(d1b, b23_1, k23_1, ks);
                v18_qmma_16816(d0a, d1a, af2.x, af2.y, b0, __byte_perm(dpy,0u,0x4040u)*16u+BH2_4, __byte_perm(dpy,0u,0x4141u)*16u+BH2_4);
                v18_qmma_16816(d0b, d1b, af3.x, af3.y, b0, __byte_perm(dpy,0u,0x4242u)*16u+BH2_4, __byte_perm(dpy,0u,0x4343u)*16u+BH2_4);
                v18_h2_argmin(d0a, b01_2, k01_2, ks); v18_h2_argmin(d1a, b23_2, k23_2, ks);
                v18_h2_argmin(d0b, b01_3, k01_3, ks); v18_h2_argmin(d1b, b23_3, k23_3, ks);
            }
            {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                uint32_t d0a, d1a, d0b, d1b;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(dp.x,0u,0x4040u)*16u+BH2_4, __byte_perm(dp.x,0u,0x4141u)*16u+BH2_4);
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(dp.x,0u,0x4242u)*16u+BH2_4, __byte_perm(dp.x,0u,0x4343u)*16u+BH2_4);
                v18_h2_argmin(d0a, b01_0, k01_0, 0x000F000Fu); v18_h2_argmin(d1a, b23_0, k23_0, 0x000F000Fu);
                v18_h2_argmin(d0b, b01_1, k01_1, 0x000F000Fu); v18_h2_argmin(d1b, b23_1, k23_1, 0x000F000Fu);
                v18_qmma_16816(d0a, d1a, af2.x, af2.y, b0, __byte_perm(dp.y,0u,0x4040u)*16u+BH2_4, __byte_perm(dp.y,0u,0x4141u)*16u+BH2_4);
                v18_qmma_16816(d0b, d1b, af3.x, af3.y, b0, __byte_perm(dp.y,0u,0x4242u)*16u+BH2_4, __byte_perm(dp.y,0u,0x4343u)*16u+BH2_4);
                v18_h2_argmin(d0a, b01_2, k01_2, 0x000F000Fu); v18_h2_argmin(d1a, b23_2, k23_2, 0x000F000Fu);
                v18_h2_argmin(d0b, b01_3, k01_3, 0x000F000Fu); v18_h2_argmin(d1b, b23_3, k23_3, 0x000F000Fu);
            }
            const uint32_t v0 = (hn_e << 3) | n0, v1 = (hn_e << 3) | n1;
            const uint32_t r0 = (w_e << 4) | v0,  r1 = (w_e << 4) | v1;
            s_mid[swiz_col(r0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            s_mid[swiz_col(r1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t g8  = (((x_mid << 4) | w_e) << 1) | hn_e;
            const uint64_t pef = v13_l2_policy_evict_first();
            uint8_t* const bp0_0 = s_bp_sp[0][w_l * 2u + 0u];
            uint8_t* const bp0_1 = s_bp_sp[0][w_l * 2u + 1u];
            if (bp0_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
            if (bp0_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_1, g8, k01_2, k23_2, k01_3, k23_3, lane_id, pef);
        }
        __syncthreads();

        // st == 1: +0.5 4-bit LSB stamp (0xFFF0, 4-wide pipelined QMMA.16816 + fused IS_LAST!)
        {
            const uint2 af0 = s_a_flat[(w_l << 8) | 128u | lane_id], af1 = s_a_flat[(w_l << 8) | 160u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 192u | lane_id], af3 = s_a_flat[(w_l << 8) | 224u | lane_id];
            const uint32_t e_init = (((hn_e << 3) | g) << 16) | (w_e << 12) | (x_mid << 4);
            const uint32_t* lp    = lut_e4_packed + e_init;
            uint32_t sdp_off      = s_st1_b;
            uint32_t w = v18_ld_lut(lp); lp += 1u;
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                w = v18_ld_lut(lp); lp += 1u;
                const uint32_t cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 2048u;
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cx, cx, 0x1010), __byte_perm(cx, cx, 0x3232));
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cy, cy, 0x1010), __byte_perm(cy, cy, 0x3232));
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cz, cz, 0x1010), __byte_perm(cz, cz, 0x3232));
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cw, cw, 0x1010), __byte_perm(cw, cw, 0x3232));
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, ks, M_KEEP4)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, ks, M_KEEP4));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, ks, M_KEEP4)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, ks, M_KEEP4));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, ks, M_KEEP4)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, ks, M_KEEP4));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, ks, M_KEEP4)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, ks, M_KEEP4));
            }
            {
                const uint32_t b0 = v18_decode_e4n2_4m(w, is_t2, s_n2_off);
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                v18_qmma_16816(d0a, d1a, af0.x, af0.y, b0, __byte_perm(cur.x, cur.x, 0x1010), __byte_perm(cur.x, cur.x, 0x3232));
                v18_qmma_16816(d0b, d1b, af1.x, af1.y, b0, __byte_perm(cur.y, cur.y, 0x1010), __byte_perm(cur.y, cur.y, 0x3232));
                v18_qmma_16816(d0c, d1c, af2.x, af2.y, b0, __byte_perm(cur.z, cur.z, 0x1010), __byte_perm(cur.z, cur.z, 0x3232));
                v18_qmma_16816(d0d, d1d, af3.x, af3.y, b0, __byte_perm(cur.w, cur.w, 0x1010), __byte_perm(cur.w, cur.w, 0x3232));
                b01_0 = v18_h2_min(b01_0, v18_lop3_stamp(d0a, 0x000F000Fu, M_KEEP4)); b23_0 = v18_h2_min(b23_0, v18_lop3_stamp(d1a, 0x000F000Fu, M_KEEP4));
                b01_1 = v18_h2_min(b01_1, v18_lop3_stamp(d0b, 0x000F000Fu, M_KEEP4)); b23_1 = v18_h2_min(b23_1, v18_lop3_stamp(d1b, 0x000F000Fu, M_KEEP4));
                b01_2 = v18_h2_min(b01_2, v18_lop3_stamp(d0c, 0x000F000Fu, M_KEEP4)); b23_2 = v18_h2_min(b23_2, v18_lop3_stamp(d1c, 0x000F000Fu, M_KEEP4));
                b01_3 = v18_h2_min(b01_3, v18_lop3_stamp(d0d, 0x000F000Fu, M_KEEP4)); b23_3 = v18_h2_min(b23_3, v18_lop3_stamp(d1d, 0x000F000Fu, M_KEEP4));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t u0 = (hn_e << 3) | n0, u1 = (hn_e << 3) | n1;
            const uint32_t st0 = (u0 << 12) | (w_e << 8) | x_mid;
            const uint32_t st1 = (u1 << 12) | (w_e << 8) | x_mid;
            uint2* const dout_w = dp_out + (size_t)w_l * 65536u * 8u;
            const uint64_t pel  = v13_l2_policy_evict_last();
            if constexpr (IS_LAST) {
                const uint2* dpf_w = dp_f_in + (size_t)w_l * 65536u * 8u;
                const uint2  dpf0  = v18_ld_dp_na_u64(&dpf_w[(size_t)st0 * 8u + g]);
                const uint2  dpf1  = v18_ld_dp_na_u64(&dpf_w[(size_t)st1 * 8u + g]);
                uint4 t0, t1;
                st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<4>(h0, dpf0, t0), pel);
                st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], v18_bwd_fuse_last_dp_tot_halfshift_u4<4>(h1, dpf1, t1), pel);
                mh0 = v18_h2_min(mh0, v18_h2_min(t0.x, t1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(t0.y, t1.y));
                mh2 = v18_h2_min(mh2, v18_h2_min(t0.z, t1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(t0.w, t1.w));
            } else {
                st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], v18_h2u4_halfshift_to_e2m6<4>(h0), pel);
                st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], v18_h2u4_halfshift_to_e2m6<4>(h1), pel);
                mh0 = v18_h2_min(mh0, v18_h2_min(h0.x, h1.x)); mh1 = v18_h2_min(mh1, v18_h2_min(h0.y, h1.y));
                mh2 = v18_h2_min(mh2, v18_h2_min(h0.z, h1.z)); mh3 = v18_h2_min(mh3, v18_h2_min(h0.w, h1.w));
            }
            const uint32_t g8  = (((w_e << 8) | x_mid) << 1) | hn_e;
            const uint64_t pef = v13_l2_policy_evict_first();
            uint8_t* const bp1_0 = s_bp_sp[1][w_l * 2u + 0u];
            uint8_t* const bp1_1 = s_bp_sp[1][w_l * 2u + 1u];
            if (bp1_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_0, g8, b01_0, b23_0, b01_1, b23_1, lane_id, pef);
            if (bp1_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_1, g8, b01_2, b23_2, b01_3, b23_3, lane_id, pef);
        }
        __syncthreads();
    }
    flush_mq_w(cur_w);
}

// ============================================================================
// Section 4D: Track A B=5 2-Step Forward & Backward QMMA.16816
//   - 8 MiB Zero-ALU LUT (g_q7x_lut_e4n2) via __ldg() -> 0 decode ALU, 0 LDS!
//   - EXACT FP16 argmin on BOTH st==0 and st==1 (stamp_shift_add = 0.0f)
//   - Exact h2pair_to_e2m6<5> & fused IS_LAST v16_bwd_fuse_last_dp_tot_b5!
// ============================================================================

__device__ __noinline__ void v18_nt_b5_qmma_fwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ lut_e4n2_dir,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t lut_lane = (g << 1) | (uint32_t)(t_in == 2u);
    uint2* const    s_lo    = s_dyn_smem;
    uint32_t* const s_hi    = reinterpret_cast<uint32_t*>(s_dyn_smem + 8192u);
    const uint32_t s_lo_st1 = (uint32_t)__cvta_generic_to_shared(&s_lo[swiz_col(warp_id, g)]);
    const uint32_t s_hi_st1 = (uint32_t)__cvta_generic_to_shared(&s_hi[swiz_col(warp_id, g)]);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint32_t total_items = W_loc << 5;

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t w_l  = item >> 5;
        const uint32_t x_lo = item & 31u;

        // st == 0: ZERO-ALU 8M LUT + QMMA.16816 + exact argmin (0 spills!)
        {
            const uint2* din_lo = dp_in + (size_t)w_l * 32768u * 8u;
            const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
            const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
            const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t db0 = (warp_id << 10) | (x_lo << 5) | (sub << 3);
                const uint32_t* lp = lut_e4n2_dir + ((db0 << 1) | lut_lane);
                const uint2* dp_lp = din_lo + (size_t)((warp_id << 5) | x_lo) * 8u + g;
                uint32_t b0 = v18_ld_lut(lp); lp += 65536u;
                uint2   dlo = v18_ld_dp_na_u64(dp_lp); dp_lp += 1024u * 8u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    const uint32_t cb0 = b0;
                    b0 = v18_ld_lut(lp); lp += 65536u;
                    const uint32_t lx = dlo.x, ly = dlo.y;
                    dlo = v18_ld_dp_na_u64(dp_lp); dp_lp += 1024u * 8u;
                    uint32_t d0, d1;
                    v18_qmma_16816(d0, d1, af0.x, af0.y, cb0, __byte_perm(lx,0u,0x4040u)*16u+BH2_5, __byte_perm(lx,0u,0x4141u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_0, k01_0, ks); v18_h2_argmin(d1, b23_0, k23_0, ks);
                    v18_qmma_16816(d0, d1, af1.x, af1.y, cb0, __byte_perm(lx,0u,0x4242u)*16u+BH2_5, __byte_perm(lx,0u,0x4343u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_1, k01_1, ks); v18_h2_argmin(d1, b23_1, k23_1, ks);
                    v18_qmma_16816(d0, d1, af2.x, af2.y, cb0, __byte_perm(ly,0u,0x4040u)*16u+BH2_5, __byte_perm(ly,0u,0x4141u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_2, k01_2, ks); v18_h2_argmin(d1, b23_2, k23_2, ks);
                }
                {
                    uint32_t d0, d1;
                    v18_qmma_16816(d0, d1, af0.x, af0.y, b0, __byte_perm(dlo.x,0u,0x4040u)*16u+BH2_5, __byte_perm(dlo.x,0u,0x4141u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_0, k01_0, 0x001F001Fu); v18_h2_argmin(d1, b23_0, k23_0, 0x001F001Fu);
                    v18_qmma_16816(d0, d1, af1.x, af1.y, b0, __byte_perm(dlo.x,0u,0x4242u)*16u+BH2_5, __byte_perm(dlo.x,0u,0x4343u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_1, k01_1, 0x001F001Fu); v18_h2_argmin(d1, b23_1, k23_1, 0x001F001Fu);
                    v18_qmma_16816(d0, d1, af2.x, af2.y, b0, __byte_perm(dlo.y,0u,0x4040u)*16u+BH2_5, __byte_perm(dlo.y,0u,0x4141u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_2, k01_2, 0x001F001Fu); v18_h2_argmin(d1, b23_2, k23_2, 0x001F001Fu);
                }
                const uint32_t mb = (warp_id << 5) | (sub << 3);
                s_lo[swiz_col(mb + n0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_hi[swiz_col(mb + n0, g)] = __byte_perm(b01_2, b23_2, 0x5410);
                s_lo[swiz_col(mb + n1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                s_hi[swiz_col(mb + n1, g)] = __byte_perm(b01_2, b23_2, 0x7632);
                uint8_t* const bp0_w = s_bp_sp[0][w_l];
                if (bp0_w != nullptr) {
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack40_n8_b5_cs(bp0_w, db0 >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
                    flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, db0 >> 3, k01_2, k23_2, g, t_in, lane_id, pef);
                }
            }
        }
        if (tid < 48u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        // st == 1: ZERO-ALU 8M LUT + QMMA.16816 + exact argmin + exact E2M6 (0 spills!)
        {
            const uint2 af0 = g_a_cta[w_l * 192u + 96u + lane_id];
            const uint2 af1 = g_a_cta[w_l * 192u + 128u + lane_id];
            const uint2 af2 = g_a_cta[w_l * 192u + 160u + lane_id];
            uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t db0 = (x_lo << 10) | (warp_id << 5) | (sub << 3);
                const uint32_t* lp = lut_e4n2_dir + ((db0 << 1) | lut_lane);
                uint32_t slo_off = s_lo_st1, shi_off = s_hi_st1;
                uint32_t b0 = v18_ld_lut(lp); lp += 65536u;
                uint2 dlo; uint32_t dhi;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    const uint32_t cb0 = b0;
                    b0 = v18_ld_lut(lp); lp += 65536u;
                    const uint32_t lx = dlo.x, ly = dlo.y, lz = dhi;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                    uint32_t d0, d1;
                    v18_qmma_16816(d0, d1, af0.x, af0.y, cb0, __byte_perm(lx,lx,0x1010), __byte_perm(lx,lx,0x3232));
                    v18_h2_argmin(d0, b01_0, k01_0, ks); v18_h2_argmin(d1, b23_0, k23_0, ks);
                    v18_qmma_16816(d0, d1, af1.x, af1.y, cb0, __byte_perm(ly,ly,0x1010), __byte_perm(ly,ly,0x3232));
                    v18_h2_argmin(d0, b01_1, k01_1, ks); v18_h2_argmin(d1, b23_1, k23_1, ks);
                    v18_qmma_16816(d0, d1, af2.x, af2.y, cb0, __byte_perm(lz,lz,0x1010), __byte_perm(lz,lz,0x3232));
                    v18_h2_argmin(d0, b01_2, k01_2, ks); v18_h2_argmin(d1, b23_2, k23_2, ks);
                }
                {
                    uint32_t d0, d1;
                    v18_qmma_16816(d0, d1, af0.x, af0.y, b0, __byte_perm(dlo.x,dlo.x,0x1010), __byte_perm(dlo.x,dlo.x,0x3232));
                    v18_h2_argmin(d0, b01_0, k01_0, 0x001F001Fu); v18_h2_argmin(d1, b23_0, k23_0, 0x001F001Fu);
                    v18_qmma_16816(d0, d1, af1.x, af1.y, b0, __byte_perm(dlo.y,dlo.y,0x1010), __byte_perm(dlo.y,dlo.y,0x3232));
                    v18_h2_argmin(d0, b01_1, k01_1, 0x001F001Fu); v18_h2_argmin(d1, b23_1, k23_1, 0x001F001Fu);
                    v18_qmma_16816(d0, d1, af2.x, af2.y, b0, __byte_perm(dhi,dhi,0x1010), __byte_perm(dhi,dhi,0x3232));
                    v18_h2_argmin(d0, b01_2, k01_2, 0x001F001Fu); v18_h2_argmin(d1, b23_2, k23_2, 0x001F001Fu);
                }
                const uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410), r0y = __byte_perm(b01_1, b23_1, 0x5410), h0z = __byte_perm(b01_2, b23_2, 0x5410);
                const uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632), r1y = __byte_perm(b01_1, b23_1, 0x7632), h1z = __byte_perm(b01_2, b23_2, 0x7632);
                uint2* const dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
                const uint64_t pel   = v13_l2_policy_evict_last();
                st_dp_na_el_u64(&dout_lo[(size_t)(db0 + n0) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0x, r0y), h2pair_to_e2m6<5>(h0z, 0u)), pel);
                st_dp_na_el_u64(&dout_lo[(size_t)(db0 + n1) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1x, r1y), h2pair_to_e2m6<5>(h1z, 0u)), pel);
                mh0 = v18_h2_min(mh0, v18_h2_min(r0x, r1x)); mh1 = v18_h2_min(mh1, v18_h2_min(r0y, r1y)); mh2 = v18_h2_min(mh2, v18_h2_min(h0z, h1z));
                uint8_t* const bp1_w = s_bp_sp[1][w_l];
                if (bp1_w != nullptr) {
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack40_n8_b5_cs(bp1_w, db0 >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
                    flush_bp_v13_pack20_n8_b5_ef(bp1_w + 655360u, db0 >> 3, k01_2, k23_2, g, t_in, lane_id, pef);
                }
            }
            mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
            mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
            if (t_in == 0u) {
                const uint32_t e0 = h2pair_to_e2m6<5>(mh0, mh1), e1 = h2pair_to_e2m6<5>(mh2, 0u);
                atomicMin(&s_mq_tmp[g      ],  e0        & 0xFFu); atomicMin(&s_mq_tmp[g +  8u], (e0 >>  8) & 0xFFu);
                atomicMin(&s_mq_tmp[g + 16u], (e0 >> 16) & 0xFFu); atomicMin(&s_mq_tmp[g + 24u], (e0 >> 24) & 0xFFu);
                atomicMin(&s_mq_tmp[g + 32u],  e1        & 0xFFu); atomicMin(&s_mq_tmp[g + 40u], (e1 >>  8) & 0xFFu);
            }
        }
        __syncthreads();
        if (tid < 48u) atomicMin(&g_mq_out[w_l * 48u + tid], s_mq_tmp[tid]);
        __syncthreads();
    }
}

template <bool IS_LAST = false>
__device__ __noinline__ void v18_nt_b5_qmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ lut_e4n2_dir,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t is_t2_u  = (uint32_t)(t_in == 2u);
    uint2* const    s_lo    = s_dyn_smem;
    uint32_t* const s_hi    = reinterpret_cast<uint32_t*>(s_dyn_smem + 8192u);
    const uint32_t s_lo_st1 = (uint32_t)__cvta_generic_to_shared(&s_lo[swiz_col(warp_id, g)]);
    const uint32_t s_hi_st1 = (uint32_t)__cvta_generic_to_shared(&s_hi[swiz_col(warp_id, g)]);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint32_t total_items = W_loc << 5;

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t w_l   = item >> 5;
        const uint32_t x_mid = item & 31u;

        // st == 0: ZERO-ALU 8M LUT (contiguous lp += 2u L1-hit stream!) + exact argmin (0 spills!)
        {
            const uint2* din_lo = dp_in + (size_t)w_l * 32768u * 8u;
            const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
            const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
            const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t s_base = (x_mid << 10) | (warp_id << 5);
                const uint32_t e_init = (((sub << 3) | g) << 15) | s_base;
                const uint32_t* lp    = lut_e4n2_dir + ((e_init << 1) | is_t2_u);
                const uint2*    dp_lp = din_lo + (size_t)s_base * 8u + g;
                uint32_t b0 = v18_ld_lut(lp); lp += 2u;
                uint2   dlo = v18_ld_dp_na_u64(dp_lp); dp_lp += 8u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    const uint32_t cb0 = b0;
                    b0 = v18_ld_lut(lp); lp += 2u;
                    const uint32_t lx = dlo.x, ly = dlo.y;
                    dlo = v18_ld_dp_na_u64(dp_lp); dp_lp += 8u;
                    uint32_t d0, d1;
                    v18_qmma_16816(d0, d1, af0.x, af0.y, cb0, __byte_perm(lx,0u,0x4040u)*16u+BH2_5, __byte_perm(lx,0u,0x4141u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_0, k01_0, ks); v18_h2_argmin(d1, b23_0, k23_0, ks);
                    v18_qmma_16816(d0, d1, af1.x, af1.y, cb0, __byte_perm(lx,0u,0x4242u)*16u+BH2_5, __byte_perm(lx,0u,0x4343u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_1, k01_1, ks); v18_h2_argmin(d1, b23_1, k23_1, ks);
                    v18_qmma_16816(d0, d1, af2.x, af2.y, cb0, __byte_perm(ly,0u,0x4040u)*16u+BH2_5, __byte_perm(ly,0u,0x4141u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_2, k01_2, ks); v18_h2_argmin(d1, b23_2, k23_2, ks);
                }
                {
                    uint32_t d0, d1;
                    v18_qmma_16816(d0, d1, af0.x, af0.y, b0, __byte_perm(dlo.x,0u,0x4040u)*16u+BH2_5, __byte_perm(dlo.x,0u,0x4141u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_0, k01_0, 0x001F001Fu); v18_h2_argmin(d1, b23_0, k23_0, 0x001F001Fu);
                    v18_qmma_16816(d0, d1, af1.x, af1.y, b0, __byte_perm(dlo.x,0u,0x4242u)*16u+BH2_5, __byte_perm(dlo.x,0u,0x4343u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_1, k01_1, 0x001F001Fu); v18_h2_argmin(d1, b23_1, k23_1, 0x001F001Fu);
                    v18_qmma_16816(d0, d1, af2.x, af2.y, b0, __byte_perm(dlo.y,0u,0x4040u)*16u+BH2_5, __byte_perm(dlo.y,0u,0x4141u)*16u+BH2_5);
                    v18_h2_argmin(d0, b01_2, k01_2, 0x001F001Fu); v18_h2_argmin(d1, b23_2, k23_2, 0x001F001Fu);
                }
                const uint32_t v0 = (sub << 3) | n0, v1 = (sub << 3) | n1;
                const uint32_t r0 = (warp_id << 5) | v0, r1 = (warp_id << 5) | v1;
                s_lo[swiz_col(r0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_hi[swiz_col(r0, g)] = __byte_perm(b01_2, b23_2, 0x5410);
                s_lo[swiz_col(r1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                s_hi[swiz_col(r1, g)] = __byte_perm(b01_2, b23_2, 0x7632);
                const uint32_t g8  = (((x_mid << 5) | warp_id) << 2) | sub;
                uint8_t* const bp0_w = s_bp_sp[0][w_l];
                if (bp0_w != nullptr) {
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack40_n8_b5_cs(bp0_w, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
                    flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, g8, k01_2, k23_2, g, t_in, lane_id, pef);
                }
            }
        }
        if (tid < 48u) s_mq_tmp[tid] = 255u;
        __syncthreads();

        // st == 1: ZERO-ALU 8M LUT (lp += 2u) + exact argmin + exact E2M6 / fused IS_LAST DP_tot (0 spills!)
        {
            const uint2 af0 = g_a_cta[w_l * 192u + 96u + lane_id];
            const uint2 af1 = g_a_cta[w_l * 192u + 128u + lane_id];
            const uint2 af2 = g_a_cta[w_l * 192u + 160u + lane_id];
            uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
                const uint32_t* lp    = lut_e4n2_dir + ((e_init << 1) | is_t2_u);
                uint32_t slo_off = s_lo_st1, shi_off = s_hi_st1;
                uint32_t b0 = v18_ld_lut(lp); lp += 2u;
                uint2 dlo; uint32_t dhi;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu;
                uint32_t b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
                uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    const uint32_t cb0 = b0;
                    b0 = v18_ld_lut(lp); lp += 2u;
                    const uint32_t lx = dlo.x, ly = dlo.y, lz = dhi;
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                    uint32_t d0, d1;
                    v18_qmma_16816(d0, d1, af0.x, af0.y, cb0, __byte_perm(lx,lx,0x1010), __byte_perm(lx,lx,0x3232));
                    v18_h2_argmin(d0, b01_0, k01_0, ks); v18_h2_argmin(d1, b23_0, k23_0, ks);
                    v18_qmma_16816(d0, d1, af1.x, af1.y, cb0, __byte_perm(ly,ly,0x1010), __byte_perm(ly,ly,0x3232));
                    v18_h2_argmin(d0, b01_1, k01_1, ks); v18_h2_argmin(d1, b23_1, k23_1, ks);
                    v18_qmma_16816(d0, d1, af2.x, af2.y, cb0, __byte_perm(lz,lz,0x1010), __byte_perm(lz,lz,0x3232));
                    v18_h2_argmin(d0, b01_2, k01_2, ks); v18_h2_argmin(d1, b23_2, k23_2, ks);
                }
                {
                    uint32_t d0, d1;
                    v18_qmma_16816(d0, d1, af0.x, af0.y, b0, __byte_perm(dlo.x,dlo.x,0x1010), __byte_perm(dlo.x,dlo.x,0x3232));
                    v18_h2_argmin(d0, b01_0, k01_0, 0x001F001Fu); v18_h2_argmin(d1, b23_0, k23_0, 0x001F001Fu);
                    v18_qmma_16816(d0, d1, af1.x, af1.y, b0, __byte_perm(dlo.y,dlo.y,0x1010), __byte_perm(dlo.y,dlo.y,0x3232));
                    v18_h2_argmin(d0, b01_1, k01_1, 0x001F001Fu); v18_h2_argmin(d1, b23_1, k23_1, 0x001F001Fu);
                    v18_qmma_16816(d0, d1, af2.x, af2.y, b0, __byte_perm(dhi,dhi,0x1010), __byte_perm(dhi,dhi,0x3232));
                    v18_h2_argmin(d0, b01_2, k01_2, 0x001F001Fu); v18_h2_argmin(d1, b23_2, k23_2, 0x001F001Fu);
                }
                const uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410), r0y = __byte_perm(b01_1, b23_1, 0x5410), h0z = __byte_perm(b01_2, b23_2, 0x5410);
                const uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632), r1y = __byte_perm(b01_1, b23_1, 0x7632), h1z = __byte_perm(b01_2, b23_2, 0x7632);
                const uint32_t st0 = (((sub << 3) | n0) << 10) | (warp_id << 5) | x_mid;
                const uint32_t st1 = (((sub << 3) | n1) << 10) | (warp_id << 5) | x_mid;
                uint2* const dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
                const uint64_t pel   = v13_l2_policy_evict_last();
                if constexpr (IS_LAST) {
                    const uint2* dpf_lo = dp_f_in + (size_t)w_l * 32768u * 8u;
                    const uint2  dpf0   = v18_ld_dp_na_u64(&dpf_lo[(size_t)st0 * 8u + g]);
                    const uint2  dpf1   = v18_ld_dp_na_u64(&dpf_lo[(size_t)st1 * 8u + g]);
                    uint32_t t0x, t0y, t0z, t1x, t1y, t1z;
                    st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r0x, r0y, h0z, dpf0, t0x, t0y, t0z), pel);
                    st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r1x, r1y, h1z, dpf1, t1x, t1y, t1z), pel);
                    mh0 = v18_h2_min(mh0, v18_h2_min(t0x, t1x)); mh1 = v18_h2_min(mh1, v18_h2_min(t0y, t1y)); mh2 = v18_h2_min(mh2, v18_h2_min(t0z, t1z));
                } else {
                    st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0x, r0y), h2pair_to_e2m6<5>(h0z, 0u)), pel);
                    st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1x, r1y), h2pair_to_e2m6<5>(h1z, 0u)), pel);
                    mh0 = v18_h2_min(mh0, v18_h2_min(r0x, r1x)); mh1 = v18_h2_min(mh1, v18_h2_min(r0y, r1y)); mh2 = v18_h2_min(mh2, v18_h2_min(h0z, h1z));
                }
                const uint32_t g8  = (((warp_id << 5) | x_mid) << 2) | sub;
                uint8_t* const bp1_w = s_bp_sp[1][w_l];
                if (bp1_w != nullptr) {
                    const uint64_t pef = v13_l2_policy_evict_first();
                    flush_bp_v13_pack40_n8_b5_cs(bp1_w, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
                    flush_bp_v13_pack20_n8_b5_ef(bp1_w + 655360u, g8, k01_2, k23_2, g, t_in, lane_id, pef);
                }
            }
            mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = v18_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = v18_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
            mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = v18_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
            if (t_in == 0u) {
                const uint32_t e0 = IS_LAST ? v16_tot2b_h2pair_to_e2m6<5>(mh0, mh1) : h2pair_to_e2m6<5>(mh0, mh1);
                const uint32_t e1 = IS_LAST ? v16_tot2b_h2pair_to_e2m6<5>(mh2, 0x7BFF7BFFu) : h2pair_to_e2m6<5>(mh2, 0u);
                atomicMin(&s_mq_tmp[g      ],  e0        & 0xFFu); atomicMin(&s_mq_tmp[g +  8u], (e0 >>  8) & 0xFFu);
                atomicMin(&s_mq_tmp[g + 16u], (e0 >> 16) & 0xFFu); atomicMin(&s_mq_tmp[g + 24u], (e0 >> 24) & 0xFFu);
                atomicMin(&s_mq_tmp[g + 32u],  e1        & 0xFFu); atomicMin(&s_mq_tmp[g + 40u], (e1 >>  8) & 0xFFu);
            }
        }
        __syncthreads();
        if (tid < 48u) atomicMin(&g_mq_out[w_l * 48u + tid], s_mq_tmp[tid]);
        __syncthreads();
    }
}
