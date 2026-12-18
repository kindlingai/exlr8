// ============================================================================
// v18_cone64_gss.cuh — V18 Wave 10 Vector 3 Drop-In Header for q7x_hotswap
//   1. CONE-64 Full-FP16 K17 GSS Engine (`v18_gss_cone64_driver<B>`):
//        - Fixed start state s_0 = 0, free end state s_64 -> exact 64*B free
//          bits (zero open-Viterbi bitrate inflation!).
//        - Contiguous sub-trellis K_eff = 20 - V18_GSS_K_SHIFT (default 17:
//          Ws_sub = 14/13/12, N_sub = 16384/8192/4096 -> 8x fewer states!).
//        - Edge e = (p << Ws_sub) | dst in [0, 2^17) < 2^20: 100% valid 20-bit
//          codebook edges consumed unchanged by k_pair_back!
//        - 100% Full-FP16 (HMAX=65,504) with exact per-step base+quad_lb
//          centering -> ZERO E2M6 clamping even at Brent probe g = 1.9!
//        - 100% L2-resident DP (0.375-2.0 MiB/bank), Zero-LUT 1-POPC OTF,
//          0 B added static SMEM, <= 25 KiB dynamic SMEM, 0 B/0 B spills on
//          ALL functions!
//        - Skips Backward DP, Phase B, and Phase C completely!
//   2. Phase C Annihilator Helpers:
//        - Exact 32-step (30/32/32) BI-WAVA Short Bridge (`v18_biwava_pin_unclosed<B>`)
//          with max-margin centered kept trunk around TM & compile-time bounds proof.
//        - Direct atomic `g_wava_unclosed_cnt` nu==0 fast exit (`v18_phasec_zero_cnt`,
//          `v18_phasec_bump_unclosed`) skipping CTA-0 serial closed[] scan &
//          1-2 grid_barrier_v13 on ~85-90% of search waves!
//
// Drop-in integration inside q7x_hotswap_v16_2.cu / q7x_hotswap_v18.cu:
//   #include "v18_cone64_gss.cuh"  (right after v13_edge_cost, before Phase B/C)
// ============================================================================
#pragma once

// ----------------------------------------------------------------------------
// Compile-Time Configuration Knobs
// ----------------------------------------------------------------------------
#ifndef V18_GSS_CONE64_K17
#define V18_GSS_CONE64_K17 1
#endif

#ifndef V18_GSS_CONE64_B3
#define V18_GSS_CONE64_B3 V18_GSS_CONE64_K17
#endif

#ifndef V18_GSS_CONE64_B4
#define V18_GSS_CONE64_B4 V18_GSS_CONE64_K17
#endif

#ifndef V18_GSS_CONE64_B5
#define V18_GSS_CONE64_B5 V18_GSS_CONE64_K17
#endif

// Sub-trellis shift: K_eff = 20 - shift (default 3 -> K_eff = 17, 8x fewer states!)
#ifndef V18_GSS_K_SHIFT
#define V18_GSS_K_SHIFT 3
#endif
#ifndef V18_GSS_K_SHIFT_B3
#define V18_GSS_K_SHIFT_B3 V18_GSS_K_SHIFT
#endif
#ifndef V18_GSS_K_SHIFT_B4
#define V18_GSS_K_SHIFT_B4 V18_GSS_K_SHIFT
#endif
#ifndef V18_GSS_K_SHIFT_B5
#define V18_GSS_K_SHIFT_B5 V18_GSS_K_SHIFT
#endif
static_assert(V18_GSS_K_SHIFT_B3 >= 0 && V18_GSS_K_SHIFT_B3 <= 3, "V18_GSS_K_SHIFT_B3 must be in [0, 3]");
static_assert(V18_GSS_K_SHIFT_B4 >= 0 && V18_GSS_K_SHIFT_B4 <= 3, "V18_GSS_K_SHIFT_B4 must be in [0, 3]");
static_assert(V18_GSS_K_SHIFT_B5 >= 0 && V18_GSS_K_SHIFT_B5 <= 3, "V18_GSS_K_SHIFT_B5 must be in [0, 3]");

template <int B>
__host__ __device__ constexpr int v18_gss_k_shift() {
    if constexpr (B == 3) return V18_GSS_K_SHIFT_B3;
    else if constexpr (B == 4) return V18_GSS_K_SHIFT_B4;
    else return V18_GSS_K_SHIFT_B5;
}

// Enable exact BI-WAVA Short Bridge whenever V13_SHORT_BRIDGE is active
#ifndef V18_BIWAVA_SHORT_BRIDGE
#define V18_BIWAVA_SHORT_BRIDGE V13_SHORT_BRIDGE
#endif

// Enable g_wava_unclosed_cnt nu==0 fast exit in Phase C
#ifndef V18_PHASEC_FAST_EXIT
#define V18_PHASEC_FAST_EXIT 1
#endif

template <int B>
__host__ __device__ constexpr bool v18_gss_cone64_enabled() {
    if constexpr (B == 3) return (V18_GSS_CONE64_B3 != 0);
    else if constexpr (B == 4) return (V18_GSS_CONE64_B4 != 0);
    else return (V18_GSS_CONE64_B5 != 0);
}

// ============================================================================
// 1. Sub-Trellis Geometry, SMEM Layout, OTF Edge Cost, & Exact Zero-OOB BP
// ============================================================================

template <int B, int K_SHIFT>
struct V18ConeGeom {
    static constexpr uint32_t WS_FULL    = 20u - (uint32_t)B;
    static constexpr uint32_t N_FULL     = 1u << WS_FULL;
    static constexpr uint32_t WS_SUB     = WS_FULL - (uint32_t)K_SHIFT;
    static constexpr uint32_t N_SUB      = 1u << WS_SUB;
    static constexpr uint32_t P          = 1u << B;
    static constexpr int      T_CONE     = ((int)WS_SUB + B - 1) / B;
    static constexpr int      T_TREE     = T_CONE - 1;
    static constexpr int      T_BODY     = 64 - T_CONE;
    static constexpr uint32_t P_MERGE    = 1u << ((uint32_t)(T_CONE * B) - WS_SUB);
    static constexpr uint32_t N_TREE     = 1u << (uint32_t)(T_TREE * B);
    static constexpr uint32_t M_SLICE    = (B == 3) ? 32u : 16u;
    static constexpr size_t   PACK_STEP  = (B == 3) ? ((size_t)12u * N_SUB)
                                         : ((B == 4) ? ((size_t)8u * N_SUB)
                                                     : ((size_t)10u * N_SUB));
    static constexpr size_t   SLICE_DP_B = (size_t)N_SUB * (size_t)M_SLICE * 2u;
    static constexpr uint32_t MAX_W_BANK = (uint32_t)((V15_BANK_U2 * 8u) / SLICE_DP_B);
    static constexpr uint32_t MAX_W_TILE = ((uint32_t)WAVA_MAX_TILES + M_SLICE - 1u) / M_SLICE;
    static constexpr uint32_t W_MAX      = (MAX_W_BANK < MAX_W_TILE) ? MAX_W_BANK : MAX_W_TILE;

    // Unified dynamic SMEM map (0 B static SMEM, <= 25 KiB <= 32 KiB on ALL 3 widths!):
    //   [0 .. 16 KiB)      : s_mid (B=3,4) / s_a (B=5: 4 KiB) / s_a[4096] (open) / s_mc+s_ms (finish)
    //   [16 KiB .. 24 KiB) : s_a (B=3,4: <=8 KiB) / s_b[1024]+s_red[32] (open: 4.125 KiB)
    //   [24 KiB .. 24.5KiB): V18GssMeta (persistent context + per-sweep BP pointers, NEVER clobbered!)
    static constexpr uint32_t OFF_A_U2    = (B == 5) ? 0u : 2048u;
    static constexpr uint32_t OFF_META_U2 = 3072u; // +24,576 B (strictly above open's 20,608 B!)
};

// Persistent SMEM context + per-sweep BP pointers (400 B <= 8 KiB headroom below 32 KiB).
// Keeps 0 pointers live in registers across CALL.REL -> 0 B / 0 B spills on ALL 13 functions!
struct V18GssMeta {
    uint8_t*                bp0[16];
    uint8_t*                bp1[16];
    uint32_t                bt[16];
    uint8_t                 pack[16];
    const float4*  volatile X_quads;
    uint8_t*       volatile bp;
    WavaCacheSlot* volatile slot;
    uint32_t*      volatile barrier;
    volatile uint32_t       u_n_tiles;
    volatile uint32_t       wave_tb;
    volatile uint32_t       W_loc;
    volatile uint32_t       tile_pack;
    volatile uint32_t       s_c7_off;
    volatile uint32_t       bexp;
    uint32_t*      volatile bexp_ptr;
    volatile uint32_t       dp_bk;
    volatile int            t_step;
};

__device__ __forceinline__ uint32_t v18_pack_tiles(uint32_t wave_tb, uint32_t wn, uint32_t u_nt) {
    return (wave_tb & 0x3FFu) | ((wn & 0x3FFu) << 10) | ((u_nt & 0x3FFu) << 20);
}

__device__ __forceinline__ float v18_edge_cost_otf(uint32_t e, float4 q) {
    const uint32_t x  = e << 12;
    const uint32_t u0 = __umulhi(x, 0x13755EC1u);
    const uint32_t u1 = __umulhi(x, 0xF8D9B559u);
    const int i0 = __popc( u0       & 0x3Fu) - 3;
    const int i1 = __popc((u0 >> 8) & 0x3Fu) - 3;
    const int i2 = __popc( u1       & 0x3Fu) - 3;
    const int i3 = __popc((u1 >> 8) & 0x3Fu) - 3;
    const float n2 = (float)(i0 * i0 + i1 * i1 + i2 * i2 + i3 * i3);
    return n2 - 2.0f * (q.x * (float)i0 + q.y * (float)i1 + q.z * (float)i2 + q.w * (float)i3);
}

__device__ __forceinline__ void v18_st_dp_na_el_u16(uint16_t* ptr, uint16_t v, uint64_t pol_el) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u16 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v), "l"(pol_el));
}

// Exact Zero-OOB capacity proof per M_SLICE-tile slice:
//   Guaranteed allocation in args.bp for `bt` tiles = bt * 64 * N_FULL bytes.
//   Packed body + unpacked merge step = T_BODY * PACK_STEP + bt * N_SUB bytes.
//   Planar body + unpacked merge step = T_BODY * (N_SUB/8)*B*bt + bt * N_SUB
//                                     <= (64 * (5/8) + 1) * bt * N_SUB <= 41 * bt * N_FULL < 64 * bt * N_FULL!
template <int B, int K_SHIFT>
__device__ __forceinline__ bool v18_gss_use_pack(uint32_t bt) {
    using G = V18ConeGeom<B, K_SHIFT>;
    const size_t merge_bytes = (G::P_MERGE > 1u) ? ((size_t)bt * (size_t)G::N_SUB) : 0u;
    const size_t need_bytes  = (size_t)G::T_BODY * G::PACK_STEP + merge_bytes;
    const size_t avail_bytes = (size_t)bt * 64u * (size_t)G::N_FULL;
    return (need_bytes <= avail_bytes);
}

template <int B, int K_SHIFT>
__device__ __forceinline__ size_t v18_gss_body_stride(uint32_t bt, bool use_pack) {
    using G = V18ConeGeom<B, K_SHIFT>;
    if (use_pack) return G::PACK_STEP;
    return ((size_t)G::N_SUB >> 3) * (size_t)B * (size_t)bt;
}

// N_SUB-parameterized B=5 PACK20 flusher (16 tiles x 5 bits = 10 * N_SUB B/step, 100% coalesced!)
template <uint32_t N_SUB>
__device__ __forceinline__ void v18_gss_flush_bp_pack20(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t bk01,
    uint32_t bk23,
    uint32_t g,
    uint32_t t_in,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    const uint32_t k0  = bk01 & 31u;
    const uint32_t k1  = (bk01 >> 16) & 31u;
    const uint32_t k2  = bk23 & 31u;
    const uint32_t k3  = (bk23 >> 16) & 31u;
    const uint32_t w20 = k0 | (k1 << 5) | (k2 << 10) | (k3 << 15);
    const size_t   idx = ((size_t)g8 << 5) | (size_t)lane_id;
    st_bp_na_ef_u16(&reinterpret_cast<uint16_t*>(step_ptr)[idx], (uint16_t)(w20 & 0xFFFFu), pol_ef);
    const uint32_t hi4  = (w20 >> 16) & 0xFu;
    const uint32_t hi8  = hi4 | (__shfl_xor_sync(0xFFFFFFFFu, hi4, 1) << 4);
    const uint32_t hi16 = hi8 | (__shfl_xor_sync(0xFFFFFFFFu, hi8, 2) << 8);
    uint16_t* p_hi = reinterpret_cast<uint16_t*>(step_ptr + (size_t)N_SUB * 8u);
    st_bp_na_ef_u16_pred(&p_hi[((size_t)g8 << 3) | (size_t)g],
                         (uint16_t)(hi16 & 0xFFFFu), pol_ef, (uint32_t)(t_in == 0u));
}

// L2-coherent (ld_cg_*) N_SUB-parameterized BP reader for CONE-64 backtrack
template <int B, uint32_t N_SUB>
__device__ __forceinline__ uint32_t v18_gss_read_bp_step(
    const uint8_t* __restrict__ step_u8,
    uint32_t bt,
    bool use_planar,
    uint32_t ml,
    uint32_t u_state)
{
    if (use_planar) {
        const uint32_t g8   = u_state >> 3;
        const uint32_t r    = u_state & 7u;
        const size_t   base = ((size_t)g8 * (size_t)B) * (size_t)bt + (size_t)ml;
        uint32_t pred = 0u;
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint32_t w = (uint32_t)ld_cg_u8(&step_u8[base + (size_t)b * (size_t)bt]);
            pred |= ((w >> r) & 1u) << b;
        }
        return pred;
    }
    const uint32_t g      = ml & 7u;
    const uint32_t quad_m = ml >> 3;
    const uint32_t r      = u_state & 7u;
    const uint32_t t_in   = r >> 1;
    const uint32_t is_n1  = r & 1u;
    if constexpr (B == 3) {
        const uint32_t* p   = reinterpret_cast<const uint32_t*>(step_u8);
        const uint32_t  g8  = u_state >> 3;
        const size_t    bas = (size_t)g8 * 24u;
        uint32_t w24;
        if (t_in == 0u) {
            w24 = ld_cg_u32(&p[bas + g]) & 0xFFFFFFu;
        } else if (t_in == 1u) {
            w24 = (ld_cg_u32(&p[bas + g]) >> 24) | ((ld_cg_u32(&p[bas + 8u + g]) & 0xFFFFu) << 8);
        } else if (t_in == 2u) {
            w24 = (ld_cg_u32(&p[bas + 8u + g]) >> 16) | ((ld_cg_u32(&p[bas + 16u + g]) & 0xFFu) << 16);
        } else {
            w24 = (ld_cg_u32(&p[bas + 16u + g]) >> 8) & 0xFFFFFFu;
        }
        return (w24 >> ((quad_m * 2u + is_n1) * 3u)) & 7u;
    } else if constexpr (B == 4) {
        // PACK16 (M=16, 8 * N_SUB bytes/step)
        const uint32_t  g16 = u_state >> 4;
        const uint32_t  isb = (u_state >> 3) & 1u;
        const size_t    idx = ((size_t)g16 << 5) | ((size_t)g << 2) | (size_t)t_in;
        const uint32_t  u   = ld_cg_u32(&reinterpret_cast<const uint32_t*>(step_u8)[idx]);
        const uint32_t  w16 = isb ? (u >> 16) : (u & 0xFFFFu);
        return (w16 >> ((quad_m * 2u + is_n1) * 4u)) & 0xFu;
    } else {
        // PACK20 (M=16, 10 * N_SUB bytes/step)
        const uint32_t  g8   = u_state >> 3;
        const uint16_t* p_lo = reinterpret_cast<const uint16_t*>(step_u8);
        const uint16_t* p_hi = reinterpret_cast<const uint16_t*>(step_u8 + (size_t)N_SUB * 8u);
        const uint32_t  lo16 = (uint32_t)ld_cg_u16(&p_lo[((size_t)g8 << 5) | ((size_t)g << 2) | (size_t)t_in]);
        const uint32_t  hi16 = (uint32_t)ld_cg_u16(&p_hi[((size_t)g8 << 3) | (size_t)g]);
        const uint32_t  w20  = lo16 | (((hi16 >> (t_in << 2)) & 0xFu) << 16);
        return (w20 >> ((quad_m * 2u + is_n1) * 5u)) & 31u;
    }
}

// ============================================================================
// 2. Full-FP16 Centered A-Fragment Builder (ZERO Overflow/Clamping at g=1.9!)
//    Subtracts (base_sample + quad_lb(q) - ||q||^2) per tile -> keeps Full-FP16
//    DP centered around [0, +30] with ~0.008 ULP precision on all 64 steps!
// ============================================================================
template <int B, uint32_t N_SUB>
__device__ __forceinline__ uint2 v18_gss_make_a_frag(
    const float4* __restrict__ X_quads,
    const void* __restrict__ dp_in_w,
    uint32_t tile_base16,
    uint32_t sub_m,
    uint32_t n_tiles,
    uint32_t q_idx,
    uint32_t lane_id,
    bool sample_base)
{
    const uint32_t g    = lane_id >> 2;
    const uint32_t t_in = lane_id & 3u;
    const uint32_t m0   = tile_base16 + g;
    const uint32_t m1   = tile_base16 + g + 8u;

    const float4 q0 = (m0 < n_tiles) ? ld_cg_f4(&X_quads[(size_t)m0 * 64u + q_idx]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 q1 = (m1 < n_tiles) ? ld_cg_f4(&X_quads[(size_t)m1 * 64u + q_idx]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    uint2 out;
    if (t_in == 0u) {
        out.x = pack_h2(__float2half_rn(-2.0f * q0.x), __float2half_rn(-2.0f * q0.y));
        out.y = pack_h2(__float2half_rn(-2.0f * q1.x), __float2half_rn(-2.0f * q1.y));
    } else if (t_in == 1u) {
        out.x = pack_h2(__float2half_rn(-2.0f * q0.z), __float2half_rn(-2.0f * q0.w));
        out.y = pack_h2(__float2half_rn(-2.0f * q1.z), __float2half_rn(-2.0f * q1.w));
    } else if (t_in == 2u) {
        float base0 = 0.0f, base1 = 0.0f;
        if (sample_base) {
            auto load_sv = [&](uint32_t st) -> uint32_t {
                if constexpr (B == 3) {
                    const uint2* p = reinterpret_cast<const uint2*>(dp_in_w);
                    const uint2  u = ld_cg_u64(&p[(size_t)st * 8u + g]);
                    return (sub_m != 0u) ? u.y : u.x;
                } else {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(dp_in_w);
                    return ld_cg_u32(&p[(size_t)st * 8u + g]);
                }
            };
            float b0 = 1e30f, b1 = 1e30f;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t sv = load_sv(q * (N_SUB >> 2));
                const float v0 = __half2float(unpack_lo_h(sv));
                const float v1 = __half2float(unpack_hi_h(sv));
                if (v0 > -30000.0f && v0 < 30000.0f) b0 = fminf(b0, v0);
                if (v1 > -30000.0f && v1 < 30000.0f) b1 = fminf(b1, v1);
            }
            if (m0 < n_tiles && b0 < 1e20f) base0 = b0;
            if (m1 < n_tiles && b1 < 1e20f) base1 = b1;
        }
        const float n2_0 = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w;
        const float n2_1 = q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        const float lb0  = (m0 < n_tiles) ? (v13_quad_lb(q0) - n2_0) : 0.0f;
        const float lb1  = (m1 < n_tiles) ? (v13_quad_lb(q1) - n2_1) : 0.0f;
        const float sh0  = fmaxf(-16000.0f, fminf(16000.0f, base0 + lb0));
        const float sh1  = fmaxf(-16000.0f, fminf(16000.0f, base1 + lb1));
        out.x = pack_h2(__float2half_rn(1.0f), __hneg(__float2half_rn(sh0)));
        out.y = pack_h2(__float2half_rn(1.0f), __hneg(__float2half_rn(sh1)));
    } else {
        out.x = 0u;
        out.y = 0u;
    }
    return out;
}

// ============================================================================
// 3. Exact FP32 Forward Cone Opening (`t = 0 .. T_CONE - 1`, fixed s_0 = 0!)
//    - Uses <= 20.5 KiB dynamic SMEM (0 B static SMEM), 0 LUT loads, 0 spills!
//    - Writes normalized Full-FP16 DP to g_dp_buf bank 0 for ALL N_SUB states
//      and coalesced race-free uint8_t merge BP for t = T_CONE - 1!
//    - Zeros unused padding tile slots (m >= bt) to prevent stale NaN/Inf.
// ============================================================================
template <int B, int K_SHIFT>
__device__ __noinline__ void v18_gss_cone64_open(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    const V18GssMeta* const s_bm  = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const float4* const X_quads   = s_bm->X_quads;
    uint8_t* const      bp        = s_bm->bp;
    const uint32_t      tile_pack = s_bm->tile_pack;
    const uint32_t      W_loc     = s_bm->W_loc;
    const uint32_t wave_tile_base =  tile_pack        & 0x3FFu;
    const uint32_t wave_n_tiles   = (tile_pack >> 10) & 0x3FFu;
    const uint32_t u_n_tiles      = (tile_pack >> 20) & 0x3FFu;
    const uint64_t pol_el         = v13_l2_policy_evict_last();
    const uint64_t pol_ef         = v13_l2_policy_evict_first();

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t total_sl = W_loc * G::M_SLICE;

    float* s_a   = reinterpret_cast<float*>(s_dyn_smem); // 4096 f32 = 16 KiB
    float* s_b   = s_a + 4096u;                          // 1024 f32 =  4 KiB
    float* s_red = s_b + 1024u;                          //   32 f32 = 128 B (ends at 20,608 B < 24,576 B!)

    #pragma unroll 1
    for (uint32_t t_slot = blockIdx.x; t_slot < total_sl; t_slot += gridDim.x) {
        const uint32_t w_l      = (B == 3) ? (t_slot >> 5) : (t_slot >> 4);
        const uint32_t ml       = (B == 3) ? (t_slot & 31u) : (t_slot & 15u);
        const uint32_t tile_idx = wave_tile_base + t_slot;
        const uint32_t lane_off = (B == 3) ? (((ml & 7u) << 2) | (ml >> 3))
                                           : (((ml & 7u) << 1) | (ml >> 3));
        uint16_t* const dp_u16_w = reinterpret_cast<uint16_t*>(g_dp_buf)
                                 + (size_t)w_l * (size_t)G::N_SUB * (size_t)G::M_SLICE;

        if (t_slot >= wave_n_tiles) {
            #pragma unroll 1
            for (uint32_t dst = tid; dst < G::N_SUB; dst += 1024u) {
                v18_st_dp_na_el_u16(&dp_u16_w[(size_t)dst * (size_t)G::M_SLICE + lane_off], 0u, pol_el);
            }
            continue;
        }

        const float4* const x_tile = X_quads + (size_t)tile_idx * 64u;
        const float4 x0 = ld_cg_f4(&x_tile[0]);
        const float4 x1 = ld_cg_f4(&x_tile[1]);
        const float4 x2 = ld_cg_f4(&x_tile[2]);

        // Tree expansion for t = 0 .. min(T_TREE, 4) - 1 (exact FP32, s_0 = 0!)
        if constexpr (B == 3) {
            const float4 x3 = ld_cg_f4(&x_tile[3]);
            if (tid < 8u)   s_b[tid] = v18_edge_cost_otf(tid, x0);
            __syncthreads();
            if (tid < 64u)  s_a[tid] = s_b[tid >> 3] + v18_edge_cost_otf(tid, x1);
            __syncthreads();
            if (tid < 512u) s_b[tid] = s_a[tid >> 3] + v18_edge_cost_otf(tid, x2);
            __syncthreads();
            #pragma unroll 1
            for (uint32_t s = tid; s < 4096u; s += 1024u) {
                s_a[s] = s_b[s >> 3] + v18_edge_cost_otf(s, x3);
            }
            __syncthreads();
        } else if constexpr (B == 4) {
            if (tid < 16u)  s_a[tid] = v18_edge_cost_otf(tid, x0);
            __syncthreads();
            if (tid < 256u) s_b[tid] = s_a[tid >> 4] + v18_edge_cost_otf(tid, x1);
            __syncthreads();
            #pragma unroll 1
            for (uint32_t s = tid; s < 4096u; s += 1024u) {
                s_a[s] = s_b[s >> 4] + v18_edge_cost_otf(s, x2);
            }
            __syncthreads();
        } else { // B == 5
            if (tid < 32u) s_b[tid] = v18_edge_cost_otf(tid, x0);
            __syncthreads();
            s_a[tid] = s_b[tid >> 5] + v18_edge_cost_otf(tid, x1);
            __syncthreads();
        }

        // Exact min across s_a[0 .. tree_lim - 1] for optimal FP16 centering
        constexpr uint32_t TREE_LIM = (B == 5) ? 1024u : 4096u;
        float mn = 1e30f;
        #pragma unroll 1
        for (uint32_t s = tid; s < TREE_LIM; s += 1024u) mn = fminf(mn, s_a[s]);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mn = fminf(mn, __shfl_xor_sync(0xFFFFFFFFu, mn, off));
        if (lane_id == 0u) s_red[warp_id] = mn;
        __syncthreads();
        if (warp_id == 0u) {
            float v = s_red[lane_id];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v = fminf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
            if (lane_id == 0u) s_red[0] = v;
        }
        __syncthreads();
        const float min_tree = s_red[0];

        // Merge BP destination pointer (t = T_CONE - 1, tile-major uint8_t, 100% coalesced!)
        const uint32_t slice_tb    = wave_tile_base + w_l * G::M_SLICE;
        const uint32_t bt          = (slice_tb + G::M_SLICE <= u_n_tiles) ? G::M_SLICE : (u_n_tiles - slice_tb);
        const bool     use_pack    = v18_gss_use_pack<B, K_SHIFT>(bt);
        const size_t   body_stride = v18_gss_body_stride<B, K_SHIFT>(bt, use_pack);
        uint8_t* const bp_merge    = bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL
                                   + (size_t)G::T_BODY * body_stride
                                   + (size_t)ml * (size_t)G::N_SUB;

        if constexpr (B == 3 && G::T_CONE == 6) {
            // K_SHIFT in {0, 1} for B=3: t=4 (tree -> 32768) + t=5 (merge over P_MERGE in {2, 4})
            const float4 x4 = ld_cg_f4(&x_tile[4]);
            const float4 x5 = ld_cg_f4(&x_tile[5]);
            const float lb4 = v13_quad_lb(x4) - (x4.x * x4.x + x4.y * x4.y + x4.z * x4.z + x4.w * x4.w);
            const float lb5 = v13_quad_lb(x5) - (x5.x * x5.x + x5.y * x5.y + x5.z * x5.z + x5.w * x5.w);
            const float ref = min_tree + lb4 + lb5;
            #pragma unroll 1
            for (uint32_t dst = tid; dst < G::N_SUB; dst += 1024u) {
                float    best_c = 1e30f;
                uint32_t best_p = 0u;
                #pragma unroll
                for (uint32_t p = 0u; p < G::P_MERGE; ++p) {
                    const uint32_t e5 = (p << G::WS_SUB) | dst;
                    const uint32_t s5 = e5 >> 3;
                    const uint32_t s4 = s5 >> 3;
                    const float    c  = s_a[s4] + v18_edge_cost_otf(s5, x4) + v18_edge_cost_otf(e5, x5);
                    if (c < best_c) { best_c = c; best_p = p; }
                }
                if constexpr (G::P_MERGE > 1u) st_bp_na_ef_u8(&bp_merge[dst], (uint8_t)best_p, pol_ef);
                const float bc = fmaxf(-30000.0f, fminf(30000.0f, best_c - ref));
                v18_st_dp_na_el_u16(&dp_u16_w[(size_t)dst * (size_t)G::M_SLICE + lane_off],
                                    __half_as_ushort(__float2half_rn(bc)), pol_el);
            }
        } else {
            // Fast path (ALL widths at K_SHIFT=3 & K_SHIFT=2; B=4/5 at all K_SHIFT):
            const float4 xm  = ld_cg_f4(&x_tile[G::T_CONE - 1]);
            const float  lbm = v13_quad_lb(xm) - (xm.x * xm.x + xm.y * xm.y + xm.z * xm.z + xm.w * xm.w);
            const float  ref = min_tree + lbm;
            #pragma unroll 1
            for (uint32_t dst = tid; dst < G::N_SUB; dst += 1024u) {
                float    best_c = 1e30f;
                uint32_t best_p = 0u;
                #pragma unroll
                for (uint32_t p = 0u; p < G::P_MERGE; ++p) {
                    const uint32_t e   = (p << G::WS_SUB) | dst;
                    const uint32_t src = e >> B;
                    const float    c   = s_a[src] + v18_edge_cost_otf(e, xm);
                    if (c < best_c) { best_c = c; best_p = p; }
                }
                if constexpr (G::P_MERGE > 1u) st_bp_na_ef_u8(&bp_merge[dst], (uint8_t)best_p, pol_ef);
                const float bc = fmaxf(-30000.0f, fminf(30000.0f, best_c - ref));
                v18_st_dp_na_el_u16(&dp_u16_w[(size_t)dst * (size_t)G::M_SLICE + lane_off],
                                    __half_as_ushort(__float2half_rn(bc)), pol_el);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. B=3 Full-FP16 HMMA.1688 2-Step Fused & 1-Step Tail Engines (0 Spills!)
//    - M_SLICE = 32, 4x256 named-barrier sub-CTAs (192 sub-CTAs across 48 SMs)
//    - 16 KiB XOR-swizzled s_mid, 0 B static SMEM, 1-POPC OTF Zero-LUT!
// ============================================================================
template <int K_SHIFT>
__device__ __noinline__ void v18_gss_b3_sweep_2s(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<3, K_SHIFT>;
    constexpr uint32_t X_BITS  = G::WS_SUB - 6u;
    constexpr uint32_t N_X     = 1u << X_BITS;
    constexpr size_t   DP_STEP = (size_t)G::N_SUB; // (N_SUB >> 3) * 8 uint2s

    const V18GssMeta* const   s_bm   = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint32_t            dp_bk  = s_bm->dp_bk;
    const uint32_t            W_loc  = s_bm->W_loc;
    const uint32_t          s_c7_off = s_bm->s_c7_off;
    const uint2* __restrict__ dp_in  = g_dp_buf + (size_t)dp_bk * V15_BANK_U2;
    uint2* __restrict__       dp_out = g_dp_buf + (size_t)(dp_bk ^ 1u) * V15_BANK_U2;
    const uint2* __restrict__ s_a    = s_dyn_smem + G::OFF_A_U2;
    const uint64_t pol_el            = v13_l2_policy_evict_last();
    const uint64_t pol_ef            = v13_l2_policy_evict_first();

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint64_t D64_OTF  = ((uint64_t)M_OTF) << (G::WS_SUB + 12u);
    const uint32_t D_LO_OTF = (uint32_t)D64_OTF;
    const uint32_t D_HI_OTF = (uint32_t)(D64_OTF >> 32);
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t x_sub   = warp_id >> 3;
    const uint32_t w_idx   = warp_id & 7u;
    const uint32_t sub_bar = x_sub + 1u;
    const uint32_t sub_id  = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_str = gridDim.x << 2;
    uint2* const   s_mid   = s_dyn_smem + (size_t)x_sub * 512u; // 4 KiB/sub-CTA = 16 KiB total
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[(w_idx << 3) | (g ^ w_idx)]);
    const uint32_t bp_off  = (t_in << 3) | g;

    const uint32_t total_items = W_loc * N_X;
    #pragma unroll 1
    for (uint32_t item = sub_id; item < total_items; item += sub_str) {
        const uint32_t w_l  = item >> X_BITS;
        const uint32_t x_lo = item & (N_X - 1u);
        const bool     pk   = (s_bm->pack[w_l] != 0u);
        const uint32_t bt   = s_bm->bt[w_l];

        // --- st == 0: src = (a << (WS_SUB-3)) | (w_idx << X_BITS) | x_lo ---
        {
            const uint2 af0 = s_a[(w_l << 7) | lane_id];
            const uint2 af1 = s_a[(w_l << 7) | 32u | lane_id];
            const uint32_t d_base = (w_idx << (X_BITS + 3u)) | (x_lo << 3);
            const uint32_t s0_b   = (w_idx << X_BITS) | x_lo;
            const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            const uint2* dp_p = dp_in + (size_t)w_l * (size_t)G::N_SUB * 8u + (size_t)s0_b * 8u + g;
            uint2 dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
            uint32_t b01_0, b23_0, b01_1, b23_1;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

            {
                const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
                mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
                uint32_t d0, d1;
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
            }
            {
                const uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1;
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
            }

            const uint2 r0 = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
            const uint2 r1 = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
            s_mid[swiz_col((w_idx << 3) | n0, g)] = r0;
            s_mid[swiz_col((w_idx << 3) | n1, g)] = r1;

            uint8_t* const sp0 = s_bm->bp0[w_l];
            if (pk) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
            else    flush_bp_v13_planar_tail_n8<3>(sp0, bt, s0_b, k01_0, k23_0, k01_1, k23_1, g, t_in, pol_ef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");

        // --- st == 1: dst = (x_lo << 6) | (w_idx << 3) | y1 ---
        {
            const uint2 af0 = s_a[(w_l << 7) | 64u | lane_id];
            const uint2 af1 = s_a[(w_l << 7) | 96u | lane_id];
            const uint32_t d_base = (x_lo << 6) | (w_idx << 3);
            const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint32_t sdp_off = s_mid_st1_base;
            uint2 dp;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x), "=r"(dp.y) : "r"(sdp_off));
            sdp_off += 512u;
            uint32_t b01_0, b23_0, b01_1, b23_1;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

            {
                const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t dpx = dp.x, dpy = dp.y;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x), "=r"(dp.y) : "r"(sdp_off));
                sdp_off += 512u;
                mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t dpx = dp.x, dpy = dp.y;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x), "=r"(dp.y) : "r"(sdp_off));
                sdp_off += 512u;
                uint32_t d0, d1;
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
                h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
            }
            {
                const uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1;
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
            }

            uint2* const dout_w = dp_out + (size_t)w_l * (size_t)G::N_SUB * 8u;
            const uint2 r0 = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
            const uint2 r1 = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
            st_dp_na_el_u64(&dout_w[(size_t)(d_base + n0) * 8u + g], r0, pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)(d_base + n1) * 8u + g], r1, pol_el);

            const uint32_t g8  = d_base >> 3;
            uint8_t* const sp1 = s_bm->bp1[w_l];
            if (pk) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
            else    flush_bp_v13_planar_tail_n8<3>(sp1, bt, g8, k01_0, k23_0, k01_1, k23_1, g, t_in, pol_ef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }
}

template <int K_SHIFT>
__device__ __noinline__ void v18_gss_b3_sweep_1s(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<3, K_SHIFT>;
    constexpr uint32_t G8_BITS = G::WS_SUB - 3u;
    constexpr uint32_t N_G8    = 1u << G8_BITS;
    constexpr size_t   DP_STEP = (size_t)G::N_SUB;

    const V18GssMeta* const   s_bm   = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint32_t            dp_bk  = s_bm->dp_bk;
    const uint32_t            W_loc  = s_bm->W_loc;
    const uint32_t          s_c7_off = s_bm->s_c7_off;
    const uint2* __restrict__ dp_in  = g_dp_buf + (size_t)dp_bk * V15_BANK_U2;
    uint2* __restrict__       dp_out = g_dp_buf + (size_t)(dp_bk ^ 1u) * V15_BANK_U2;
    const uint2* __restrict__ s_a    = s_dyn_smem + G::OFF_A_U2;
    const uint64_t pol_el            = v13_l2_policy_evict_last();
    const uint64_t pol_ef            = v13_l2_policy_evict_first();

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint64_t D64_OTF  = ((uint64_t)M_OTF) << (G::WS_SUB + 12u);
    const uint32_t D_LO_OTF = (uint32_t)D64_OTF;
    const uint32_t D_HI_OTF = (uint32_t)(D64_OTF >> 32);
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);
    const uint32_t bp_off   = (t_in << 3) | g;

    const uint32_t gw          = blockIdx.x * 32u + warp_id;
    const uint32_t tw          = gridDim.x * 32u;
    const uint32_t total_items = W_loc * N_G8;

    #pragma unroll 1
    for (uint32_t item = gw; item < total_items; item += tw) {
        const uint32_t w_l    = item >> G8_BITS;
        const uint32_t d_hi   = item & (N_G8 - 1u);
        const uint32_t d_base = d_hi << 3;
        const uint2    af0    = s_a[(w_l << 6) | lane_id];
        const uint2    af1    = s_a[(w_l << 6) | 32u | lane_id];
        const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
        uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
        const uint2* dp_p = dp_in + (size_t)w_l * (size_t)G::N_SUB * 8u + (size_t)d_hi * 8u + g;
        uint2 dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
        uint32_t b01_0, b23_0, b01_1, b23_1;
        uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

        {
            const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
            const uint32_t dpx = dp.x, dpy = dp.y;
            dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
            mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
            mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
        }
        #pragma unroll 1
        for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
            const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
            const uint32_t dpx = dp.x, dpy = dp.y;
            dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
            uint32_t d0, d1;
            mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
            h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
            mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
            h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
        }
        {
            const uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
            uint32_t d0, d1;
            mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
            h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
            mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
            h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
        }

        uint2* const dout_w = dp_out + (size_t)w_l * (size_t)G::N_SUB * 8u;
        st_dp_na_el_u64(&dout_w[(size_t)(d_base + n0) * 8u + g],
                        make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410)), pol_el);
        st_dp_na_el_u64(&dout_w[(size_t)(d_base + n1) * 8u + g],
                        make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632)), pol_el);

        uint8_t* const sp0 = s_bm->bp0[w_l];
        if (s_bm->pack[w_l] != 0u) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, d_hi, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
        else                       flush_bp_v13_planar_tail_n8<3>(sp0, s_bm->bt[w_l], d_hi, k01_0, k23_0, k01_1, k23_1, g, t_in, pol_ef);
    }
}

// ============================================================================
// 5. B=4 Full-FP16 HMMA.1688 2-Step Fused Engine (0 Spills, 0 Tail Steps!)
//    - M_SLICE = 16, 2x512 named-barrier sub-CTAs (96 sub-CTAs across 48 SMs)
//    - Exact 100% SM balance on 96t/48t, 89% on 128t, 16 KiB XOR-swizzled s_mid!
//    - 1-POPC OTF Zero-LUT, 1 DP load shared across 2 N=8 HMMAs, PACK16 BP!
// ============================================================================
template <int K_SHIFT>
__device__ __noinline__ void v18_gss_b4_sweep_2s(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<4, K_SHIFT>;
    constexpr uint32_t X_BITS  = G::WS_SUB - 8u;
    constexpr uint32_t N_X     = 1u << X_BITS;
    constexpr size_t   DP_STEP = (size_t)(G::N_SUB >> 1); // (N_SUB >> 4) * 8 u32s

    const V18GssMeta* const      s_bm   = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint32_t               dp_bk  = s_bm->dp_bk;
    const uint32_t               W_loc  = s_bm->W_loc;
    const uint32_t             s_c7_off = s_bm->s_c7_off;
    const uint32_t* __restrict__ dp_in  = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)dp_bk * V15_BANK_U2);
    uint32_t* __restrict__       dp_out = reinterpret_cast<uint32_t*>(g_dp_buf + (size_t)(dp_bk ^ 1u) * V15_BANK_U2);
    const uint2* __restrict__    s_a    = s_dyn_smem + G::OFF_A_U2;
    const uint64_t pol_el               = v13_l2_policy_evict_last();
    const uint64_t pol_ef               = v13_l2_policy_evict_first();

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint64_t D64_OTF  = ((uint64_t)M_OTF) << (G::WS_SUB + 12u);
    const uint32_t D_LO_OTF = (uint32_t)D64_OTF;
    const uint32_t D_HI_OTF = (uint32_t)(D64_OTF >> 32);
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t half_cta = warp_id >> 4;
    const uint32_t w_idx    = warp_id & 15u;
    const uint32_t sub_bar  = half_cta + 1u;
    const uint32_t sub_id   = half_cta * gridDim.x + blockIdx.x;
    const uint32_t sub_str  = gridDim.x << 1;
    uint32_t* const s_mid   = reinterpret_cast<uint32_t*>(s_dyn_smem) + (size_t)half_cta * 2048u; // 8 KiB/half
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[(w_idx << 3) | (g ^ (w_idx & 7u))]);

    const uint32_t total_items = W_loc * N_X;
    #pragma unroll 1
    for (uint32_t item = sub_id; item < total_items; item += sub_str) {
        const uint32_t w_l  = item >> X_BITS;
        const uint32_t x_lo = item & (N_X - 1u);
        const bool     pk   = (s_bm->pack[w_l] != 0u);
        const uint32_t bt   = s_bm->bt[w_l];

        // --- st == 0 ---
        {
            const uint2 af0 = s_a[(w_l << 6) | lane_id];
            const uint32_t db0   = (w_idx << (X_BITS + 4u)) | (x_lo << 4);
            const uint32_t db1   = db0 | 8u;
            const uint32_t s0_b  = (w_idx << X_BITS) | x_lo;
            const uint64_t pa_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
            const uint64_t pb_64 = (uint64_t)((db1 | g) << 12) * (uint64_t)M_OTF;
            uint32_t lo_a = (uint32_t)pa_64, hi_a = (uint32_t)(pa_64 >> 32);
            uint32_t lo_b = (uint32_t)pb_64, hi_b = (uint32_t)(pb_64 >> 32);
            const uint32_t* dp_p = dp_in + (size_t)w_l * (size_t)G::N_SUB * 8u + (size_t)s0_b * 8u + g;
            uint32_t dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP;
            uint32_t b01a, b23a, b01b, b23b;
            uint32_t k01a = 0u, k23a = 0u, k01b = 0u, k23b = 0u;

            {
                const uint32_t b0a = otf_1popc_next(lo_a, hi_a, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t b0b = otf_1popc_next(lo_b, hi_b, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP;
                mma_m16n8k8_f16_f16(b01a, b23a, af0.x, af0.y, b0a, c01, c23);
                mma_m16n8k8_f16_f16(b01b, b23b, af0.x, af0.y, b0b, c01, c23);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                const uint32_t b0a = otf_1popc_next(lo_a, hi_a, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t b0b = otf_1popc_next(lo_b, hi_b, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP;
                uint32_t d0, d1;
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                h2_argmin_update(d0, b01a, k01a, ks); h2_argmin_update(d1, b23a, k23a, ks);
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                h2_argmin_update(d0, b01b, k01b, ks); h2_argmin_update(d1, b23b, k23b, ks);
            }
            {
                const uint32_t b0a = otf_1popc_next(lo_a, hi_a, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t b0b = otf_1popc_next(lo_b, hi_b, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                uint32_t d0, d1;
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                h2_argmin_update(d0, b01a, k01a, 0x000F000Fu); h2_argmin_update(d1, b23a, k23a, 0x000F000Fu);
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                h2_argmin_update(d0, b01b, k01b, 0x000F000Fu); h2_argmin_update(d1, b23b, k23b, 0x000F000Fu);
            }

            const uint32_t mb = w_idx << 4;
            s_mid[swiz_col(mb | n0, g)]      = __byte_perm(b01a, b23a, 0x5410);
            s_mid[swiz_col(mb | n1, g)]      = __byte_perm(b01a, b23a, 0x7632);
            s_mid[swiz_col(mb | 8u | n0, g)] = __byte_perm(b01b, b23b, 0x5410);
            s_mid[swiz_col(mb | 8u | n1, g)] = __byte_perm(b01b, b23b, 0x7632);

            uint8_t* const sp0 = s_bm->bp0[w_l];
            if (pk) {
                flush_bp_v13_pack16_m16_n16_b4_cs(sp0, s0_b, k01a, k23a, k01b, k23b, lane_id, pol_ef);
            } else {
                flush_bp_v13_planar_m16_n8<4>(sp0, bt, s0_b << 1,        k01a, k23a, g, t_in, pol_ef);
                flush_bp_v13_planar_m16_n8<4>(sp0, bt, (s0_b << 1) | 1u, k01b, k23b, g, t_in, pol_ef);
            }
        }
        asm volatile("bar.sync %0, 512;" :: "r"(sub_bar) : "memory");

        // --- st == 1 ---
        {
            const uint2 af0 = s_a[(w_l << 6) | 32u | lane_id];
            const uint32_t db0   = (x_lo << 8) | (w_idx << 4);
            const uint32_t db1   = db0 | 8u;
            const uint64_t pa_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
            const uint64_t pb_64 = (uint64_t)((db1 | g) << 12) * (uint64_t)M_OTF;
            uint32_t lo_a = (uint32_t)pa_64, hi_a = (uint32_t)(pa_64 >> 32);
            uint32_t lo_b = (uint32_t)pb_64, hi_b = (uint32_t)(pb_64 >> 32);
            uint32_t sdp_off = s_mid_st1_base;
            uint32_t dp;
            asm("ld.shared.u32 %0, [%1];" : "=r"(dp) : "r"(sdp_off));
            sdp_off += 512u;
            uint32_t b01a, b23a, b01b, b23b;
            uint32_t k01a = 0u, k23a = 0u, k01b = 0u, k23b = 0u;

            {
                const uint32_t b0a = otf_1popc_next(lo_a, hi_a, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t b0b = otf_1popc_next(lo_b, hi_b, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                asm("ld.shared.u32 %0, [%1];" : "=r"(dp) : "r"(sdp_off));
                sdp_off += 512u;
                mma_m16n8k8_f16_f16(b01a, b23a, af0.x, af0.y, b0a, c01, c23);
                mma_m16n8k8_f16_f16(b01b, b23b, af0.x, af0.y, b0b, c01, c23);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                const uint32_t b0a = otf_1popc_next(lo_a, hi_a, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t b0b = otf_1popc_next(lo_b, hi_b, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                asm("ld.shared.u32 %0, [%1];" : "=r"(dp) : "r"(sdp_off));
                sdp_off += 512u;
                uint32_t d0, d1;
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                h2_argmin_update(d0, b01a, k01a, ks); h2_argmin_update(d1, b23a, k23a, ks);
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                h2_argmin_update(d0, b01b, k01b, ks); h2_argmin_update(d1, b23b, k23b, ks);
            }
            {
                const uint32_t b0a = otf_1popc_next(lo_a, hi_a, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t b0b = otf_1popc_next(lo_b, hi_b, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                uint32_t d0, d1;
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                h2_argmin_update(d0, b01a, k01a, 0x000F000Fu); h2_argmin_update(d1, b23a, k23a, 0x000F000Fu);
                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                h2_argmin_update(d0, b01b, k01b, 0x000F000Fu); h2_argmin_update(d1, b23b, k23b, 0x000F000Fu);
            }

            uint32_t* const dout_w = dp_out + (size_t)w_l * (size_t)G::N_SUB * 8u;
            st_dp_na_el_u32(&dout_w[(size_t)(db0 + n0) * 8u + g], __byte_perm(b01a, b23a, 0x5410), pol_el);
            st_dp_na_el_u32(&dout_w[(size_t)(db0 + n1) * 8u + g], __byte_perm(b01a, b23a, 0x7632), pol_el);
            st_dp_na_el_u32(&dout_w[(size_t)(db1 + n0) * 8u + g], __byte_perm(b01b, b23b, 0x5410), pol_el);
            st_dp_na_el_u32(&dout_w[(size_t)(db1 + n1) * 8u + g], __byte_perm(b01b, b23b, 0x7632), pol_el);

            const uint32_t g16 = db0 >> 4;
            uint8_t* const sp1 = s_bm->bp1[w_l];
            if (pk) {
                flush_bp_v13_pack16_m16_n16_b4_cs(sp1, g16, k01a, k23a, k01b, k23b, lane_id, pol_ef);
            } else {
                flush_bp_v13_planar_m16_n8<4>(sp1, bt, g16 << 1,        k01a, k23a, g, t_in, pol_ef);
                flush_bp_v13_planar_m16_n8<4>(sp1, bt, (g16 << 1) | 1u, k01b, k23b, g, t_in, pol_ef);
            }
        }
        asm volatile("bar.sync %0, 512;" :: "r"(sub_bar) : "memory");
    }
}

// ============================================================================
// 6. B=5 Full-FP16 HMMA.1688 1-Step Batched Engine (0 Spills, 0 s_mid SMEM!)
//    - M_SLICE = 16, N = 8 per warp -> EXACT 100.0% SM balance on 48t/96t/144t!
//    - 1-POPC OTF Zero-LUT, 100% L2-resident (0.375-1.125 MiB/bank), PACK20 BP!
// ============================================================================
template <int K_SHIFT>
__device__ __noinline__ void v18_gss_b5_sweep_1s(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<5, K_SHIFT>;
    constexpr uint32_t G8_BITS = G::WS_SUB - 3u;
    constexpr uint32_t N_G8    = 1u << G8_BITS;
    constexpr size_t   DP_STEP = (size_t)(G::N_SUB >> 2); // (N_SUB >> 5) * 8 u32s

    const V18GssMeta* const      s_bm   = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint32_t               dp_bk  = s_bm->dp_bk;
    const uint32_t               W_loc  = s_bm->W_loc;
    const uint32_t             s_c7_off = s_bm->s_c7_off;
    const uint32_t* __restrict__ dp_in  = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)dp_bk * V15_BANK_U2);
    uint32_t* __restrict__       dp_out = reinterpret_cast<uint32_t*>(g_dp_buf + (size_t)(dp_bk ^ 1u) * V15_BANK_U2);
    const uint2* __restrict__    s_a    = s_dyn_smem + G::OFF_A_U2;
    const uint64_t pol_el               = v13_l2_policy_evict_last();
    const uint64_t pol_ef               = v13_l2_policy_evict_first();

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint64_t D64_OTF  = ((uint64_t)M_OTF) << (G::WS_SUB + 12u);
    const uint32_t D_LO_OTF = (uint32_t)D64_OTF;
    const uint32_t D_HI_OTF = (uint32_t)(D64_OTF >> 32);
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t gw          = blockIdx.x * 32u + warp_id;
    const uint32_t tw          = gridDim.x * 32u;
    const uint32_t total_items = W_loc * N_G8;

    #pragma unroll 1
    for (uint32_t item = gw; item < total_items; item += tw) {
        const uint32_t w_l    = item >> G8_BITS;
        const uint32_t g8     = item & (N_G8 - 1u);
        const uint32_t d_base = g8 << 3;
        const uint32_t s0_b   = g8 >> 2; // d_base >> 5
        const uint2    af0    = s_a[(w_l << 5) | lane_id];
        const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
        uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
        const uint32_t* dp_p = dp_in + (size_t)w_l * (size_t)G::N_SUB * 8u + (size_t)s0_b * 8u + g;
        uint32_t dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP;
        uint32_t b01, b23;
        uint32_t k01 = 0u, k23 = 0u;

        {
            const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
            const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
            dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP;
            mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c01, c23);
        }
        #pragma unroll 1
        for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
            const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
            const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
            dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP;
            uint32_t d0, d1;
            mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c01, c23);
            h2_argmin_update(d0, b01, k01, ks);
            h2_argmin_update(d1, b23, k23, ks);
        }
        {
            const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
            const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
            uint32_t d0, d1;
            mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c01, c23);
            h2_argmin_update(d0, b01, k01, 0x001F001Fu);
            h2_argmin_update(d1, b23, k23, 0x001F001Fu);
        }

        uint32_t* const dout_w = dp_out + (size_t)w_l * (size_t)G::N_SUB * 8u;
        st_dp_na_el_u32(&dout_w[(size_t)(d_base + n0) * 8u + g], __byte_perm(b01, b23, 0x5410), pol_el);
        st_dp_na_el_u32(&dout_w[(size_t)(d_base + n1) * 8u + g], __byte_perm(b01, b23, 0x7632), pol_el);

        uint8_t* const sp0 = s_bm->bp0[w_l];
        if (s_bm->pack[w_l] != 0u) v18_gss_flush_bp_pack20<G::N_SUB>(sp0, g8, k01, k23, g, t_in, lane_id, pol_ef);
        else                       flush_bp_v13_planar_m16_n8<5>(sp0, s_bm->bt[w_l], g8, k01, k23, g, t_in, pol_ef);
    }
}

// ============================================================================
// 7. Parallel Deterministic Argmin & Exact 64-Step Backtrack (`t = 63 -> 0`)
//    - Recovers exact edge e_t = (p << Ws_sub) | st in [0, 2^(20-K_SHIFT))
//    - Guaranteed mathematically to end at s_0 == 0 after step t = 0!
//    - Writes slot->edges[tile_idx][0..63] and slot->closed[tile_idx] = 1u!
// ============================================================================
template <int B, int K_SHIFT>
__device__ __noinline__ void v18_gss_cone64_finish(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    const V18GssMeta* const s_bm  = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint32_t          dp_bk = s_bm->dp_bk;
    const uint8_t* const    bp    = s_bm->bp;
    WavaCacheSlot* const    slot  = s_bm->slot;
    const uint32_t tile_pack      = s_bm->tile_pack;
    const uint32_t wave_tile_base =  tile_pack        & 0x3FFu;
    const uint32_t wave_n_tiles   = (tile_pack >> 10) & 0x3FFu;
    const uint32_t u_n_tiles      = (tile_pack >> 20) & 0x3FFu;
    const void* const dp_final    = g_dp_buf + (size_t)dp_bk * V15_BANK_U2;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    float*    s_mc = reinterpret_cast<float*>(s_dyn_smem);
    uint32_t* s_ms = reinterpret_cast<uint32_t*>(s_mc + 32u);

    #pragma unroll 1
    for (uint32_t t_slot = blockIdx.x; t_slot < wave_n_tiles; t_slot += gridDim.x) {
        const uint32_t tile_idx = wave_tile_base + t_slot;
        const uint32_t w_l      = (B == 3) ? (t_slot >> 5) : (t_slot >> 4);
        const uint32_t ml       = (B == 3) ? (t_slot & 31u) : (t_slot & 15u);
        const uint32_t g_m      = ml & 7u;
        const uint32_t sub_m    = ml >> 3;

        float    best_c = FLT_MAX;
        uint32_t best_s = 0u;
        #pragma unroll 1
        for (uint32_t s = tid; s < G::N_SUB; s += 1024u) {
            uint32_t v2;
            if constexpr (B == 3) {
                const uint2* p  = reinterpret_cast<const uint2*>(dp_final) + (size_t)w_l * (size_t)G::N_SUB * 8u;
                const uint2  u2 = ld_cg_u64(&p[(size_t)s * 8u + g_m]);
                v2 = (sub_m >= 2u) ? u2.y : u2.x;
            } else {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(dp_final) + (size_t)w_l * (size_t)G::N_SUB * 8u;
                v2 = ld_cg_u32(&p[(size_t)s * 8u + g_m]);
            }
            const float v = __half2float((sub_m & 1u) ? unpack_hi_h(v2) : unpack_lo_h(v2));
            if (v < best_c || (v == best_c && s < best_s)) { best_c = v; best_s = s; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off);
            const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
            if (oc < best_c || (oc == best_c && os < best_s)) { best_c = oc; best_s = os; }
        }
        if (lane_id == 0u) { s_mc[warp_id] = best_c; s_ms[warp_id] = best_s; }
        __syncthreads();

        if (tid == 0u) {
            float    fc = s_mc[0];
            uint32_t fs = s_ms[0];
            #pragma unroll 1
            for (int w = 1; w < 32; ++w) {
                if (s_mc[w] < fc || (s_mc[w] == fc && s_ms[w] < fs)) { fc = s_mc[w]; fs = s_ms[w]; }
            }

            const uint32_t slice_tb    = wave_tile_base + w_l * G::M_SLICE;
            const uint32_t bt          = (slice_tb + G::M_SLICE <= u_n_tiles) ? G::M_SLICE : (u_n_tiles - slice_tb);
            const bool     use_pack    = v18_gss_use_pack<B, K_SHIFT>(bt);
            const size_t   body_stride = v18_gss_body_stride<B, K_SHIFT>(bt, use_pack);
            const uint8_t* bp_slice    = bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;

            uint32_t st = fs;
            #pragma unroll 1
            for (int t = 63; t >= G::T_CONE; --t) {
                const uint8_t* sp = bp_slice + (size_t)(t - G::T_CONE) * body_stride;
                const uint32_t p  = v18_gss_read_bp_step<B, G::N_SUB>(sp, bt, !use_pack, ml, st);
                const uint32_t e  = (p << G::WS_SUB) | st;
                st_cg_i32(&slot->edges[tile_idx][t], (int32_t)e);
                st = e >> B;
            }
            // Merge step t = T_CONE - 1
            {
                uint32_t p = 0u;
                if constexpr (G::P_MERGE > 1u) {
                    const uint8_t* sp_m = bp_slice + (size_t)G::T_BODY * body_stride + (size_t)ml * (size_t)G::N_SUB;
                    p = (uint32_t)ld_cg_u8(&sp_m[st]);
                }
                const uint32_t e = (p << G::WS_SUB) | st;
                st_cg_i32(&slot->edges[tile_idx][G::T_CONE - 1], (int32_t)e);
                st = e >> B;
            }
            // Deterministic tree steps t = T_CONE - 2 .. 0 (p == 0 identically -> ends at s_0 == 0!)
            #pragma unroll
            for (int t = G::T_CONE - 2; t >= 0; --t) {
                const uint32_t e = st;
                st_cg_i32(&slot->edges[tile_idx][t], (int32_t)e);
                st = e >> B;
            }
            st_cg_u8(&slot->closed[tile_idx], 1u);
        }
        __syncthreads();
    }
}

// ============================================================================
// 8. Top-Level Isolated Driver: `v18_gss_cone64_driver<B>`
//    - Called inside `k_pair_fwd_g_w` whenever `s_action == 1u && is_gss_req`
//      and `v18_gss_cone64_enabled<B>()` is true.
//    - Zero static SMEM, <= 25 KiB dynamic SMEM, 0 B/0 B spills on ALL 3 widths!
// ============================================================================
template <int B, int K_SHIFT = v18_gss_k_shift<B>()>
__device__ __noinline__ void v18_gss_cone64_driver(
    const float4* __restrict__ X_quads,
    uint8_t* __restrict__ bp,
    uint2* __restrict__ s_dyn_smem,
    const uint32_t* __restrict__ s_c7,
    WavaCacheSlot* __restrict__ slot,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t u_n_tiles)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    const uint32_t tid      = threadIdx.x;
    const uint32_t wave_cap = G::W_MAX * G::M_SLICE;

    uint2* const      s_a  = s_dyn_smem + G::OFF_A_U2;
    V18GssMeta* const s_bm = reinterpret_cast<V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);

    if (tid == 0u) {
        s_bm->X_quads   = X_quads;
        s_bm->bp        = bp;
        s_bm->slot      = slot;
        s_bm->barrier   = barrier;
        s_bm->u_n_tiles = u_n_tiles;
        s_bm->wave_tb   = 0u;
        s_bm->s_c7_off  = (uint32_t)__cvta_generic_to_shared(s_c7);
        s_bm->bexp      = barrier_exp;
        s_bm->bexp_ptr  = &barrier_exp;
    }
    __syncthreads();

    auto sync_grid = [&]() {
        uint32_t be = s_bm->bexp;
        grid_barrier_v13(s_bm->barrier, be);
        if (tid == 0u) s_bm->bexp = be;
        __syncthreads();
    };

    #pragma unroll 1
    while (s_bm->wave_tb < s_bm->u_n_tiles) {
        if (tid == 0u) {
            const uint32_t wtb   = s_bm->wave_tb;
            const uint32_t nt    = s_bm->u_n_tiles;
            const uint32_t rem   = nt - wtb;
            const uint32_t wn    = (rem < wave_cap) ? rem : wave_cap;
            s_bm->W_loc     = (wn + G::M_SLICE - 1u) / G::M_SLICE;
            s_bm->tile_pack = v18_pack_tiles(wtb, wn, nt);
            s_bm->dp_bk     = 0u;
            s_bm->t_step    = G::T_CONE;
        }
        __syncthreads();

        // Phase 1: Exact FP32 Forward Cone Opening (t = 0 .. T_CONE - 1) -> bank 0
        v18_gss_cone64_open<B, K_SHIFT>(s_dyn_smem);
        sync_grid();

        // Phase 2: Full-FP16 HMMA.1688 Body (t = T_CONE .. 63)
        if constexpr (B == 3) {
            #pragma unroll 1
            while (s_bm->t_step + 1 < 64) {
                const uint32_t W_loc = s_bm->W_loc;
                const uint32_t wtb   = s_bm->wave_tb;
                const uint32_t nt    = s_bm->u_n_tiles;
                const uint32_t dp_bk = s_bm->dp_bk;
                const int      t     = s_bm->t_step;
                if (tid < W_loc * 128u) {
                    const uint32_t w_l   = tid >> 7;
                    const uint32_t st_o  = (tid >> 6) & 1u;
                    const uint32_t sub_m = (tid >> 5) & 1u;
                    const uint32_t l_id  = tid & 31u;
                    const uint2*   din_w = g_dp_buf + (size_t)dp_bk * V15_BANK_U2 + (size_t)w_l * (size_t)G::N_SUB * 8u;
                    s_a[tid] = v18_gss_make_a_frag<3, G::N_SUB>(
                        s_bm->X_quads, din_w, wtb + (w_l << 5) + (sub_m << 4), sub_m,
                        nt, (uint32_t)(t + (int)st_o), l_id, (st_o == 0u));
                }
                if (tid < W_loc) {
                    const uint32_t slice_tb = wtb + (tid << 5);
                    const uint32_t bt       = (slice_tb + 32u <= nt) ? 32u : (nt - slice_tb);
                    const bool     pk       = v18_gss_use_pack<3, K_SHIFT>(bt);
                    const size_t   str      = v18_gss_body_stride<3, K_SHIFT>(bt, pk);
                    uint8_t* const bp_s     = s_bm->bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;
                    s_bm->bt[tid]   = bt;
                    s_bm->pack[tid] = pk ? 1u : 0u;
                    s_bm->bp0[tid]  = bp_s + (size_t)(t - G::T_CONE) * str;
                    s_bm->bp1[tid]  = bp_s + (size_t)(t + 1 - G::T_CONE) * str;
                }
                __syncthreads();

                v18_gss_b3_sweep_2s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (tid == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 2; }
                __syncthreads();
            }
            if (s_bm->t_step < 64) {
                const uint32_t W_loc = s_bm->W_loc;
                const uint32_t wtb   = s_bm->wave_tb;
                const uint32_t nt    = s_bm->u_n_tiles;
                const uint32_t dp_bk = s_bm->dp_bk;
                const int      t     = s_bm->t_step;
                if (tid < W_loc * 64u) {
                    const uint32_t w_l   = tid >> 6;
                    const uint32_t sub_m = (tid >> 5) & 1u;
                    const uint32_t l_id  = tid & 31u;
                    const uint2*   din_w = g_dp_buf + (size_t)dp_bk * V15_BANK_U2 + (size_t)w_l * (size_t)G::N_SUB * 8u;
                    s_a[tid] = v18_gss_make_a_frag<3, G::N_SUB>(
                        s_bm->X_quads, din_w, wtb + (w_l << 5) + (sub_m << 4), sub_m,
                        nt, (uint32_t)t, l_id, true);
                }
                if (tid < W_loc) {
                    const uint32_t slice_tb = wtb + (tid << 5);
                    const uint32_t bt       = (slice_tb + 32u <= nt) ? 32u : (nt - slice_tb);
                    const bool     pk       = v18_gss_use_pack<3, K_SHIFT>(bt);
                    const size_t   str      = v18_gss_body_stride<3, K_SHIFT>(bt, pk);
                    uint8_t* const bp_s     = s_bm->bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;
                    s_bm->bt[tid]   = bt;
                    s_bm->pack[tid] = pk ? 1u : 0u;
                    s_bm->bp0[tid]  = bp_s + (size_t)(t - G::T_CONE) * str;
                }
                __syncthreads();

                v18_gss_b3_sweep_1s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (tid == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 1; }
                __syncthreads();
            }
        } else if constexpr (B == 4) {
            // T_CONE = 4 for all K_SHIFT in [0..3] -> T_BODY = 60 = 30 x 2-step (0 tails!)
            #pragma unroll 1
            while (s_bm->t_step + 1 < 64) {
                const uint32_t W_loc = s_bm->W_loc;
                const uint32_t wtb   = s_bm->wave_tb;
                const uint32_t nt    = s_bm->u_n_tiles;
                const uint32_t dp_bk = s_bm->dp_bk;
                const int      t     = s_bm->t_step;
                if (tid < W_loc * 64u) {
                    const uint32_t  w_l   = tid >> 6;
                    const uint32_t  st_o  = (tid >> 5) & 1u;
                    const uint32_t  l_id  = tid & 31u;
                    const uint32_t* din_w = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)dp_bk * V15_BANK_U2)
                                          + (size_t)w_l * (size_t)G::N_SUB * 8u;
                    s_a[tid] = v18_gss_make_a_frag<4, G::N_SUB>(
                        s_bm->X_quads, din_w, wtb + (w_l << 4), 0u,
                        nt, (uint32_t)(t + (int)st_o), l_id, (st_o == 0u));
                }
                if (tid < W_loc) {
                    const uint32_t slice_tb = wtb + (tid << 4);
                    const uint32_t bt       = (slice_tb + 16u <= nt) ? 16u : (nt - slice_tb);
                    const bool     pk       = v18_gss_use_pack<4, K_SHIFT>(bt);
                    const size_t   str      = v18_gss_body_stride<4, K_SHIFT>(bt, pk);
                    uint8_t* const bp_s     = s_bm->bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;
                    s_bm->bt[tid]   = bt;
                    s_bm->pack[tid] = pk ? 1u : 0u;
                    s_bm->bp0[tid]  = bp_s + (size_t)(t - G::T_CONE) * str;
                    s_bm->bp1[tid]  = bp_s + (size_t)(t + 1 - G::T_CONE) * str;
                }
                __syncthreads();

                v18_gss_b4_sweep_2s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (tid == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 2; }
                __syncthreads();
            }
        } else { // B == 5
            #pragma unroll 1
            while (s_bm->t_step < 64) {
                const uint32_t W_loc = s_bm->W_loc;
                const uint32_t wtb   = s_bm->wave_tb;
                const uint32_t nt    = s_bm->u_n_tiles;
                const uint32_t dp_bk = s_bm->dp_bk;
                const int      t     = s_bm->t_step;
                if (tid < W_loc * 32u) {
                    const uint32_t  w_l   = tid >> 5;
                    const uint32_t  l_id  = tid & 31u;
                    const uint32_t* din_w = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)dp_bk * V15_BANK_U2)
                                          + (size_t)w_l * (size_t)G::N_SUB * 8u;
                    s_a[tid] = v18_gss_make_a_frag<5, G::N_SUB>(
                        s_bm->X_quads, din_w, wtb + (w_l << 4), 0u,
                        nt, (uint32_t)t, l_id, true);
                }
                if (tid < W_loc) {
                    const uint32_t slice_tb = wtb + (tid << 4);
                    const uint32_t bt       = (slice_tb + 16u <= nt) ? 16u : (nt - slice_tb);
                    const bool     pk       = v18_gss_use_pack<5, K_SHIFT>(bt);
                    const size_t   str      = v18_gss_body_stride<5, K_SHIFT>(bt, pk);
                    uint8_t* const bp_s     = s_bm->bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;
                    s_bm->bt[tid]   = bt;
                    s_bm->pack[tid] = pk ? 1u : 0u;
                    s_bm->bp0[tid]  = bp_s + (size_t)(t - G::T_CONE) * str;
                }
                __syncthreads();

                v18_gss_b5_sweep_1s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (tid == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 1; }
                __syncthreads();
            }
        }

        // Phase 3: Parallel Deterministic Argmin + Exact 64-Step Backtrack -> slot->edges & closed=1
        v18_gss_cone64_finish<B, K_SHIFT>(s_dyn_smem);

        if (tid == 0u) s_bm->wave_tb = s_bm->wave_tb + wave_cap;
        __syncthreads();
        if (s_bm->wave_tb < s_bm->u_n_tiles) {
            sync_grid();
        }
    }
    if (tid == 0u) *(s_bm->bexp_ptr) = s_bm->bexp;
    __syncthreads();
}

// ============================================================================
// 9. Phase C Annihilator Helpers (32-Step BI-WAVA Short Bridge + nu==0 Fast Exit)
// ============================================================================
// NOTE: In q7x_hotswap_v16_2.cu, V13_SHORT_BRIDGE was ONLY wired inside the
// legacy 1-sided v13_wava_eval_checkpoint, NOT in BI-WAVA evaluators
// (v16_biwava_eval_dedup / w10_biwava_eval_dedup / v16_b5_tail_eval)!
//
// `v18_biwava_pin_unclosed<B>` fixes BI-WAVA Short Bridge cleanly:
//   - Recommended flags: -DV13_SHORT_BRIDGE=1 -DV13_BRIDGE_B3=30 -DV13_BRIDGE_B4=32 -DV13_BRIDGE_B5=32
//     (0 tail steps in Phase C on ALL 3 widths: B3=18=6x3, B4=24=12x2, B5=26x1!)
//   - Centers kept trunk [u_lo .. v_hi) of length (64 - PHASEC_LEN) containing TM
//     to maximize min(u_lo + OV, 64 + OV - v_hi) >= 28..32 steps (5x-10x flush!):
//       B=3 (TM=32, OV=13, BR=30 -> KEPT=34): u_lo=15, v_hi=49 (margins 28, 28)
//       B=4 (TM=48, OV=16, BR=32 -> KEPT=32): u_lo=16, v_hi=48 (margins 32, 32)
//       B=5 (TM=50, OV=14, BR=32 -> KEPT=32): u_lo=18, v_hi=50 (margins 32, 28)
//   - Emits kept edges into slot->edges[tile_idx], sets exact (pin_st=sb, pin_end=sf,
//     pin_shift=(v_hi + cut - FB_OFF) & 63), and atomically bumps g_wava_unclosed_cnt!
// ============================================================================

template <int B>
__host__ __device__ constexpr int v18_biwava_trunk_u_lo() {
    constexpr int TM   = v15_tm<B>();
    constexpr int KEPT = 64 - v13_bridge_len<B>();
    constexpr int ideal = 32 - (KEPT / 2);
    constexpr int lo_c  = (ideal > TM) ? TM : ideal;
    return (lo_c < TM - KEPT) ? (TM - KEPT) : lo_c;
}

template <int B>
__host__ __device__ constexpr int v18_biwava_trunk_v_hi() {
    return v18_biwava_trunk_u_lo<B>() + (64 - v13_bridge_len<B>());
}

__device__ __forceinline__ void v18_phasec_zero_cnt() {
#if V18_PHASEC_FAST_EXIT
    st_cg_u32(&g_wava_unclosed_cnt, 0u);
#endif
}

__device__ __forceinline__ void v18_phasec_bump_unclosed() {
#if V18_PHASEC_FAST_EXIT
    atomicAdd(&g_wava_unclosed_cnt, 1u);
#endif
}

// Generic BI-WAVA unclosed-tile pinning helper (works with v16_biwava_eval_dedup,
// w10_biwava_eval_dedup, AND v16_b5_tail_eval!).
//   read_f(sp_f, st)      -> predecessor p in [0, 2^B)
//   read_b(sp_b, st_raw)  -> outgoing symbol y in [0, 2^B) (takes UNROTATED state st_raw!)
template <int B, typename ReadF, typename ReadB>
__device__ __forceinline__ void v18_biwava_pin_unclosed(
    WavaCacheSlot* __restrict__ slot,
    uint32_t tile_idx,
    uint32_t cut,
    uint32_t s_mid,
    const uint8_t* __restrict__ f_bp_base,
    const uint8_t* __restrict__ b_bp_base,
    size_t bp_stride,
    ReadF read_f,
    ReadB read_b)
{
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr int      TM       = v15_tm<B>();
    constexpr int      OV       = v15_ov<B>();
    constexpr int      FB_OFF   = v13_wava_fb_offset<B>();

#if V18_BIWAVA_SHORT_BRIDGE
    constexpr int BRIDGE = v13_bridge_len<B>();
    constexpr int KEPT   = 64 - BRIDGE;
    constexpr int U_LO   = v18_biwava_trunk_u_lo<B>();
    constexpr int V_HI   = v18_biwava_trunk_v_hi<B>();
    static_assert(U_LO <= TM && TM <= V_HI, "BI-WAVA short-bridge trunk must contain TM");
    static_assert((V_HI - U_LO) == KEPT, "BI-WAVA short-bridge kept length mismatch");
    static_assert(U_LO >= -OV && V_HI <= 64 + OV, "BI-WAVA short-bridge trunk exceeds BP overlap window");

    // 1. Emit left kept trunk [U_LO .. TM - 1] via Forward BP -> ends at state sf = state(U_LO)
    uint32_t sf = s_mid;
    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * bp_stride;
    #pragma unroll 1
    for (int u = TM - 1; u >= U_LO; --u) {
        const uint32_t p = read_f(sp_f, sf);
        sp_f -= bp_stride;
        const uint32_t e = (p << Ws) | sf;
        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
        sf = e >> B;
    }

    // 2. Emit right kept trunk [TM .. V_HI - 1] via Backward BP -> ends at state sb = state(V_HI)
    uint32_t sb = s_mid;
    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * bp_stride;
    #pragma unroll 1
    for (int v = TM; v < V_HI; ++v) {
        const uint32_t y = read_b(sp_b, sb);
        sp_b -= bp_stride;
        const uint32_t e = (sb << B) | y;
        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
        sb = e & (N_STATES - 1u);
    }

    // 3. Pin Phase C bridge [V_HI .. U_LO + 64): start = sb at V_HI, end = sf at U_LO!
    st_cg_i32(&slot->pin_st[tile_idx],   (int32_t)sb);
    st_cg_i32(&slot->pin_end[tile_idx],  (int32_t)sf);
    st_cg_u8(&slot->pin_shift[tile_idx], (uint8_t)((V_HI + (int)cut - FB_OFF) & 63));
#else
    (void)f_bp_base; (void)b_bp_base; (void)bp_stride; (void)read_f; (void)read_b;
    st_cg_i32(&slot->pin_st[tile_idx],   (int32_t)s_mid);
    st_cg_i32(&slot->pin_end[tile_idx],  (int32_t)s_mid);
    st_cg_u8(&slot->pin_shift[tile_idx], (uint8_t)((TM + (int)cut - FB_OFF) & 63));
#endif
    v18_phasec_bump_unclosed();
}
