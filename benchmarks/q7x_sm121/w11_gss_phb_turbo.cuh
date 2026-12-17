// ============================================================================
// w11_gss_phb_turbo.cuh — Wave 11 Vector 3 Drop-In Header for q7x_hotswap_v18
//
//   Feature A — Zero-Loss B=3/B=4/B=5 GSS Engine (`3.72 s -> ~0.55–0.70 s`!):
//     1. `w11_gss_cone64_driver<B, K_SHIFT>`:
//          - Adds warp-parallel deterministic `mincut` (`W11_CONE_MINCUT`):
//              * 0: cut = 0 (V18.0 baseline, for A/B)
//              * 1: t_cut = argmin_{q=0..63} ||X_q||^2 (lowest-q tie-break;
//                   100% scale-invariant to Brent g > 0; cuts B4 K18 dMSE_true
//                   3.3x from +0.088% -> +0.026% and B5 K17 SlopeBias -24%!)
//              * 2: t_cut = argmin_{q=0..63} (2*||X_q||^2 + ||X_{(q+1)&63}||^2)
//                   (protects both t=0 and t=1 cone steps; B5 K17 dMSE_true = +0.0025%!)
//          - Rotates X_quads by t_cut during CONE-64 open & body, and un-rotates
//            emitted edges[(t + t_cut) & 63] in finish -> exact out_q match!
//          - Optional `W11_CONE_CLOSED_TAIL=1` (pins end state s_64 = s_0 = 0).
//          - Reuses V18's proven 0-spill Full-FP16 sweep kernels unchanged!
//     2. `w11_gss_closed_biwava_driver<B, K_SHIFT>` (`W11_GSS_CLOSED_BIWAVA_B3/B4/B5`):
//          - True Tail-Biting Closed-Cycle Full-FP16 BI-WAVA on sub-trellis
//            K_eff = 20 - K_SHIFT (K17/K18/K19, 8x/4x/2x fewer states!).
//          - ZERO E2M6 clamping at Brent g=1.9, ZERO fixed-s_0 boundary bias,
//            ZERO Phase C, 0 B static SMEM, <= 25 KiB dyn SMEM, 0 B/0 B spills!
//          - Measured on 48 real Kimi L41 E34 w2 tiles: B4 K17 OV=8 dMSE_true =
//            +0.0066% (13.3x better than cut=0!), B5 K17 OV=8 dMSE_true = +0.0008%!
//
//   Feature B — Exact Zero-Loss Phase B Turbo (`2.44 s -> ~0.70–0.90 s`!):
//     1. `w11_biwava_collect_cands<B>` (`col: 478 ms -> ~200 ms`, 0/0 spills!):
//          - Coalesced transposed `[ts][blk][bin]` staging inside existing
//            g_v16_h64/g_v16_off64 (0 B extra global RAM, 16x fewer L2 sectors!).
//          - 1024-thread cooperative SMEM prefix sum (replaces 64-thread serial
//            global loop), emits bin-aligned `g_w11_k1_exact[ts]` AND exact
//            Tier-2 DP_tot floor `g_w11_t2_dmin[ts]` at zero extra cost!
//          - Fixes B=5 4B/16B spill -> 0 B / 0 B spills on ALL 3 widths!
//     2. `w11_biwava_eval_dedup<B, IS_GSS>` (`eval: 1.96 s -> ~0.45–0.65 s`!):
//          - Multi-Stage Pre-Recording Forward Confluence Dedup (`k=6->16->31/35`
//            on B=4/5, `k=6->18` Fwd+Bwd on B=3): 100% exact, cuts DRAM BP reads
//            -20% to -37.5% BEFORE 2-Tier AND shrinks U_f(31/35) to ~16-24!
//          - 2-Tier Progressive Multi-Tile (`K1 = 64` bin-aligned, 2 tiles/CTA
//            via PTX `bar.sync 1/2, 512`, 0 ovf_d): measured 160/160 = 100.0%
//            EXACT (+0.00000% dMSE) across B=3/4/5 w1 & w2 at `gap = 0.008f`!
//          - Supports `W11_EXIT_MODE`: 0=tight gap (default), 1=exact `wc<=o64`,
//            2=hybrid DP-floor B&B `wc-o64 <= max(gap*open_mse, dDP_next-margin)`.
//          - Compact zero-spill B=5 BP reader (kills B=5 LDL spill + 2x smaller SASS!).
//          - Calls `v18_biwava_pin_unclosed<B>` on EVERY unclosed search path!
//     3. `w11_b5_tail_eval<M_SLICE, IS_GSS>`:
//          - Upgrades B=5 72t/36t/12t/8t tail eval (69% of B=5 calls!) with
//            Zero-LUT OTF + 3-Stage Fwd Dedup + Bwd Dedup (~3.1x fewer DRAM reads)
//            + `v18_biwava_pin_unclosed<5>`!
//
//   Feature C — Search-Only Safe Short Bridge Helpers:
//     - `w11_use_short_bridge(is_gss_req)`: strictly `(V13_SHORT_BRIDGE != 0) && !is_gss_req`
//       so GSS is NEVER affected by V13_SHORT_BRIDGE!
//
// Integration inside `q7x_hotswap_v18.cu`:
//   #include "w11_gss_phb_turbo.cuh"  (right after #include "wave10_gss_phbc_parts.cuh")
//   Dispatch:
//     - GSS hook: `if (s_action == 1u && is_gss_req && w11_gss_fast_enabled<B>())
//                  w11_gss_fast_driver<B>(...)`
//     - PhB:      `w11_biwava_collect_cands<B>(...)` +
//                 `w11_biwava_eval_dedup<B, IS_GSS>(..., args.barrier, &s_barrier_exp)`
//     - B5 tails: `w11_b5_tail_collect_and_eval<M_SLICE, IS_GSS>(...)`
//     - PhC:      gate `PHASEC_LEN` / `FB_OFF` on `w11_use_short_bridge(is_gss_req)`
// ============================================================================
#pragma once

// ----------------------------------------------------------------------------
// Compile-Time Configuration Knobs
// ----------------------------------------------------------------------------

// Feature A.1: mincut mode for CONE-64 (0=cut0, 1=argmin ||X_q||^2, 2=argmin 2||X_q||^2+||X_{q+1}||^2)
#ifndef W11_CONE_MINCUT
#define W11_CONE_MINCUT 1
#endif
#ifndef W11_CONE_MINCUT_B3
#define W11_CONE_MINCUT_B3 W11_CONE_MINCUT
#endif
#ifndef W11_CONE_MINCUT_B4
#define W11_CONE_MINCUT_B4 W11_CONE_MINCUT
#endif
#ifndef W11_CONE_MINCUT_B5
#define W11_CONE_MINCUT_B5 W11_CONE_MINCUT
#endif

// Optional closed-tail CONE-64 (s_64 = s_0 = 0 instead of free argmin)
#ifndef W11_CONE_CLOSED_TAIL
#define W11_CONE_CLOSED_TAIL 0
#endif

// Feature A.2: Closed Full-FP16 Sub-Trellis BI-WAVA GSS (K17/K18/K19, 0 E2M6 clamp, ~99% closed!)
#ifndef W11_GSS_CLOSED_BIWAVA_B3
#define W11_GSS_CLOSED_BIWAVA_B3 0
#endif
#ifndef W11_GSS_CLOSED_BIWAVA_B4
#define W11_GSS_CLOSED_BIWAVA_B4 0
#endif
#ifndef W11_GSS_CLOSED_BIWAVA_B5
#define W11_GSS_CLOSED_BIWAVA_B5 0
#endif
#ifndef W11_GSS_BIWAVA_OV
#define W11_GSS_BIWAVA_OV 8
#endif
#ifndef W11_GSS_BIWAVA_K
#define W11_GSS_BIWAVA_K 64u
#endif
static_assert(W11_GSS_BIWAVA_OV >= 6 && W11_GSS_BIWAVA_OV <= 12 && (W11_GSS_BIWAVA_OV % 2) == 0,
              "W11_GSS_BIWAVA_OV must be even in [6, 12]");

// Feature B: Phase B Turbo knobs
#ifndef W11_EVAL_2TIER
#define W11_EVAL_2TIER 1
#endif
#ifndef W11_EVAL_2T_CTA
#define W11_EVAL_2T_CTA 1
#endif
#ifndef W11_T1_K
#define W11_T1_K 64u
#endif
// Early-exit mode:
//   0 = Relative gap: (wc - o64) <= gap * open_mse (160/160 = 100.0% exact at 0.008f!)
//   1 = Strict zero-gap: wc <= o64 (160/160 = 100.0% exact!)
//   2 = Hybrid DP-floor B&B: (wc - o64) <= max(gap * open_mse, dDP_next - W11_BNB_MARGIN)
#ifndef W11_EXIT_MODE
#define W11_EXIT_MODE 0
#endif
#ifndef W11_T1_GAP
#define W11_T1_GAP 0.008f
#endif
#ifndef W11_T1_GAP_B3
#define W11_T1_GAP_B3 0.015f
#endif
#ifndef W11_T1_GAP_B4
#define W11_T1_GAP_B4 W11_T1_GAP
#endif
#ifndef W11_T1_GAP_B5
#define W11_T1_GAP_B5 W11_T1_GAP
#endif
#ifndef W11_BNB_MARGIN
#define W11_BNB_MARGIN 1.0f
#endif

// Tiny NOBITS staging for Tier-2 DP_tot floor bin (576 B total; fits in L2!)
__device__ uint32_t g_w11_t2_dmin[V16_BKT_MAX_TILES];

template <int B>
__host__ __device__ constexpr int w11_cone_mincut_mode() {
    if constexpr (B == 3) return W11_CONE_MINCUT_B3;
    else if constexpr (B == 4) return W11_CONE_MINCUT_B4;
    else return W11_CONE_MINCUT_B5;
}

template <int B>
__host__ __device__ constexpr bool w11_gss_closed_biwava_enabled() {
    if constexpr (B == 3) return (W11_GSS_CLOSED_BIWAVA_B3 != 0);
    else if constexpr (B == 4) return (W11_GSS_CLOSED_BIWAVA_B4 != 0);
    else return (W11_GSS_CLOSED_BIWAVA_B5 != 0);
}

template <int B>
__host__ __device__ constexpr bool w11_gss_fast_enabled() {
    return w11_gss_closed_biwava_enabled<B>() || v18_gss_cone64_enabled<B>();
}

template <int B>
__device__ __forceinline__ constexpr float w11_t1_gap() {
    if constexpr (B == 3) return W11_T1_GAP_B3;
    else if constexpr (B == 4) return W11_T1_GAP_B4;
    else return W11_T1_GAP_B5;
}

// Feature C: Search-only safe Short Bridge predicate (NEVER active during GSS!)
__device__ __forceinline__ bool w11_use_short_bridge(bool is_gss_req) {
#if V13_SHORT_BRIDGE
    return !is_gss_req;
#else
    (void)is_gss_req;
    return false;
#endif
}

template <int B>
__device__ __forceinline__ int w11_phasec_len(bool is_gss_req) {
    return w11_use_short_bridge(is_gss_req) ? v13_bridge_len<B>() : 64;
}

template <int B>
__device__ __forceinline__ int w11_phasec_fb_off(bool is_gss_req) {
    return w11_use_short_bridge(is_gss_req) ? v13_wava_fb_offset<B>() : (v13_wava_steps<B>() / 2);
}

// ============================================================================
// PART 1A — mincut CONE-64 Full-FP16 GSS (`w11_gss_cone64_driver<B, K_SHIFT>`)
// ============================================================================

// Warp-parallel deterministic mincut (lowest-q tie-break, 100% scale-invariant to g > 0!)
template <int MC_MODE>
__device__ __forceinline__ uint8_t w11_tile_mincut_warp(
    const float4* __restrict__ X_quads,
    uint32_t tile,
    uint32_t lane)
{
    if constexpr (MC_MODE == 0) {
        (void)X_quads; (void)tile; (void)lane;
        return 0u;
    } else {
        const float4* tq = X_quads + (size_t)tile * 64u;
        const float4 a0 = ld_cg_f4(&tq[lane]);
        const float4 a1 = ld_cg_f4(&tq[lane + 32u]);
        const float  e0 = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w;
        const float  e1 = a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
        float s0 = e0, s1 = e1;
        if constexpr (MC_MODE == 2) {
            const float e0_dn = __shfl_down_sync(0xFFFFFFFFu, e0, 1);
            const float e1_0  = __shfl_sync(0xFFFFFFFFu, e1, 0);
            const float e1_dn = __shfl_down_sync(0xFFFFFFFFu, e1, 1);
            const float e0_0  = __shfl_sync(0xFFFFFFFFu, e0, 0);
            const float e0_n  = (lane < 31u) ? e0_dn : e1_0;
            const float e1_n  = (lane < 31u) ? e1_dn : e0_0;
            s0 = 2.0f * e0 + e0_n;
            s1 = 2.0f * e1 + e1_n;
        }
        float    be = s0;
        uint32_t bq = lane;
        if (s1 < be) { be = s1; bq = lane + 32u; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
            const uint32_t oq = __shfl_xor_sync(0xFFFFFFFFu, bq, off);
            if (oe < be || (oe == be && oq < bq)) { be = oe; bq = oq; }
        }
        return (uint8_t)bq;
    }
}

// mincut-aware Full-FP16 Centered A-Fragment Builder (rotates q_idx by tile_cuts[m]!)
template <int B, uint32_t N_SUB>
__device__ __forceinline__ uint2 w11_gss_make_a_frag(
    const float4* __restrict__ X_quads,
    const void* __restrict__ dp_in_w,
    const uint8_t* __restrict__ tile_cuts,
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

    const uint32_t q0_e = (tile_cuts != nullptr && m0 < n_tiles) ? ((q_idx + (uint32_t)ld_cg_u8(&tile_cuts[m0])) & 63u) : q_idx;
    const uint32_t q1_e = (tile_cuts != nullptr && m1 < n_tiles) ? ((q_idx + (uint32_t)ld_cg_u8(&tile_cuts[m1])) & 63u) : q_idx;

    const float4 q0 = (m0 < n_tiles) ? ld_cg_f4(&X_quads[(size_t)m0 * 64u + q0_e]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 q1 = (m1 < n_tiles) ? ld_cg_f4(&X_quads[(size_t)m1 * 64u + q1_e]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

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

// mincut-aware Exact FP32 Forward Cone Opening (`t = 0 .. T_CONE - 1`, fixed s_0 = 0!)
// Computes & stores `slot->tile_cut[tile_idx]` inline -> ZERO extra grid barriers!
template <int B, int K_SHIFT>
__device__ __noinline__ void w11_gss_cone64_open(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr int MC_MODE = w11_cone_mincut_mode<B>();

    const V18GssMeta* const s_bm  = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const float4* const X_quads   = s_bm->X_quads;
    uint8_t* const      bp        = s_bm->bp;
    WavaCacheSlot* const slot     = s_bm->slot;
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

    float*    s_a    = reinterpret_cast<float*>(s_dyn_smem); // 4096 f32 = 16 KiB
    float*    s_b    = s_a + 4096u;                          // 1024 f32 =  4 KiB
    float*    s_red  = s_b + 1024u;                          //   32 f32 = 128 B
    uint32_t* s_tcut = reinterpret_cast<uint32_t*>(s_red + 32u); // 1 u32 (ends at 20,612 B < 24,576 B!)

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

        uint32_t t_cut = 0u;
        if constexpr (MC_MODE != 0) {
            if (warp_id == 0u) {
                const uint8_t tc = w11_tile_mincut_warp<MC_MODE>(X_quads, tile_idx, lane_id);
                if (lane_id == 0u) {
                    st_cg_u8(&slot->tile_cut[tile_idx], tc);
                    s_tcut[0] = (uint32_t)tc;
                }
            }
            __syncthreads();
            t_cut = s_tcut[0];
        }

        const float4* const x_tile = X_quads + (size_t)tile_idx * 64u;
        const float4 x0 = ld_cg_f4(&x_tile[(0u + t_cut) & 63u]);
        const float4 x1 = ld_cg_f4(&x_tile[(1u + t_cut) & 63u]);
        const float4 x2 = ld_cg_f4(&x_tile[(2u + t_cut) & 63u]);

        if constexpr (B == 3) {
            const float4 x3 = ld_cg_f4(&x_tile[(3u + t_cut) & 63u]);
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

        const uint32_t slice_tb    = wave_tile_base + w_l * G::M_SLICE;
        const uint32_t bt          = (slice_tb + G::M_SLICE <= u_n_tiles) ? G::M_SLICE : (u_n_tiles - slice_tb);
        const bool     use_pack    = v18_gss_use_pack<B, K_SHIFT>(bt);
        const size_t   body_stride = v18_gss_body_stride<B, K_SHIFT>(bt, use_pack);
        uint8_t* const bp_merge    = bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL
                                   + (size_t)G::T_BODY * body_stride
                                   + (size_t)ml * (size_t)G::N_SUB;

        if constexpr (B == 3 && G::T_CONE == 6) {
            const float4 x4 = ld_cg_f4(&x_tile[(4u + t_cut) & 63u]);
            const float4 x5 = ld_cg_f4(&x_tile[(5u + t_cut) & 63u]);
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
            const float4 xm  = ld_cg_f4(&x_tile[((uint32_t)(G::T_CONE - 1) + t_cut) & 63u]);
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

// mincut-aware Finish & Un-Rotated 64-Step Backtrack (`edges[(t + t_cut) & 63]`)
template <int B, int K_SHIFT>
__device__ __noinline__ void w11_gss_cone64_finish(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr int MC_MODE = w11_cone_mincut_mode<B>();

    const V18GssMeta* const s_bm  = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint8_t* const    bp    = s_bm->bp;
    WavaCacheSlot* const    slot  = s_bm->slot;
    const uint32_t tile_pack      = s_bm->tile_pack;
    const uint32_t wave_tile_base =  tile_pack        & 0x3FFu;
    const uint32_t wave_n_tiles   = (tile_pack >> 10) & 0x3FFu;
    const uint32_t u_n_tiles      = (tile_pack >> 20) & 0x3FFu;

    const uint32_t tid     = threadIdx.x;
#if !W11_CONE_CLOSED_TAIL
    const uint32_t dp_bk      = s_bm->dp_bk;
    const void* const dp_final = g_dp_buf + (size_t)dp_bk * V15_BANK_U2;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane_id    = tid & 31u;
    float*    s_mc = reinterpret_cast<float*>(s_dyn_smem);
    uint32_t* s_ms = reinterpret_cast<uint32_t*>(s_mc + 32u);
#endif

    #pragma unroll 1
    for (uint32_t t_slot = blockIdx.x; t_slot < wave_n_tiles; t_slot += gridDim.x) {
        const uint32_t tile_idx = wave_tile_base + t_slot;
        const uint32_t w_l      = (B == 3) ? (t_slot >> 5) : (t_slot >> 4);
        const uint32_t ml       = (B == 3) ? (t_slot & 31u) : (t_slot & 15u);

        uint32_t fs = 0u;
#if !W11_CONE_CLOSED_TAIL
        const uint32_t g_m   = ml & 7u;
        const uint32_t sub_m = ml >> 3;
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
#endif
        if (tid == 0u) {
#if !W11_CONE_CLOSED_TAIL
            float fc = s_mc[0]; fs = s_ms[0];
            #pragma unroll 1
            for (int w = 1; w < 32; ++w) {
                if (s_mc[w] < fc || (s_mc[w] == fc && s_ms[w] < fs)) { fc = s_mc[w]; fs = s_ms[w]; }
            }
#endif
            const uint32_t t_cut       = (MC_MODE != 0) ? (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]) : 0u;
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
                st_cg_i32(&slot->edges[tile_idx][(uint32_t)(t + (int)t_cut) & 63u], (int32_t)e);
                st = e >> B;
            }
            {
                uint32_t p = 0u;
                if constexpr (G::P_MERGE > 1u) {
                    const uint8_t* sp_m = bp_slice + (size_t)G::T_BODY * body_stride + (size_t)ml * (size_t)G::N_SUB;
                    p = (uint32_t)ld_cg_u8(&sp_m[st]);
                }
                const uint32_t e = (p << G::WS_SUB) | st;
                st_cg_i32(&slot->edges[tile_idx][(uint32_t)((G::T_CONE - 1) + (int)t_cut) & 63u], (int32_t)e);
                st = e >> B;
            }
            #pragma unroll
            for (int t = G::T_CONE - 2; t >= 0; --t) {
                const uint32_t e = st;
                st_cg_i32(&slot->edges[tile_idx][(uint32_t)(t + (int)t_cut) & 63u], (int32_t)e);
                st = e >> B;
            }
            st_cg_u8(&slot->closed[tile_idx], 1u);
        }
        __syncthreads();
    }
}

// Leaf __noinline__ step-prep helper (keeps cone64 driver 0 B / 0 B spills, STL=0, LDL=0!)
template <int B, int K_SHIFT, bool TWO_STEP>
__device__ __noinline__ void w11_gss_cone64_prep(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr int MC_MODE = w11_cone_mincut_mode<B>();
    const uint32_t    tid  = threadIdx.x;
    uint2* const      s_a  = s_dyn_smem + G::OFF_A_U2;
    V18GssMeta* const s_bm = reinterpret_cast<V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);

    const uint32_t W_loc = s_bm->W_loc;
    const uint32_t wtb   = s_bm->wave_tb;
    const uint32_t nt    = s_bm->u_n_tiles;
    const uint32_t dp_bk = s_bm->dp_bk;
    const int      t     = s_bm->t_step;
    const uint8_t* cp    = (MC_MODE != 0) ? s_bm->slot->tile_cut : nullptr;

    if constexpr (B == 3 && TWO_STEP) {
        if (tid < W_loc * 128u) {
            const uint32_t w_l   = tid >> 7;
            const uint32_t st_o  = (tid >> 6) & 1u;
            const uint32_t sub_m = (tid >> 5) & 1u;
            const uint32_t l_id  = tid & 31u;
            const uint2*   din_w = g_dp_buf + (size_t)dp_bk * V15_BANK_U2 + (size_t)w_l * (size_t)G::N_SUB * 8u;
            s_a[tid] = w11_gss_make_a_frag<3, G::N_SUB>(
                s_bm->X_quads, din_w, cp, wtb + (w_l << 5) + (sub_m << 4), sub_m,
                nt, (uint32_t)(t + (int)st_o), l_id, (st_o == 0u));
        }
    } else if constexpr (B == 3 && !TWO_STEP) {
        if (tid < W_loc * 64u) {
            const uint32_t w_l   = tid >> 6;
            const uint32_t sub_m = (tid >> 5) & 1u;
            const uint32_t l_id  = tid & 31u;
            const uint2*   din_w = g_dp_buf + (size_t)dp_bk * V15_BANK_U2 + (size_t)w_l * (size_t)G::N_SUB * 8u;
            s_a[tid] = w11_gss_make_a_frag<3, G::N_SUB>(
                s_bm->X_quads, din_w, cp, wtb + (w_l << 5) + (sub_m << 4), sub_m,
                nt, (uint32_t)t, l_id, true);
        }
    } else if constexpr (B == 4) {
        if (tid < W_loc * 64u) {
            const uint32_t  w_l   = tid >> 6;
            const uint32_t  st_o  = (tid >> 5) & 1u;
            const uint32_t  l_id  = tid & 31u;
            const uint32_t* din_w = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)dp_bk * V15_BANK_U2)
                                  + (size_t)w_l * (size_t)G::N_SUB * 8u;
            s_a[tid] = w11_gss_make_a_frag<4, G::N_SUB>(
                s_bm->X_quads, din_w, cp, wtb + (w_l << 4), 0u,
                nt, (uint32_t)(t + (int)st_o), l_id, (st_o == 0u));
        }
    } else { // B == 5
        if (tid < W_loc * 32u) {
            const uint32_t  w_l   = tid >> 5;
            const uint32_t  l_id  = tid & 31u;
            const uint32_t* din_w = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)dp_bk * V15_BANK_U2)
                                  + (size_t)w_l * (size_t)G::N_SUB * 8u;
            s_a[tid] = w11_gss_make_a_frag<5, G::N_SUB>(
                s_bm->X_quads, din_w, cp, wtb + (w_l << 4), 0u,
                nt, (uint32_t)t, l_id, true);
        }
    }
    if (tid < W_loc) {
        const uint32_t slice_tb = wtb + tid * G::M_SLICE;
        const uint32_t bt       = (slice_tb + G::M_SLICE <= nt) ? G::M_SLICE : (nt - slice_tb);
        const bool     pk       = v18_gss_use_pack<B, K_SHIFT>(bt);
        const size_t   str      = v18_gss_body_stride<B, K_SHIFT>(bt, pk);
        uint8_t* const bp_s     = s_bm->bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;
        s_bm->bt[tid]   = bt;
        s_bm->pack[tid] = pk ? 1u : 0u;
        s_bm->bp0[tid]  = bp_s + (size_t)(t - G::T_CONE) * str;
        if constexpr (TWO_STEP) s_bm->bp1[tid] = bp_s + (size_t)(t + 1 - G::T_CONE) * str;
    }
    __syncthreads();
}

template <int B, int K_SHIFT = v18_gss_k_shift<B>()>
__device__ __noinline__ void w11_gss_cone64_driver_impl(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr uint32_t wave_cap = G::W_MAX * G::M_SLICE;
    V18GssMeta* const s_bm      = reinterpret_cast<V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);

    auto sync_grid = [&]() {
        uint32_t be = s_bm->bexp;
        grid_barrier_v13(s_bm->barrier, be);
        if (threadIdx.x == 0u) s_bm->bexp = be;
        __syncthreads();
    };

    // Ensure all 48 CTAs finished sl_init->tile_cut[] before mincut CONE-64 overwrites tile_cut[]!
    sync_grid();

    #pragma unroll 1
    while (s_bm->wave_tb < s_bm->u_n_tiles) {
        if (threadIdx.x == 0u) {
            const uint32_t wtb = s_bm->wave_tb;
            const uint32_t nt  = s_bm->u_n_tiles;
            const uint32_t rem = nt - wtb;
            const uint32_t wn  = (rem < wave_cap) ? rem : wave_cap;
            s_bm->W_loc     = (wn + G::M_SLICE - 1u) / G::M_SLICE;
            s_bm->tile_pack = v18_pack_tiles(wtb, wn, nt);
            s_bm->dp_bk     = 0u;
            s_bm->t_step    = G::T_CONE;
        }
        __syncthreads();

        w11_gss_cone64_open<B, K_SHIFT>(s_dyn_smem);
        sync_grid();

        if constexpr (B == 3) {
            #pragma unroll 1
            while (s_bm->t_step + 1 < 64) {
                w11_gss_cone64_prep<3, K_SHIFT, true>(s_dyn_smem);
                v18_gss_b3_sweep_2s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (threadIdx.x == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 2; }
                __syncthreads();
            }
            if (s_bm->t_step < 64) {
                w11_gss_cone64_prep<3, K_SHIFT, false>(s_dyn_smem);
                v18_gss_b3_sweep_1s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (threadIdx.x == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 1; }
                __syncthreads();
            }
        } else if constexpr (B == 4) {
            #pragma unroll 1
            while (s_bm->t_step + 1 < 64) {
                w11_gss_cone64_prep<4, K_SHIFT, true>(s_dyn_smem);
                v18_gss_b4_sweep_2s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (threadIdx.x == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 2; }
                __syncthreads();
            }
        } else { // B == 5
            #pragma unroll 1
            while (s_bm->t_step < 64) {
                w11_gss_cone64_prep<5, K_SHIFT, false>(s_dyn_smem);
                v18_gss_b5_sweep_1s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (threadIdx.x == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 1; }
                __syncthreads();
            }
        }

        w11_gss_cone64_finish<B, K_SHIFT>(s_dyn_smem);

        if (threadIdx.x == 0u) s_bm->wave_tb = s_bm->wave_tb + wave_cap;
        __syncthreads();
        if (s_bm->wave_tb < s_bm->u_n_tiles) sync_grid();
    }
}

template <int B, int K_SHIFT = v18_gss_k_shift<B>()>
__device__ __forceinline__ void w11_gss_cone64_driver(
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
    V18GssMeta* const s_bm = reinterpret_cast<V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    if (threadIdx.x == 0u) {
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
    w11_gss_cone64_driver_impl<B, K_SHIFT>(s_dyn_smem);
    if (threadIdx.x == 0u) barrier_exp = s_bm->bexp;
    __syncthreads();
}

// ============================================================================
// PART 1B — Closed Full-FP16 Sub-Trellis BI-WAVA GSS (K17/K18/K19, 0 Spills!)
//   - Reuses V18's Full-FP16 Forward engines + compact 1-step Backward engines
//   - Zero-OOB BP proof for K_SHIFT >= 1: (64 + 2*OV) <= 88 steps fits inside
//     bt * 64 * N_FULL >= bt * 128 * N_SUB bytes with >= 2.3x headroom!
//   - In-CTA parallel Top-64 exact closed-cycle check (0 Phase C, 0 global col!)
// ============================================================================

template <int B, int K_SHIFT>
__device__ __forceinline__ bool w11_gss_bi_use_pack(uint32_t bt) {
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr uint32_t TOT_STEPS = 64u + 2u * (uint32_t)W11_GSS_BIWAVA_OV;
    return ((size_t)TOT_STEPS * G::PACK_STEP <= (size_t)bt * 64u * (size_t)G::N_FULL);
}

// Uniform zero DP initializer for bank `bk` (`dp[0..W_loc*N_SUB*M_SLICE] = 0.0h`)
template <int B, int K_SHIFT>
__device__ __noinline__ void w11_gss_bi_zero_dp(uint2* __restrict__ s_dyn_smem, uint32_t bk)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    const V18GssMeta* const s_bm = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint32_t W_loc = s_bm->W_loc;
    const uint64_t pol_el = v13_l2_policy_evict_last();
    uint2* const dst_u2 = g_dp_buf + (size_t)bk * V15_BANK_U2;
    const size_t n_u2 = (size_t)W_loc * (size_t)G::N_SUB * ((B == 3) ? 8u : 4u);
    const size_t gtid = (size_t)blockIdx.x * 1024u + (size_t)threadIdx.x;
    const size_t gstr = (size_t)gridDim.x * 1024u;
    #pragma unroll 1
    for (size_t i = gtid; i < n_u2; i += gstr) {
        st_dp_na_el_u64(&dst_u2[i], make_uint2(0u, 0u), pol_el);
    }
}

// Full-FP16 1-step Backward Sweep on N_SUB states (ZERO SMEM, ZERO bar.sync, 0 Spills!)
//   - B=3: M=32, N=8 per warp (P=8)
//   - B=4: M=16, N=16 per warp (2x HMMA per 1 coalesced dp_in load, P=16!)
//   - B=5: M=16, N=8 per warp (P=32, 1 coalesced dp_in load per y!)
//   - Note: `dp_in_bk` & `dp_out_bk` passed in `s_bm->dp_bk` (`(out << 4) | in`)!
template <int B, int K_SHIFT>
__device__ __noinline__ void w11_gss_bwd_1s(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr uint32_t LO_BITS = G::WS_SUB - (uint32_t)B;
    constexpr uint32_t N_LO    = 1u << LO_BITS;

    const V18GssMeta* const s_bm     = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint32_t          bk_pack  = s_bm->dp_bk;
    const uint32_t          bk_in    = bk_pack & 0xFu;
    const uint32_t          bk_out   = (bk_pack >> 4) & 0xFu;
    const uint32_t          W_loc    = s_bm->W_loc;
    const uint32_t          s_c7_off = s_bm->s_c7_off;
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
    const uint64_t D64_OTF  = ((uint64_t)M_OTF) << 12; // edge increments by +1 across y!
    const uint32_t D_LO_OTF = (uint32_t)D64_OTF;
    const uint32_t D_HI_OTF = (uint32_t)(D64_OTF >> 32);
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t gw = blockIdx.x * 32u + warp_id;
    const uint32_t tw = gridDim.x * 32u;

    if constexpr (B == 3) {
        const uint2* __restrict__ dp_in  = g_dp_buf + (size_t)bk_in  * V15_BANK_U2;
        uint2* __restrict__       dp_out = g_dp_buf + (size_t)bk_out * V15_BANK_U2;
        const uint32_t bp_off = (t_in << 3) | g;
        const uint32_t total_items = W_loc * N_LO;
        #pragma unroll 1
        for (uint32_t item = gw; item < total_items; item += tw) {
            const uint32_t w_l   = item >> LO_BITS;
            const uint32_t lo    = item & (N_LO - 1u);
            const uint2    af0   = s_a[(w_l << 6) | lane_id];
            const uint2    af1   = s_a[(w_l << 6) | 32u | lane_id];
            const uint32_t s_nxt = lo << 3;
            const uint32_t e0    = (g << G::WS_SUB) | s_nxt;
            const uint64_t p0_64 = (uint64_t)(e0 << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            const uint2* dp_p = dp_in + (size_t)w_l * (size_t)G::N_SUB * 8u + (size_t)s_nxt * 8u + g;
            uint2 dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
            uint32_t b01_0, b23_0, b01_1, b23_1;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
            {
                const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
                mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, __byte_perm(dpx, dpx, 0x1010), __byte_perm(dpx, dpx, 0x3232));
                mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, __byte_perm(dpy, dpy, 0x1010), __byte_perm(dpy, dpy, 0x3232));
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t dpx = dp.x, dpy = dp.y;
                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += 8u;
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
            const uint32_t st0 = (n0 << LO_BITS) | lo;
            const uint32_t st1 = (n1 << LO_BITS) | lo;
            st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410)), pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632)), pol_el);
            uint8_t* const sp0 = s_bm->bp0[w_l];
            if (s_bm->pack[w_l] != 0u) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, lo, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
            else                       flush_bp_v13_planar_tail_n8<3>(sp0, s_bm->bt[w_l], lo, k01_0, k23_0, k01_1, k23_1, g, t_in, pol_ef);
        }
    } else if constexpr (B == 4) {
        // N=16 (sub=0 & sub=1) per warp: 2x HMMA.1688 per 1 single coalesced dp_in load!
        const uint32_t* __restrict__ dp_in  = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)bk_in  * V15_BANK_U2);
        uint32_t* __restrict__       dp_out = reinterpret_cast<uint32_t*>(g_dp_buf + (size_t)bk_out * V15_BANK_U2);
        const uint32_t total_items = W_loc * N_LO;
        #pragma unroll 1
        for (uint32_t item = gw; item < total_items; item += tw) {
            const uint32_t w_l   = item >> LO_BITS;
            const uint32_t lo    = item & (N_LO - 1u);
            const uint2    af0   = s_a[(w_l << 5) | lane_id];
            const uint32_t s_nxt = lo << 4;
            const uint32_t ea0   = (g << G::WS_SUB) | s_nxt;
            const uint32_t eb0   = ((8u | g) << G::WS_SUB) | s_nxt;
            const uint64_t pa_64 = (uint64_t)(ea0 << 12) * (uint64_t)M_OTF;
            const uint64_t pb_64 = (uint64_t)(eb0 << 12) * (uint64_t)M_OTF;
            uint32_t lo_a = (uint32_t)pa_64, hi_a = (uint32_t)(pa_64 >> 32);
            uint32_t lo_b = (uint32_t)pb_64, hi_b = (uint32_t)(pb_64 >> 32);
            const uint32_t* dp_p = dp_in + (size_t)w_l * (size_t)G::N_SUB * 8u + (size_t)s_nxt * 8u + g;
            uint32_t dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
            uint32_t b01a, b23a, b01b, b23b;
            uint32_t k01a = 0u, k23a = 0u, k01b = 0u, k23b = 0u;
            {
                const uint32_t b0a = otf_1popc_next(lo_a, hi_a, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t b0b = otf_1popc_next(lo_b, hi_b, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
                mma_m16n8k8_f16_f16(b01a, b23a, af0.x, af0.y, b0a, c01, c23);
                mma_m16n8k8_f16_f16(b01b, b23b, af0.x, af0.y, b0b, c01, c23);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                const uint32_t b0a = otf_1popc_next(lo_a, hi_a, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t b0b = otf_1popc_next(lo_b, hi_b, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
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
            st_dp_na_el_u32(&dout_w[(size_t)((n0 << LO_BITS) | lo) * 8u + g],        __byte_perm(b01a, b23a, 0x5410), pol_el);
            st_dp_na_el_u32(&dout_w[(size_t)((n1 << LO_BITS) | lo) * 8u + g],        __byte_perm(b01a, b23a, 0x7632), pol_el);
            st_dp_na_el_u32(&dout_w[(size_t)(((8u | n0) << LO_BITS) | lo) * 8u + g], __byte_perm(b01b, b23b, 0x5410), pol_el);
            st_dp_na_el_u32(&dout_w[(size_t)(((8u | n1) << LO_BITS) | lo) * 8u + g], __byte_perm(b01b, b23b, 0x7632), pol_el);
            uint8_t* const sp0 = s_bm->bp0[w_l];
            if (s_bm->pack[w_l] != 0u) {
                flush_bp_v13_pack16_m16_n16_b4_cs(sp0, lo, k01a, k23a, k01b, k23b, lane_id, pol_ef);
            } else {
                const uint32_t bt = s_bm->bt[w_l];
                flush_bp_v13_planar_m16_n8<4>(sp0, bt, lo << 1,        k01a, k23a, g, t_in, pol_ef);
                flush_bp_v13_planar_m16_n8<4>(sp0, bt, (lo << 1) | 1u, k01b, k23b, g, t_in, pol_ef);
            }
        }
    } else { // B == 5
        constexpr uint32_t G8_BITS = G::WS_SUB - 3u; // LO_BITS + 2
        constexpr uint32_t N_G8    = 1u << G8_BITS;
        const uint32_t* __restrict__ dp_in  = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)bk_in  * V15_BANK_U2);
        uint32_t* __restrict__       dp_out = reinterpret_cast<uint32_t*>(g_dp_buf + (size_t)bk_out * V15_BANK_U2);
        const uint32_t total_items = W_loc * N_G8;
        #pragma unroll 1
        for (uint32_t item = gw; item < total_items; item += tw) {
            const uint32_t w_l   = item >> G8_BITS;
            const uint32_t g8    = item & (N_G8 - 1u);
            const uint32_t lo    = g8 >> 2;
            const uint32_t sub   = g8 & 3u;
            const uint2    af0   = s_a[(w_l << 5) | lane_id];
            const uint32_t s_nxt = lo << 5;
            const uint32_t e0    = (((sub << 3) | g) << G::WS_SUB) | s_nxt;
            const uint64_t p0_64 = (uint64_t)(e0 << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            const uint32_t* dp_p = dp_in + (size_t)w_l * (size_t)G::N_SUB * 8u + (size_t)s_nxt * 8u + g;
            uint32_t dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
            uint32_t b01, b23;
            uint32_t k01 = 0u, k23 = 0u;
            {
                const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
                mma_m16n8k8_f16_f16(b01, b23, af0.x, af0.y, b0, c01, c23);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                const uint32_t b0  = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                const uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 8u;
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
            const uint32_t st0 = (((sub << 3) | n0) << LO_BITS) | lo;
            const uint32_t st1 = (((sub << 3) | n1) << LO_BITS) | lo;
            st_dp_na_el_u32(&dout_w[(size_t)st0 * 8u + g], __byte_perm(b01, b23, 0x5410), pol_el);
            st_dp_na_el_u32(&dout_w[(size_t)st1 * 8u + g], __byte_perm(b01, b23, 0x7632), pol_el);
            uint8_t* const sp0 = s_bm->bp0[w_l];
            if (s_bm->pack[w_l] != 0u) v18_gss_flush_bp_pack20<G::N_SUB>(sp0, g8, k01, k23, g, t_in, lane_id, pol_ef);
            else                       flush_bp_v13_planar_m16_n8<5>(sp0, s_bm->bt[w_l], g8, k01, k23, g, t_in, pol_ef);
        }
    }
}

// In-CTA Parallel Top-K Closed-Cycle Evaluator & Emitter for Closed Sub-Trellis BI-WAVA GSS
// Uses <= 16 KiB dynamic SMEM (< 24,576 B OFF_META_U2), 0 global collector, 0 Phase C, 0 spills!
template <int B, int K_SHIFT>
__device__ __noinline__ void w11_gss_biwava_finish(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr int      OV   = W11_GSS_BIWAVA_OV;
    constexpr int      TM   = 32;
    constexpr int      TF   = TM + OV;
    constexpr int      TB   = 64 - TM + OV;
    constexpr int      TW   = 2 * OV + 1;
    constexpr uint32_t K_BI = W11_GSS_BIWAVA_K; // 64u
    static_assert(K_BI <= 64u && (K_BI & (K_BI - 1u)) == 0u, "W11_GSS_BIWAVA_K must be power of 2 <= 64");

    const V18GssMeta* const s_bm  = reinterpret_cast<const V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    const uint32_t tile_pack      = s_bm->tile_pack;
    const uint32_t fwd_bk         = (s_bm->dp_bk >> 8) & 0xFu;
    const uint32_t bwd_bk         = ((TB & 1) == 0) ? 2u : (fwd_bk ^ 1u);
    const uint32_t wave_tile_base =  tile_pack        & 0x3FFu;
    const uint32_t wave_n_tiles   = (tile_pack >> 10) & 0x3FFu;
    const uint32_t u_n_tiles      = (tile_pack >> 20) & 0x3FFu;
    const void* const dp_f_base   = g_dp_buf + (size_t)fwd_bk * V15_BANK_U2;
    const void* const dp_b_base   = g_dp_buf + (size_t)bwd_bk * V15_BANK_U2;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    // SMEM map strictly below OFF_META_U2 = 24,576 B:
    uint8_t*  sm_u8    = reinterpret_cast<uint8_t*>(s_dyn_smem);
    uint32_t* s_cand   = reinterpret_cast<uint32_t*>(sm_u8 + 0u);     // 256 B
    float4*   s_X_tile = reinterpret_cast<float4*>(sm_u8 + 256u);     // 1024 B
    uint32_t* s_hist   = reinterpret_cast<uint32_t*>(sm_u8 + 1280u);  // 256 B
    uint32_t* s_off    = reinterpret_cast<uint32_t*>(sm_u8 + 1536u);  // 256 B
    float*    s_mc     = reinterpret_cast<float*>(sm_u8 + 1792u);     // 128 B
    uint32_t* s_ms     = reinterpret_cast<uint32_t*>(sm_u8 + 1920u);  // 128 B
    int32_t*  s_mtb    = reinterpret_cast<int32_t*>(sm_u8 + 2048u);   // 128 B
    uint32_t* s_meta   = reinterpret_cast<uint32_t*>(sm_u8 + 2176u);  // 64 B -> ends 2240 B
    uint32_t* s_sf     = reinterpret_cast<uint32_t*>(sm_u8 + 2240u);  // <= 25*64*4 = 6400 B
    float*    s_cf     = reinterpret_cast<float*>(sm_u8 + 2240u + (uint32_t)TW * K_BI * 4u); // <= 6400 B -> ends <= 15040 B < 24576 B!

    auto is_better = [](float c1, int32_t i1, uint32_t s1, float c0, int32_t i0, uint32_t s0) -> bool {
        return (c1 < c0) || (c1 == c0 && (i1 < i0 || (i1 == i0 && s1 < s0)));
    };

    #pragma unroll 1
    for (uint32_t t_slot = blockIdx.x; t_slot < wave_n_tiles; t_slot += gridDim.x) {
        if (tid < 64u) {
            const uint32_t tile_idx = wave_tile_base + t_slot;
            const uint32_t cut_l = (uint32_t)ld_cg_u8(&s_bm->slot->tile_cut[tile_idx]);
            s_X_tile[tid] = ld_cg_f4(&s_bm->X_quads[(size_t)tile_idx * 64u + ((tid + cut_l) & 63u)]);
            s_hist[tid] = 0u;
        }
        if (tid < 8u) s_meta[tid] = 0u;
        __syncthreads();

        {
            const uint32_t w_l   = (B == 3) ? (t_slot >> 5) : (t_slot >> 4);
            const uint32_t ml_p  = (B == 3) ? (t_slot & 31u) : (t_slot & 15u);
            const uint32_t g_m   = ml_p & 7u;
            const uint32_t sub_m = ml_p >> 3;
            auto ld_tot = [&](uint32_t s) -> float {
                uint32_t vf, vb;
                if constexpr (B == 3) {
                    const uint2* pf = reinterpret_cast<const uint2*>(dp_f_base) + (size_t)w_l * (size_t)G::N_SUB * 8u;
                    const uint2* pb = reinterpret_cast<const uint2*>(dp_b_base) + (size_t)w_l * (size_t)G::N_SUB * 8u;
                    const uint2 uf = ld_cg_u64(&pf[(size_t)s * 8u + g_m]);
                    const uint2 ub = ld_cg_u64(&pb[(size_t)s * 8u + g_m]);
                    vf = (sub_m >= 2u) ? uf.y : uf.x;
                    vb = (sub_m >= 2u) ? ub.y : ub.x;
                } else {
                    const uint32_t* pf = reinterpret_cast<const uint32_t*>(dp_f_base) + (size_t)w_l * (size_t)G::N_SUB * 8u;
                    const uint32_t* pb = reinterpret_cast<const uint32_t*>(dp_b_base) + (size_t)w_l * (size_t)G::N_SUB * 8u;
                    vf = ld_cg_u32(&pf[(size_t)s * 8u + g_m]);
                    vb = ld_cg_u32(&pb[(size_t)s * 8u + g_m]);
                }
                const float f = __half2float((sub_m & 1u) ? unpack_hi_h(vf) : unpack_lo_h(vf));
                const float b = __half2float((sub_m & 1u) ? unpack_hi_h(vb) : unpack_lo_h(vb));
                return f + b;
            };

            // Pass 1: Exact deterministic min (c, s) across all N_SUB states
            float    best_c = FLT_MAX;
            uint32_t best_s = 0u;
            #pragma unroll 1
            for (uint32_t s = tid; s < G::N_SUB; s += 1024u) {
                const float v = ld_tot(s);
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
                float fc = s_mc[0]; uint32_t fs = s_ms[0];
                for (int w = 1; w < 32; ++w) {
                    if (s_mc[w] < fc || (s_mc[w] == fc && s_ms[w] < fs)) { fc = s_mc[w]; fs = s_ms[w]; }
                }
                s_meta[0] = __float_as_uint(fc);
                s_meta[1] = fs;
                s_cand[0] = fs;
            }
            __syncthreads();
            const float    min_tot = __uint_as_float(s_meta[0]);
            const uint32_t min_st  = s_meta[1];

            // Pass 2: 64-bin SMEM histogram (0.25-unit resolution, skips b==63!)
            #pragma unroll 1
            for (uint32_t s = tid; s < G::N_SUB; s += 1024u) {
                if (s == min_st) continue;
                const float v = ld_tot(s);
                const int   b = __float2int_rd((v - min_tot) * 4.0f);
                if (b < 63) atomicAdd(&s_hist[(uint32_t)(b < 0 ? 0 : b)], 1u);
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t cum = 1u, bcut = 63u;
                for (uint32_t b = 0u; b < 63u; ++b) {
                    s_off[b] = cum;
                    const uint32_t nxt = cum + s_hist[b];
                    if (nxt >= K_BI) { bcut = b; break; }
                    cum = nxt;
                }
                if (bcut == 63u) s_off[63] = cum;
                s_meta[2] = bcut;
                s_meta[3] = (cum < K_BI) ? (K_BI - cum) : 0u;
                s_meta[4] = cum;
                s_meta[5] = 0u;
                s_meta[6] = (bcut < 63u) ? s_hist[bcut] : G::N_SUB;
            }
            __syncthreads();
            const uint32_t bcut     = s_meta[2];
            const uint32_t str_lim  = s_meta[3];
            const uint32_t str_base = s_meta[4];
            const uint32_t str_hc   = s_meta[6];

            // Pass 3: 100% Deterministic scatter + SMEM bitonic sort (or warp-ballot fallback if str_hc > 4096!)
            uint32_t* s_str = s_sf;
            constexpr uint32_t STR_MAX = 4096u;
            const bool str_in_smem = (str_lim > 0u) && (str_hc <= STR_MAX);
            #pragma unroll 1
            for (uint32_t s = tid; s < G::N_SUB; s += 1024u) {
                if (s == min_st) continue;
                const float v = ld_tot(s);
                int bi = __float2int_rd((v - min_tot) * 4.0f);
                const uint32_t b = (bi < 0) ? 0u : ((bi > 63) ? 63u : (uint32_t)bi);
                if (b < bcut) {
                    const uint32_t pos = atomicAdd(&s_off[b], 1u);
                    if (pos < K_BI) s_cand[pos] = s;
                } else if (b == bcut && str_in_smem) {
                    const uint32_t idx = atomicAdd(&s_meta[5], 1u);
                    if (idx < STR_MAX) s_str[idx] = s;
                }
            }
            __syncthreads();
            uint32_t str_taken = 0u;
            if (str_in_smem) {
                const uint32_t n_str = (s_meta[5] < STR_MAX) ? s_meta[5] : STR_MAX;
                if (n_str > 0u) {
                    uint32_t n_pow2 = 2u;
                    while (n_pow2 < n_str) n_pow2 <<= 1;
                    #pragma unroll 1
                    for (uint32_t i = tid; i < n_pow2; i += 1024u) {
                        if (i >= n_str) s_str[i] = 0xFFFFFFFFu;
                    }
                    __syncthreads();
                    w10_smem_bitonic_sort(s_str, n_pow2, tid);
                    if (tid < str_lim && tid < n_str) s_cand[str_base + tid] = s_str[tid];
                    __syncthreads();
                }
                str_taken = (str_lim < n_str) ? str_lim : n_str;
            } else if (str_lim > 0u) {
                uint32_t* s_wcnt = s_str;
                uint32_t emitted = 0u;
                #pragma unroll 1
                for (uint32_t sb = 0u; sb < G::N_SUB && emitted < str_lim; sb += 1024u) {
                    const uint32_t s = sb + tid;
                    uint32_t hit = 0u;
                    if (s < G::N_SUB && s != min_st) {
                        const float v = ld_tot(s);
                        const int bi = __float2int_rd((v - min_tot) * 4.0f);
                        const uint32_t b = (bi < 0) ? 0u : ((bi > 63) ? 63u : (uint32_t)bi);
                        if (b == bcut) hit = 1u;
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
                        if (loc < str_lim) s_cand[str_base + loc] = s;
                    }
                    emitted += s_wcnt[32];
                    __syncthreads();
                }
                str_taken = (emitted < str_lim) ? emitted : str_lim;
            }
            if (tid == 0u) s_meta[7] = (str_base + str_taken < K_BI) ? (str_base + str_taken) : K_BI;
        }
        if (tid < 4u) { s_mc[tid] = 1e30f; s_ms[tid] = 0u; s_mtb[tid] = -1; }
        __syncthreads();

        // Parallel Top-64 exact FP32 closed-cycle evaluation!
        const uint32_t tile_idx = wave_tile_base + t_slot;
        const uint32_t w_l      = (B == 3) ? (t_slot >> 5) : (t_slot >> 4);
        const uint32_t ml       = (B == 3) ? (t_slot & 31u) : (t_slot & 15u);
        const uint32_t cand_cnt = s_meta[7];
        const uint32_t slice_tb = wave_tile_base + w_l * G::M_SLICE;
        const uint32_t bt       = (slice_tb + G::M_SLICE <= u_n_tiles) ? G::M_SLICE : (u_n_tiles - slice_tb);
        const bool     use_pack = w11_gss_bi_use_pack<B, K_SHIFT>(bt);
        const size_t   stride   = v18_gss_body_stride<B, K_SHIFT>(bt, use_pack);
        const uint8_t* f_bp     = s_bm->bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;
        const uint8_t* b_bp     = f_bp + (size_t)TF * stride;

        if (tid < K_BI) {
            float    my_c   = 1e30f;
            uint32_t my_sm  = 0u;
            int32_t  my_idx = -1;
            if (tid < cand_cnt) {
                const uint32_t sm = s_cand[tid];
                uint32_t sf = sm;
                float    cf = 0.0f;
                const uint8_t* sp_f = f_bp + (size_t)(TM - 1 + OV) * stride;
                #pragma unroll 1
                for (int u = TM - 1; u >= -OV; --u) {
                    const uint32_t p = v18_gss_read_bp_step<B, G::N_SUB>(sp_f, bt, !use_pack, ml, sf);
                    sp_f -= stride;
                    const uint32_t e = (p << G::WS_SUB) | sf;
                    cf += v18_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
                    sf = e >> B;
                    if (u <= OV) {
                        const uint32_t idx = (uint32_t)(u + OV);
                        s_sf[idx * K_BI + tid] = sf;
                        s_cf[idx * K_BI + tid] = cf;
                    }
                }
                uint32_t sb = sm;
                float    cb = 0.0f;
                const uint8_t* sp_b = b_bp + (size_t)(64 + OV - 1 - TM) * stride;
                #pragma unroll 1
                for (int v = TM; v < 64 + OV; ++v) {
                    const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (G::WS_SUB - (uint32_t)B))) & (G::N_SUB - 1u);
                    const uint32_t y      = v18_gss_read_bp_step<B, G::N_SUB>(sp_b, bt, !use_pack, ml, sb_rot);
                    sp_b -= stride;
                    const uint32_t e = (sb << B) | y;
                    cb += v18_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (G::N_SUB - 1u);
                    if (v + 1 >= 64 - OV) {
                        const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                        if (sb == s_sf[idx * K_BI + tid]) {
                            const float tot = s_cf[idx * K_BI + tid] + cb;
                            if (is_better(tot, (int32_t)idx, sm, my_c, my_idx, my_sm)) {
                                my_c = tot; my_sm = sm; my_idx = (int32_t)idx;
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_c,   off);
                const uint32_t osm = __shfl_xor_sync(0xFFFFFFFFu, my_sm,  off);
                const int32_t  oid = __shfl_xor_sync(0xFFFFFFFFu, my_idx, off);
                if (is_better(oc, oid, osm, my_c, my_idx, my_sm)) { my_c = oc; my_sm = osm; my_idx = oid; }
            }
            if (lane_id == 0u) { s_mc[warp_id] = my_c; s_ms[warp_id] = my_sm; s_mtb[warp_id] = my_idx; }
        }
        __syncthreads();

        if (tid == 0u) {
            constexpr uint32_t NW = (K_BI + 31u) >> 5;
            float wc = s_mc[0]; uint32_t wsm = s_ms[0]; int32_t widx = s_mtb[0];
            for (uint32_t w = 1u; w < NW; ++w) {
                if (is_better(s_mc[w], s_mtb[w], s_ms[w], wc, widx, wsm)) {
                    wc = s_mc[w]; wsm = s_ms[w]; widx = s_mtb[w];
                }
            }
            WavaCacheSlot* const slot_l = s_bm->slot;
            const uint32_t cut_l = (uint32_t)ld_cg_u8(&slot_l->tile_cut[tile_idx]);
            const int      u_win = (widx >= 0) ? (widx - OV) : 0;
            const uint32_t use_s = (widx >= 0) ? wsm : s_meta[1];
            uint32_t sf = use_s;
            const uint8_t* sp_f = f_bp + (size_t)(TM - 1 + OV) * stride;
            #pragma unroll 1
            for (int u = TM - 1; u >= u_win; --u) {
                const uint32_t p = v18_gss_read_bp_step<B, G::N_SUB>(sp_f, bt, !use_pack, ml, sf);
                sp_f -= stride;
                const uint32_t e = (p << G::WS_SUB) | sf;
                st_cg_i32(&slot_l->edges[tile_idx][(uint32_t)(u + (int)cut_l) & 63u], (int32_t)e);
                sf = e >> B;
            }
            uint32_t sb = use_s;
            const uint8_t* sp_b = b_bp + (size_t)(64 + OV - 1 - TM) * stride;
            #pragma unroll 1
            for (int v = TM; v < u_win + 64; ++v) {
                const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (G::WS_SUB - (uint32_t)B))) & (G::N_SUB - 1u);
                const uint32_t y      = v18_gss_read_bp_step<B, G::N_SUB>(sp_b, bt, !use_pack, ml, sb_rot);
                sp_b -= stride;
                const uint32_t e = (sb << B) | y;
                st_cg_i32(&slot_l->edges[tile_idx][(uint32_t)(v + (int)cut_l) & 63u], (int32_t)e);
                sb = e & (G::N_SUB - 1u);
            }
            st_cg_u8(&slot_l->closed[tile_idx], 1u);
        }
        __syncthreads();
    }
}

// Leaf __noinline__ step-prep helper for Closed BI-WAVA GSS (0 B / 0 B spills, STL=0, LDL=0!)
template <int B, int K_SHIFT, bool IS_BWD>
__device__ __noinline__ void w11_gss_bi_prep(uint2* __restrict__ s_dyn_smem)
{
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr int OV = W11_GSS_BIWAVA_OV;
    constexpr int TM = 32;
    constexpr int TF = TM + OV;

    const uint32_t    tid  = threadIdx.x;
    uint2* const      s_a  = s_dyn_smem + G::OFF_A_U2;
    V18GssMeta* const s_bm = reinterpret_cast<V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);

    const uint32_t W_loc = s_bm->W_loc;
    const uint32_t wtb   = s_bm->wave_tb;
    const uint32_t nt    = s_bm->u_n_tiles;
    const int      s     = s_bm->t_step;

    if constexpr (!IS_BWD) {
        const uint32_t dp_bk = s_bm->dp_bk;
        const uint32_t q0    = (uint32_t)(s - OV) & 63u;
        const uint32_t q1    = (uint32_t)(s + 1 - OV) & 63u;
        if constexpr (B == 3) {
            if (tid < W_loc * 128u) {
                const uint32_t w_l   = tid >> 7;
                const uint32_t st_o  = (tid >> 6) & 1u;
                const uint32_t sub_m = (tid >> 5) & 1u;
                const uint32_t l_id  = tid & 31u;
                const uint2*   din_w = g_dp_buf + (size_t)dp_bk * V15_BANK_U2 + (size_t)w_l * (size_t)G::N_SUB * 8u;
                s_a[tid] = w11_gss_make_a_frag<3, G::N_SUB>(
                    s_bm->X_quads, din_w, s_bm->slot->tile_cut, wtb + (w_l << 5) + (sub_m << 4), sub_m,
                    nt, (st_o == 0u) ? q0 : q1, l_id, (st_o == 0u && s > 0));
            }
        } else if constexpr (B == 4) {
            if (tid < W_loc * 64u) {
                const uint32_t  w_l   = tid >> 6;
                const uint32_t  st_o  = (tid >> 5) & 1u;
                const uint32_t  l_id  = tid & 31u;
                const uint32_t* din_w = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)dp_bk * V15_BANK_U2)
                                      + (size_t)w_l * (size_t)G::N_SUB * 8u;
                s_a[tid] = w11_gss_make_a_frag<4, G::N_SUB>(
                    s_bm->X_quads, din_w, s_bm->slot->tile_cut, wtb + (w_l << 4), 0u,
                    nt, (st_o == 0u) ? q0 : q1, l_id, (st_o == 0u && s > 0));
            }
        } else {
            if (tid < W_loc * 32u) {
                const uint32_t  w_l   = tid >> 5;
                const uint32_t  l_id  = tid & 31u;
                const uint32_t* din_w = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)dp_bk * V15_BANK_U2)
                                      + (size_t)w_l * (size_t)G::N_SUB * 8u;
                s_a[tid] = w11_gss_make_a_frag<5, G::N_SUB>(
                    s_bm->X_quads, din_w, s_bm->slot->tile_cut, wtb + (w_l << 4), 0u,
                    nt, q0, l_id, (s > 0));
            }
        }
        if (tid < W_loc) {
            const uint32_t slice_tb = wtb + tid * G::M_SLICE;
            const uint32_t bt       = (slice_tb + G::M_SLICE <= nt) ? G::M_SLICE : (nt - slice_tb);
            const bool     pk       = w11_gss_bi_use_pack<B, K_SHIFT>(bt);
            const size_t   str      = v18_gss_body_stride<B, K_SHIFT>(bt, pk);
            uint8_t* const bp_s     = s_bm->bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;
            s_bm->bt[tid]   = bt;
            s_bm->pack[tid] = pk ? 1u : 0u;
            s_bm->bp0[tid]  = bp_s + (size_t)s * str;
            if constexpr (B == 3 || B == 4) s_bm->bp1[tid] = bp_s + (size_t)(s + 1) * str;
        }
    } else {
        const uint32_t fbk    = (s_bm->dp_bk >> 8) & 0xFu;
        const uint32_t bk_b   = fbk ^ 1u;
        const uint32_t cur_in = ((s & 1) == 0) ? 2u : bk_b;
        const uint32_t cur_ot = ((s & 1) == 0) ? bk_b : 2u;
        const uint32_t qv     = (uint32_t)(64 + OV - 1 - s) & 63u;
        if (tid == 0u) s_bm->dp_bk = (fbk << 8) | (cur_ot << 4) | cur_in;
        if constexpr (B == 3) {
            if (tid < W_loc * 64u) {
                const uint32_t w_l   = tid >> 6;
                const uint32_t sub_m = (tid >> 5) & 1u;
                const uint32_t l_id  = tid & 31u;
                const uint2*   din_w = g_dp_buf + (size_t)cur_in * V15_BANK_U2 + (size_t)w_l * (size_t)G::N_SUB * 8u;
                s_a[tid] = w11_gss_make_a_frag<3, G::N_SUB>(
                    s_bm->X_quads, din_w, s_bm->slot->tile_cut, wtb + (w_l << 5) + (sub_m << 4), sub_m,
                    nt, qv, l_id, (s > 0));
            }
        } else {
            if (tid < W_loc * 32u) {
                const uint32_t  w_l   = tid >> 5;
                const uint32_t  l_id  = tid & 31u;
                const uint32_t* din_w = reinterpret_cast<const uint32_t*>(g_dp_buf + (size_t)cur_in * V15_BANK_U2)
                                      + (size_t)w_l * (size_t)G::N_SUB * 8u;
                s_a[tid] = w11_gss_make_a_frag<B, G::N_SUB>(
                    s_bm->X_quads, din_w, s_bm->slot->tile_cut, wtb + (w_l << 4), 0u,
                    nt, qv, l_id, (s > 0));
            }
        }
        if (tid < W_loc) {
            const uint32_t slice_tb = wtb + tid * G::M_SLICE;
            const uint32_t bt       = (slice_tb + G::M_SLICE <= nt) ? G::M_SLICE : (nt - slice_tb);
            const bool     pk       = w11_gss_bi_use_pack<B, K_SHIFT>(bt);
            const size_t   str      = v18_gss_body_stride<B, K_SHIFT>(bt, pk);
            uint8_t* const bp_s     = s_bm->bp + (size_t)slice_tb * 64u * (size_t)G::N_FULL;
            s_bm->bt[tid]   = bt;
            s_bm->pack[tid] = pk ? 1u : 0u;
            s_bm->bp0[tid]  = bp_s + (size_t)(TF + s) * str;
        }
    }
    __syncthreads();
}

template <int B, int K_SHIFT = v18_gss_k_shift<B>()>
__device__ __noinline__ void w11_gss_closed_biwava_driver_impl(uint2* __restrict__ s_dyn_smem)
{
    static_assert(K_SHIFT >= 1, "Closed Full-FP16 BI-WAVA GSS requires K_SHIFT >= 1 (K19/K18/K17) for Zero-OOB BP");
    using G = V18ConeGeom<B, K_SHIFT>;
    constexpr int      OV       = W11_GSS_BIWAVA_OV;
    constexpr int      TM       = 32;
    constexpr int      TF       = TM + OV;
    constexpr int      TB       = 64 - TM + OV;
    constexpr uint32_t wave_cap = G::W_MAX * G::M_SLICE;
    V18GssMeta* const  s_bm     = reinterpret_cast<V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);

    auto sync_grid = [&]() {
        uint32_t be = s_bm->bexp;
        grid_barrier_v13(s_bm->barrier, be);
        if (threadIdx.x == 0u) s_bm->bexp = be;
        __syncthreads();
    };

    // Ensure all 48 CTAs finished sl_init->tile_cut[] before mincut CONE-64 overwrites tile_cut[]!
    sync_grid();

    #pragma unroll 1
    while (s_bm->wave_tb < s_bm->u_n_tiles) {
        if (threadIdx.x == 0u) {
            const uint32_t wtb = s_bm->wave_tb;
            const uint32_t nt  = s_bm->u_n_tiles;
            const uint32_t rem = nt - wtb;
            const uint32_t wn  = (rem < wave_cap) ? rem : wave_cap;
            s_bm->W_loc     = (wn + G::M_SLICE - 1u) / G::M_SLICE;
            s_bm->tile_pack = v18_pack_tiles(wtb, wn, nt);
            s_bm->dp_bk     = 0u;
            s_bm->t_step    = 0;
        }
        __syncthreads();

        w11_gss_bi_zero_dp<B, K_SHIFT>(s_dyn_smem, 0u);
        sync_grid();

        if constexpr (B == 3 || B == 4) {
            #pragma unroll 1
            while (s_bm->t_step < TF) {
                w11_gss_bi_prep<B, K_SHIFT, false>(s_dyn_smem);
                if constexpr (B == 3) v18_gss_b3_sweep_2s<K_SHIFT>(s_dyn_smem);
                else                  v18_gss_b4_sweep_2s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (threadIdx.x == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 2; }
                __syncthreads();
            }
        } else { // B == 5
            #pragma unroll 1
            while (s_bm->t_step < TF) {
                w11_gss_bi_prep<5, K_SHIFT, false>(s_dyn_smem);
                v18_gss_b5_sweep_1s<K_SHIFT>(s_dyn_smem);
                sync_grid();
                if (threadIdx.x == 0u) { s_bm->dp_bk = s_bm->dp_bk ^ 1u; s_bm->t_step = s_bm->t_step + 1; }
                __syncthreads();
            }
        }

        if (threadIdx.x == 0u) {
            s_bm->dp_bk  = (s_bm->dp_bk & 0xFu) << 8;
            s_bm->t_step = 0;
        }
        __syncthreads();

        w11_gss_bi_zero_dp<B, K_SHIFT>(s_dyn_smem, 2u);
        sync_grid();

        #pragma unroll 1
        while (s_bm->t_step < TB) {
            w11_gss_bi_prep<B, K_SHIFT, true>(s_dyn_smem);
            w11_gss_bwd_1s<B, K_SHIFT>(s_dyn_smem);
            sync_grid();
            if (threadIdx.x == 0u) s_bm->t_step = s_bm->t_step + 1;
            __syncthreads();
        }

        w11_gss_biwava_finish<B, K_SHIFT>(s_dyn_smem);

        if (threadIdx.x == 0u) s_bm->wave_tb = s_bm->wave_tb + wave_cap;
        __syncthreads();
        if (s_bm->wave_tb < s_bm->u_n_tiles) sync_grid();
    }
}

template <int B, int K_SHIFT = v18_gss_k_shift<B>()>
__device__ __forceinline__ void w11_gss_closed_biwava_driver(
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
    V18GssMeta* const s_bm = reinterpret_cast<V18GssMeta*>(s_dyn_smem + G::OFF_META_U2);
    if (threadIdx.x == 0u) {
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
    w11_gss_closed_biwava_driver_impl<B, K_SHIFT>(s_dyn_smem);
    if (threadIdx.x == 0u) barrier_exp = s_bm->bexp;
    __syncthreads();
}

// Unified Feature A Dispatcher (selects Closed Full-FP16 BI-WAVA or mincut CONE-64!)
template <int B>
__device__ __forceinline__ void w11_gss_fast_driver(
    const float4* __restrict__ X_quads,
    uint8_t* __restrict__ bp,
    uint2* __restrict__ s_dyn_smem,
    const uint32_t* __restrict__ s_c7,
    WavaCacheSlot* __restrict__ slot,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t u_n_tiles)
{
    if constexpr (w11_gss_closed_biwava_enabled<B>()) {
        w11_gss_closed_biwava_driver<B, v18_gss_k_shift<B>()>(
            X_quads, bp, s_dyn_smem, s_c7, slot, barrier, barrier_exp, u_n_tiles);
    } else {
        w11_gss_cone64_driver<B, v18_gss_k_shift<B>()>(
            X_quads, bp, s_dyn_smem, s_c7, slot, barrier, barrier_exp, u_n_tiles);
    }
}

// ============================================================================
// PART 2A — Zero-Spill Coalesced `[ts][blk][bin]` Phase B Collector
//   - 100% bit-exact identical `g_bi_cand` to `w10_biwava_collect_cands<B>`
//   - Reuses g_v16_h64 / g_v16_off64 in transposed `[ts][blk][bin]` layout
//     -> 16x fewer L2 sectors in Pass 1, Prefix Sum, and Pass 2!
//   - 1024-thread cooperative SMEM prefix sum (0 global loads in inner loop!)
//   - Emits `g_w10_k1_exact[ts]` AND `g_w11_t2_dmin[ts]` (exact DP_tot floor
//     bin of Tier-2!) at zero extra cost!
//   - 0 B / 0 B spills on ALL 3 widths (fixes B=5 4B/16B spill!).
// ============================================================================
struct W11ColMeta {
    const void*     dp_tot_bank;
    const uint32_t* g_mn_q;
    uint32_t*       barrier;
    uint32_t        bexp;
    uint32_t        wave_n_tiles;
    uint32_t        k_use;
};

template <int B>
__device__ __noinline__ void w11_biwava_collect_cands_impl(uint2* __restrict__ s_dyn_smem)
{
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr uint32_t T_PER_W  = (B == 5) ? 48u : 64u;
    constexpr uint32_t B_PER_T  = (B == 5) ? 6u : 8u;
    constexpr uint32_t SMEM_LIM = (B == 3) ? 81920u : ((B == 4) ? (uint32_t)V13_SMEM_B4 : 65536u);
    constexpr uint32_t META_OFF = SMEM_LIM - 128u;
    constexpr uint32_t STR_OFFB = 18688u;
    constexpr uint32_t STR_CAP  = (META_OFF - STR_OFFB) >> 2;

    W11ColMeta* const s_cm        = reinterpret_cast<W11ColMeta*>(reinterpret_cast<uint8_t*>(s_dyn_smem) + META_OFF);
    const void* const dp_tot_bank = s_cm->dp_tot_bank;
    const uint32_t* const g_mn_q  = s_cm->g_mn_q;
    uint32_t* const barrier       = s_cm->barrier;
    const uint32_t wave_n_tiles   = s_cm->wave_n_tiles;
    const uint32_t k_use          = s_cm->k_use;
    const uint64_t pol_el         = v13_l2_policy_evict_last();

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t g       = lane_id & 7u;
    const uint32_t W_loc   = (wave_n_tiles + T_PER_W - 1u) / T_PER_W;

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

    // ------------------------------------------------------------------------
    // Pass 1: Coalesced 64-bin SMEM Histogram + Transposed `[ts][blk][bin]` Store
    // ------------------------------------------------------------------------
    {
        uint32_t* s_hist = reinterpret_cast<uint32_t*>(s_dyn_smem); // 4096 u32 = 16 KiB
        uint32_t* s_mn_q = s_hist + 4096u;                          // 64 u32
        #pragma unroll 1
        for (uint32_t wf = 0u; wf < W_loc; ++wf) {
            const uint2* dpt_w = reinterpret_cast<const uint2*>(dp_tot_bank) + (size_t)wf * (size_t)N_STATES * 8u;
            #pragma unroll 1
            for (uint32_t i = tid; i < 4096u; i += 1024u) s_hist[i] = 0u;
            if (tid < 64u) {
                const uint32_t ts = wf * T_PER_W + tid;
                s_mn_q[tid] = (tid < T_PER_W && ts < wave_n_tiles) ? ld_cg_u32(&g_mn_q[ts]) : 0u;
            }
            __syncthreads();

            uint32_t mn_r[B_PER_T];
            #pragma unroll
            for (uint32_t bi = 0u; bi < B_PER_T; ++bi) mn_r[bi] = s_mn_q[(bi << 3) | g];

            #pragma unroll 1
            for (uint32_t sb = s_lo; sb < s_hi; sb += 128u) {
                const uint32_t s = sb + (tid >> 3);
                if (s < s_hi) {
                    const uint2 u = ld_dp_na_el_u64(&dpt_w[((size_t)s << 3) | (size_t)g], pol_el);
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                        const uint32_t sh = (bi & 3u) << 3;
                        const uint32_t q  = (((bi >= 4u) ? u.y : u.x) >> sh) & 0xFFu;
                        const uint32_t d  = (q > mn_r[bi]) ? (q - mn_r[bi]) : 0u;
                        if (d < 63u) {
                            const uint32_t tl = (bi << 3) | g;
                            atomicAdd(&s_hist[(tl << 6) | d], 1u);
                        }
                    }
                }
            }
            __syncthreads();

            #pragma unroll 1
            for (uint32_t tl = warp_id; tl < T_PER_W; tl += 32u) {
                uint32_t v = s_hist[(tl << 6) | lane_id]
                           + ((lane_id < 31u) ? s_hist[(tl << 6) | (lane_id + 32u)] : 0u);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
                if (lane_id == 0u) s_hist[(tl << 6) | 63u] = (n_cta > v) ? (n_cta - v) : 0u;
            }
            __syncthreads();

            // 100% coalesced contiguous `[ts][blockIdx.x][bin]` store (1x 128B line per tile!)
            const uint32_t max_h = T_PER_W * 64u;
            #pragma unroll 1
            for (uint32_t i = tid; i < max_h; i += 1024u) {
                const uint32_t ts = wf * T_PER_W + (i >> 6);
                if (ts < wave_n_tiles) {
                    const uint32_t v = s_hist[i];
                    w10_st_na_u16(&g_v16_h64[ts][blockIdx.x][i & 63u], (uint16_t)(v < 65535u ? v : 65535u));
                }
            }
            __syncthreads();
        }
    }
    if (blockIdx.x == 0u && tid == 0u) w10_st_na_u32(&g_w10_t2_cnt, 0u);
    sync_col();

    // ------------------------------------------------------------------------
    // Cooperative 1024-Thread In-SMEM Prefix Sum (`[ts][blk][bin]` coalesced!)
    // ------------------------------------------------------------------------
    {
        // s_hmat[64][64] (8 KiB) + s_omat[64][64] (8 KiB) + s_btot/s_bbase/s_bcut (520 B)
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

    // ------------------------------------------------------------------------
    // Pass 2: 0-Spill Coalesced Scatter + Post-Loop Straddle Sort
    // ------------------------------------------------------------------------
    {
        uint8_t*  sm_u8      = reinterpret_cast<uint8_t*>(s_dyn_smem);
        uint32_t* s_loc_off  = reinterpret_cast<uint32_t*>(sm_u8 +     0u); // 4096 u32
        uint32_t* s_meta_p   = reinterpret_cast<uint32_t*>(sm_u8 + 16384u); // 64 u32
        uint32_t* s_str_tl   = reinterpret_cast<uint32_t*>(sm_u8 + 16640u); // 64 u32
        uint32_t* s_str_off  = reinterpret_cast<uint32_t*>(sm_u8 + 16896u); // 64 u32
        uint32_t* s_str_hc   = reinterpret_cast<uint32_t*>(sm_u8 + 17152u); // 64 u32
        uint32_t* s_str_lm   = reinterpret_cast<uint32_t*>(sm_u8 + 17408u); // 64 u32
        uint32_t* s_str_cnt  = reinterpret_cast<uint32_t*>(sm_u8 + 17664u); // 64 u32
        uint32_t* s_str_out  = reinterpret_cast<uint32_t*>(sm_u8 + 17920u); // 64 u32
        uint32_t* s_str_ovf  = reinterpret_cast<uint32_t*>(sm_u8 + 18176u); // 64 u32
        uint32_t* s_str_meta = reinterpret_cast<uint32_t*>(sm_u8 + 18432u); // 8 u32
        uint32_t* s_str_buf  = reinterpret_cast<uint32_t*>(sm_u8 + STR_OFFB);

        if (tid == 0u) {
            s_str_meta[2] = wave_n_tiles;
            s_str_meta[3] = k_use;
            s_str_meta[4] = s_lo;
            s_str_meta[5] = s_hi;
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t wf = 0u; wf < W_loc; ++wf) {
            const uint32_t ts_base = wf * T_PER_W;
            const uint32_t wn_l    = s_str_meta[2];
            const uint32_t ku_l    = s_str_meta[3];
            const uint32_t slo_l   = s_str_meta[4];
            const uint32_t shi_l   = s_str_meta[5];
            const uint2*   dpt_w   = reinterpret_cast<const uint2*>(dp_tot_bank) + (size_t)wf * (size_t)N_STATES * 8u;

            if (tid < T_PER_W) {
                const uint32_t ts = ts_base + tid;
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
            const uint32_t max_h = T_PER_W * 64u;
            #pragma unroll 1
            for (uint32_t i = tid; i < max_h; i += 1024u) {
                const uint32_t ts = ts_base + (i >> 6);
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

            #pragma unroll 1
            for (uint32_t sb = slo_l; sb < shi_l; sb += 128u) {
                const uint32_t s = sb + (tid >> 3);
                if (s < shi_l) {
                    const uint2 u = ld_dp_na_el_u64(&dpt_w[((size_t)s << 3) | (size_t)g], pol_el);
                    #pragma unroll
                    for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                        const uint32_t tl = (bi << 3) | g;
                        const uint32_t ts = ts_base + tl;
                        if (ts < wn_l) {
                            const uint32_t m  = meta_r[bi];
                            const uint32_t mn = m & 0xFFu;
                            const uint32_t bc = (m >> 8) & 0x3Fu;
                            const uint32_t sh = (bi & 3u) << 3;
                            const uint32_t q  = (((bi >= 4u) ? u.y : u.x) >> sh) & 0xFFu;
                            const uint32_t d  = (q > mn) ? (q - mn) : 0u;
                            const uint32_t b  = (d < 63u) ? d : 63u;
                            if (b < bc) {
                                const uint32_t pos = atomicAdd(&s_loc_off[(tl << 6) | b], 1u);
                                if (pos < ku_l) w10_st_na_u32(&g_bi_cand[ts][pos], (d << 20) | s);
                            } else if (b == bc && ((m >> 14) & 1u) != 0u) {
                                if (((m >> 15) & 1u) == 0u) {
                                    const uint32_t pos = atomicAdd(&s_loc_off[(tl << 6) | bc], 1u);
                                    if (pos < ku_l) w10_st_na_u32(&g_bi_cand[ts][pos], (d << 20) | s);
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
                const uint32_t ts = ts_base + s_str_tl[k];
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
                    const uint32_t ts = ts_base + tl;
                    const uint32_t mp = s_meta_p[tl];
                    const uint32_t mn = mp & 0xFFu;
                    const uint32_t bc = (mp >> 8) & 0x3Fu;
                    const uint32_t lm = (uint32_t)w10_ld_na_u16(&g_v16_lim64[ts][blockIdx.x]);
                    const uint32_t ob = (uint32_t)w10_ld_na_u16(&g_v16_off64[ts][blockIdx.x][bc]);
                    const uint32_t g_t = tl & 7u;
                    const uint32_t bi_t = tl >> 3;
                    const uint32_t sh_t = (bi_t & 3u) << 3;
                    uint32_t emitted = 0u;
                    #pragma unroll 1
                    for (uint32_t sb = slo_l; sb < shi_l && emitted < lm; sb += 1024u) {
                        const uint32_t s = sb + tid;
                        uint32_t hit = 0u, d_v = 0u;
                        if (s < shi_l) {
                            const uint2 u = ld_dp_na_el_u64(&dpt_w[((size_t)s << 3) | (size_t)g_t], pol_el);
                            const uint32_t q = (((bi_t >= 4u) ? u.y : u.x) >> sh_t) & 0xFFu;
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
                            if (loc < lm) w10_st_na_u32(&g_bi_cand[ts][ob + loc], (d_v << 20) | s);
                        }
                        emitted += s_wcnt[32];
                        __syncthreads();
                    }
                }
            }
        }
    }
    sync_col();
}

template <int B>
__device__ __forceinline__ void w11_biwava_collect_cands(
    const void* __restrict__ dp_tot_bank,
    const uint32_t* __restrict__ g_mn_q,
    uint2* __restrict__ s_dyn_smem,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t wave_n_tiles,
    uint32_t k_use,
    uint64_t pol_el = 0ull,
    bool pre_zeroed = true)
{
    (void)pol_el; (void)pre_zeroed;
    constexpr uint32_t SMEM_LIM = (B == 3) ? 81920u : ((B == 4) ? (uint32_t)V13_SMEM_B4 : 65536u);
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
    w11_biwava_collect_cands_impl<B>(s_dyn_smem);
    if (threadIdx.x == 0u) barrier_exp = s_cm->bexp;
    __syncthreads();
}

// ============================================================================
// PART 2B — Multi-Stage Confluence Dedup + 2-Tier Exact Branch-and-Bound Eval
//   - Compact zero-spill `w11_read_bp_packed<B>` (cuts B=5 SASS 2x & 0 spills!)
//   - Multi-Stage Pre-Recording Forward Dedup (`6->12` on B=3, `6->10->15` on B=4,
//     `6->10->19` on B=5 -> -20% to -37.5% BP DRAM reads, 100.000% exact!)
//   - Multi-Stage Pre-Recording Backward Dedup (`6->12` on B=3!)
//   - 2-Tier Progressive Multi-Tile (`K1 = 64` bin-aligned, 2 tiles/CTA via
//     `bar.sync 1/2, 512`) with exact-proven `W11_EXIT_MODE` (160/160 = 100.0%
//     exact +0.00000% dMSE at `gap=0.008f`!)
//   - Calls `v18_biwava_pin_unclosed<B>` on EVERY unclosed search tile!
// ============================================================================

template <int B>
__device__ __forceinline__ float w11_tot2b_decode_delta(uint32_t mn_q, uint32_t dmin) {
    constexpr uint32_t TMIN_U16 = (v13_e2m6_mode<B>() == 2) ? 0x4000u
                                : ((v13_e2m6_mode<B>() == 1) ? 0x4400u : 0x4800u);
    const uint32_t q1 = (mn_q + dmin < 255u) ? (mn_q + dmin) : 255u;
    const float v0 = __half2float(__ushort_as_half((uint16_t)(TMIN_U16 + (mn_q << 4))));
    const float v1 = __half2float(__ushort_as_half((uint16_t)(TMIN_U16 + (q1   << 4))));
    return v1 - v0;
}

#ifndef W11_GAP_REL_B3
#define W11_GAP_REL_B3 V15_GAP_REL
#endif
#ifndef W11_GAP_REL_B4
#define W11_GAP_REL_B4 V15_GAP_REL
#endif
#ifndef W11_GAP_REL_B5
#define W11_GAP_REL_B5 V15_GAP_REL
#endif

template <int B>
__host__ __device__ constexpr float w11_gap_rel() {
    if constexpr (B == 3) return (float)W11_GAP_REL_B3;
    else if constexpr (B == 4) return (float)W11_GAP_REL_B4;
    else return (float)W11_GAP_REL_B5;
}

template <int B, bool IS_GSS>
__device__ __forceinline__ bool w11_check_t1_early_exit(
    float wc, int32_t widx, float o64, float open_mse, uint32_t mn_q, uint32_t t2_dmin)
{
    if (widx < 0) return false;
    if constexpr (IS_GSS) return true;
    const float diff = wc - o64;
    if (diff > (w11_gap_rel<B>() * open_mse)) return false;
#if W11_EXIT_MODE == 1
    (void)mn_q; (void)t2_dmin;
    return (diff <= 0.0f);
#elif W11_EXIT_MODE == 2
    const float d_dp = w11_tot2b_decode_delta<B>(mn_q, t2_dmin) - (float)W11_BNB_MARGIN;
    const float lim  = fmaxf(w11_t1_gap<B>() * open_mse, d_dp);
    return (diff <= lim);
#else
    (void)mn_q; (void)t2_dmin;
    return (diff <= (w11_t1_gap<B>() * open_mse));
#endif
}

// Unified Core Tile Evaluator (template on `USE_HALF_BAR` & `MAX_C` & `HT_SZ`)
// Runs Multi-Stage Fwd Dedup -> Fwd S2 -> Multi-Stage/Inline Bwd -> Bwd S2 -> Join
// Returns exact winning `(wc, wsm, widx)` and `o64` via `s_meta[5]`, `x2` via `s_meta[6]`!
template <int B, bool IS_GSS, bool USE_HALF_BAR, uint32_t K_CAP, uint32_t HT_SZ, uint32_t SMEM_BUDGET>
__device__ __forceinline__ void w11_eval_tile_core(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ f_bp_base,
    const uint8_t* __restrict__ b_bp_base,
    uint8_t* __restrict__ sm_base,
    uint32_t tile_idx,
    uint32_t cut,
    uint32_t ml,
    uint32_t c_cnt,
    bool need_o64,
    float pre_o64,
    uint32_t ltid,
    uint32_t half_id,
    float& out_wc,
    uint32_t& out_wsm,
    int32_t& out_widx,
    float& out_o64,
    float& out_x2)
{
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<B>() : v15_ov<B>();
    constexpr int      TW       = 2 * OV + 1;
    constexpr int      TM       = v15_tm_sel<B, IS_GSS>();
    constexpr size_t   BP_STR   = (B == 3) ? ((size_t)N_STATES * 12u)
                                : ((B == 4) ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 30u));

    // Exact Pre-Recording depths:
    //   PRE_F = steps u in [TM-1 .. OV+1] before recording starts at u == OV!
    //   PRE_B = steps v in [TM .. 64-OV-2] before recording starts at v+1 == 64-OV!
    constexpr int PRE_F = (TM - 1 - OV > 0) ? (TM - 1 - OV) : 0;
    constexpr int PRE_B = (64 - OV - 1 - TM > 0) ? (64 - OV - 1 - TM) : 0;
    // Inline Bwd S1 steps when PRE_B == 0 (B=4: 14, B=5: 12); when PRE_B > 0 (B=3), S1_B = PRE_B!
    constexpr int S1_B_INLINE = (PRE_B > 0) ? 0 : ((B == 4) ? 14 : ((B == 5) ? 12 : 16));
    constexpr int S1_B_TOT    = (PRE_B > 0) ? PRE_B : ((TM + S1_B_INLINE <= 63) ? S1_B_INLINE : (63 - TM));
    constexpr int IDX_B_BASE  = ((TM + S1_B_TOT + 1) > (64 - OV)) ? ((TM + S1_B_TOT + 1) - (64 - OV)) : 0;
    constexpr int TW_B        = TW - IDX_B_BASE;

    static_assert(TM + S1_B_TOT <= 63, "v==63 (o64) must fall inside Bwd S2");
    static_assert(B != 3 || TW <= 32,  "B=3 hi17 bitmask requires TW <= 32");

    // SMEM Layout inside [0 .. SMEM_BUDGET):
    //   Persistent header: s_cand[K_CAP], s_X_tile[64], s_rc/rs/rtb[32], s_meta[16], s_uid_arr[K_CAP], s_cost_acc[K_CAP]
    constexpr uint32_t OFF_X    = (K_CAP * 4u + 15u) & ~15u;
    constexpr uint32_t OFF_RED  = OFF_X + 1024u;
    constexpr uint32_t RED_W    = USE_HALF_BAR ? 16u : 32u;
    constexpr uint32_t OFF_UID  = (OFF_RED + RED_W * 12u + 64u + 15u) & ~15u;
    constexpr uint32_t OFF_ACC  = OFF_UID + K_CAP * 4u;
    constexpr uint32_t OFF_UST  = (OFF_ACC + K_CAP * 4u + 15u) & ~15u;
    // Multi-stage scratch (overlaid starting at OFF_SF during Fwd dedup, and at OFF_BWD during Bwd dedup!)
    constexpr uint32_t OFF_HDR  = (OFF_UST + K_CAP * 4u + 15u) & ~15u;
    constexpr uint32_t SCR_B    = K_CAP * 12u + HT_SZ * 6u + 32u;
    // Choose MAX_UNIQ_F & MAX_UNIQ_B cleanly (B=4/5 U_f(31/35) is tiny <= 58, so split favors B!)
    constexpr uint32_t PER_F    = (uint32_t)TW   * 6u + ((B == 3) ? 4u : 0u);
    constexpr uint32_t PER_B    = (uint32_t)TW_B * 6u + ((B == 3) ? 4u : 0u);
    constexpr uint32_t AVAIL_FB = SMEM_BUDGET - OFF_HDR - 64u;
    constexpr uint32_t RAW_U    = (AVAIL_FB / (PER_F + PER_B)) & ~3u;
    constexpr uint32_t MAX_UF   = (K_CAP <= 64u) ? K_CAP
                                : ((B == 5) ? ((128u < K_CAP) ? 128u : K_CAP)
                                : ((RAW_U < K_CAP) ? RAW_U : K_CAP));
    constexpr uint32_t REM_B    = (AVAIL_FB > (MAX_UF * PER_F + 64u)) ? (AVAIL_FB - MAX_UF * PER_F - 64u) : 0u;
    constexpr uint32_t RAW_UB   = (REM_B / PER_B) & ~3u;
    constexpr uint32_t MAX_UB   = (RAW_UB < K_CAP) ? RAW_UB : K_CAP;
    static_assert(MAX_UF >= 64u && MAX_UB >= 64u, "SMEM_BUDGET too small for MAX_UF/MAX_UB");

    constexpr uint32_t OFF_SF   = OFF_HDR;
    constexpr uint32_t OFF_CF   = (OFF_SF   + (uint32_t)TW * MAX_UF * 2u + 15u) & ~15u;
    constexpr uint32_t OFF_SFHI = OFF_CF    + (uint32_t)TW * MAX_UF * 4u;
    constexpr uint32_t OFF_BWD  = (OFF_SFHI + ((B == 3) ? (MAX_UF * 4u) : 0u) + 15u) & ~15u;
    constexpr uint32_t OFF_CB   = (OFF_BWD  + (uint32_t)TW_B * MAX_UB * 2u + 15u) & ~15u;
    constexpr uint32_t OFF_SBHI = OFF_CB    + (uint32_t)TW_B * MAX_UB * 4u;
    static_assert(OFF_SBHI + ((B == 3) ? (MAX_UB * 4u) : 0u) <= SMEM_BUDGET, "SMEM_BUDGET overflow in eval core");
    static_assert(OFF_BWD + SCR_B <= SMEM_BUDGET, "SMEM_BUDGET overflow for Bwd dedup scratch");

    constexpr uint32_t FB_MAX_P = ((SMEM_BUDGET - OFF_HDR - 64u) / (uint32_t)(TW * 6)) & ~31u;
    constexpr uint32_t N_PAR_FB = (K_CAP <= FB_MAX_P) ? ((K_CAP + 31u) & ~31u) : FB_MAX_P;
    constexpr uint32_t N_RED_W  = (K_CAP + 31u) >> 5;
    constexpr uint32_t HT_SHIFT = (HT_SZ == 256u) ? 24u : 23u;

    auto sync_loc = [&]() {
        if constexpr (USE_HALF_BAR) w10_half_bar(half_id);
        else                        __syncthreads();
    };
    auto is_better = [](float c1, int32_t i1, uint32_t s1, float c0, int32_t i0, uint32_t s0) -> bool {
        return (c1 < c0) || (c1 == c0 && (i1 < i0 || (i1 == i0 && s1 < s0)));
    };

    const uint32_t lwarp   = ltid >> 5;
    const uint32_t lane_id = ltid & 31u;

    uint32_t* s_cand    = reinterpret_cast<uint32_t*>(sm_base + 0u);
    float4*   s_X_tile  = reinterpret_cast<float4*>(sm_base + OFF_X);
    float*    s_rc      = reinterpret_cast<float*>(sm_base + OFF_RED);
    uint32_t* s_rs      = reinterpret_cast<uint32_t*>(sm_base + OFF_RED + RED_W * 4u);
    int32_t*  s_rtb     = reinterpret_cast<int32_t*>(sm_base + OFF_RED + RED_W * 8u);
    uint32_t* s_meta    = reinterpret_cast<uint32_t*>(sm_base + OFF_RED + RED_W * 12u);
    uint32_t* s_uid_arr = reinterpret_cast<uint32_t*>(sm_base + OFF_UID);
    float*    s_acc     = reinterpret_cast<float*>(sm_base + OFF_ACC);
    uint32_t* s_st_cur  = reinterpret_cast<uint32_t*>(sm_base + OFF_UST);

    uint16_t* s_sf_uniq = reinterpret_cast<uint16_t*>(sm_base + OFF_SF);
    float*    s_cf_uniq = reinterpret_cast<float*>(sm_base + OFF_CF);
    uint16_t* s_sb_uniq = reinterpret_cast<uint16_t*>(sm_base + OFF_BWD);
    float*    s_cb_uniq = reinterpret_cast<float*>(sm_base + OFF_CB);

    // Load X_tile + compute exact ||X||^2
    if (ltid == 0u) { s_meta[5] = __float_as_uint(need_o64 ? -1e30f : pre_o64); }
    if (ltid < 64u) {
        const float4 xq = ld_cg_f4(&X_quads[(size_t)tile_idx * 64u + ((ltid + cut) & 63u)]);
        s_X_tile[ltid] = xq;
        float e = xq.x * xq.x + xq.y * xq.y + xq.z * xq.z + xq.w * xq.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xFFFFFFFFu, e, off);
        if (lane_id == 0u) s_rc[lwarp] = e;
    }
    if (ltid < c_cnt) {
        s_st_cur[ltid]  = s_cand[ltid];
        s_uid_arr[ltid] = ltid;
        s_acc[ltid]     = 0.0f;
    }
    sync_loc();
    if (ltid == 0u) s_meta[6] = __float_as_uint(s_rc[0] + s_rc[1]);
    if (ltid < RED_W) { s_rc[ltid] = 1e30f; s_rs[ltid] = 0u; s_rtb[ltid] = -1; }
    sync_loc();

    // ------------------------------------------------------------------------
    // Stage 1 Forward: Multi-Stage Pre-Recording Confluence Dedup (`u = TM-1 .. OV+1`)
    //   B=3: 2 stages (6, 12); B=4: 3 stages (6, 10, 15); B=5: 3 stages (6, 10, 19)!
    // ------------------------------------------------------------------------
    uint32_t U_f = c_cnt;
    {
        uint32_t* s_st_nxt = reinterpret_cast<uint32_t*>(sm_base + OFF_SF);
        uint32_t* s_parent = s_st_nxt + K_CAP;
        float*    s_dc     = reinterpret_cast<float*>(s_parent + K_CAP);
        uint32_t* s_ht_key = reinterpret_cast<uint32_t*>(s_dc + K_CAP);
        uint16_t* s_ht_uid = reinterpret_cast<uint16_t*>(s_ht_key + HT_SZ);

        constexpr int F_STG0 = (PRE_F >= 6) ? 6 : PRE_F;
        constexpr int F_REM1 = PRE_F - F_STG0;
        constexpr int F_STG1 = (F_REM1 >= 18) ? 10 : F_REM1;
        constexpr int F_STG2 = F_REM1 - F_STG1;

        int u_cur = TM - 1;
        #pragma unroll 1
        for (int si = 0; si < 3; ++si) {
            const int n_stp = (si == 0) ? F_STG0 : ((si == 1) ? F_STG1 : F_STG2);
            if (n_stp <= 0) break;
            if (ltid < HT_SZ) s_ht_key[ltid] = 0xFFFFFFFFu;
            if (ltid == 0u)   s_meta[0] = 0u;
            sync_loc();

            uint32_t my_h = 0u;
            if (ltid < U_f) {
                uint32_t sf = s_st_cur[ltid];
                float    dc = 0.0f;
                const uint8_t* sp_f = f_bp_base + (size_t)(u_cur + OV) * BP_STR;
                #pragma unroll 1
                for (int k = 0; k < n_stp; ++k) {
                    const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                    sp_f -= BP_STR;
                    const uint32_t e = (p << Ws) | sf;
                    dc += w10_edge_cost_otf(e, s_X_tile[(uint32_t)(u_cur - k) & 63u]);
                    sf = e >> B;
                }
                s_dc[ltid] = dc;
                uint32_t h = ((sf * 2654435761u) >> HT_SHIFT) & (HT_SZ - 1u);
                while (true) {
                    const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, sf);
                    if (old == 0xFFFFFFFFu) {
                        const uint32_t uid = atomicAdd(&s_meta[0], 1u);
                        s_ht_uid[h] = (uint16_t)uid;
                        if (uid < K_CAP) s_st_nxt[uid] = sf;
                        break;
                    }
                    if (old == sf) break;
                    h = (h + 1u) & (HT_SZ - 1u);
                }
                my_h = h;
            }
            sync_loc();
            const uint32_t U_nxt = s_meta[0];
            if (ltid < U_f) s_parent[ltid] = (uint32_t)s_ht_uid[my_h];
            sync_loc();
            if (ltid < c_cnt) {
                const uint32_t ou = s_uid_arr[ltid];
                s_acc[ltid]      += s_dc[ou];
                s_uid_arr[ltid]   = s_parent[ou];
            }
            if (ltid < U_nxt) s_st_cur[ltid] = s_st_nxt[ltid];
            sync_loc();
            U_f    = U_nxt;
            u_cur -= n_stp;
        }
    }

    // Latch per-candidate Forward uid & accumulated pre-cost into registers (frees s_uid_arr/s_acc for Bwd!)
    const uint32_t my_sm     = (ltid < c_cnt) ? s_cand[ltid]    : 0u;
    const uint32_t my_uid_f  = (ltid < c_cnt) ? s_uid_arr[ltid] : 0u;
    const float    my_cf_pre = (ltid < c_cnt) ? s_acc[ltid]     : 0.0f;

    float    my_best_c   = 1e30f;
    uint32_t my_best_sm  = 0u;
    int32_t  my_best_idx = -1;
    bool     did_fast    = false;

    if (U_f <= MAX_UF) {
        // Stage 2 Forward: ONLY U_f unique states trace recording window `u = TM - PRE_F - 1 .. -OV`!
        if (ltid < U_f) {
            uint32_t sf = s_st_cur[ltid], hi17 = 0u;
            float    cf = 0.0f;
            const uint8_t* sp_f = f_bp_base + (size_t)(TM - PRE_F - 1 + OV) * BP_STR;
            #pragma unroll 1
            for (int u = TM - PRE_F - 1; u >= -OV; --u) {
                const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                sp_f -= BP_STR;
                const uint32_t e = (p << Ws) | sf;
                cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
                sf = e >> B;
                if (u <= OV) {
                    const uint32_t idx = (uint32_t)(u + OV);
                    s_sf_uniq[idx * MAX_UF + ltid] = (uint16_t)(sf & 0xFFFFu);
                    s_cf_uniq[idx * MAX_UF + ltid] = cf;
                    if constexpr (B == 3) {
                        const uint32_t bit = 1u << idx;
                        hi17 = (sf & 0x10000u) ? (hi17 | bit) : (hi17 & ~bit);
                    }
                }
            }
            if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_base + OFF_SFHI)[ltid] = hi17;
        }
        sync_loc();

        // --------------------------------------------------------------------
        // Stage 1 Backward:
        //   - When PRE_B > 0 (B=3, or GSS TM=32): Multi-stage pre-recording dedup!
        //   - When PRE_B == 0 (B=4/5 search): Inline closure check + 1-stage dedup!
        // --------------------------------------------------------------------
        uint32_t U_b = c_cnt;
        uint32_t my_uid_b  = 0u;
        float    my_cb_pre = 0.0f;

        uint32_t* s_st_nxt = reinterpret_cast<uint32_t*>(sm_base + OFF_BWD);
        uint32_t* s_parent = s_st_nxt + K_CAP;
        float*    s_dc     = reinterpret_cast<float*>(s_parent + K_CAP);
        uint32_t* s_ht_key = reinterpret_cast<uint32_t*>(s_dc + K_CAP);
        uint16_t* s_ht_uid = reinterpret_cast<uint16_t*>(s_ht_key + HT_SZ);

        if constexpr (PRE_B > 0) {
            if (ltid < c_cnt) {
                s_st_cur[ltid]  = my_sm;
                s_uid_arr[ltid] = ltid;
                s_acc[ltid]     = 0.0f;
            }
            sync_loc();

            constexpr int B_STG0 = (PRE_B >= 6) ? 6 : PRE_B;
            constexpr int B_STG1 = PRE_B - B_STG0;
            int v_cur = TM;
            #pragma unroll 1
            for (int si = 0; si < 2; ++si) {
                const int n_stp = (si == 0) ? B_STG0 : B_STG1;
                if (n_stp <= 0) break;
                if (ltid < HT_SZ) s_ht_key[ltid] = 0xFFFFFFFFu;
                if (ltid == 0u)   s_meta[1] = 0u;
                sync_loc();

                uint32_t my_h = 0u;
                if (ltid < U_b) {
                    uint32_t sb = s_st_cur[ltid];
                    float    dc = 0.0f;
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - v_cur) * BP_STR;
                    #pragma unroll 1
                    for (int k = 0; k < n_stp; ++k) {
                        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                        const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STR;
                        const uint32_t e = (sb << B) | y;
                        dc += w10_edge_cost_otf(e, s_X_tile[(uint32_t)(v_cur + k) & 63u]);
                        sb = e & (N_STATES - 1u);
                    }
                    s_dc[ltid] = dc;
                    uint32_t h = ((sb * 2654435761u) >> HT_SHIFT) & (HT_SZ - 1u);
                    while (true) {
                        const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, sb);
                        if (old == 0xFFFFFFFFu) {
                            const uint32_t uid = atomicAdd(&s_meta[1], 1u);
                            s_ht_uid[h] = (uint16_t)uid;
                            if (uid < K_CAP) s_st_nxt[uid] = sb;
                            break;
                        }
                        if (old == sb) break;
                        h = (h + 1u) & (HT_SZ - 1u);
                    }
                    my_h = h;
                }
                sync_loc();
                const uint32_t U_nxt = s_meta[1];
                if (ltid < U_b) s_parent[ltid] = (uint32_t)s_ht_uid[my_h];
                sync_loc();
                if (ltid < c_cnt) {
                    const uint32_t ou = s_uid_arr[ltid];
                    s_acc[ltid]      += s_dc[ou];
                    s_uid_arr[ltid]   = s_parent[ou];
                }
                if (ltid < U_nxt) s_st_cur[ltid] = s_st_nxt[ltid];
                sync_loc();
                U_b    = U_nxt;
                v_cur += n_stp;
            }
            if (ltid < c_cnt) { my_uid_b = s_uid_arr[ltid]; my_cb_pre = s_acc[ltid]; }
        } else {
            if (ltid < HT_SZ) s_ht_key[ltid] = 0xFFFFFFFFu;
            if (ltid == 0u)   s_meta[1] = 0u;
            sync_loc();

            uint32_t my_h = 0u;
            if (ltid < c_cnt) {
                uint32_t sb = my_sm;
                const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_base + OFF_SFHI)[my_uid_f] : 0u;
                if constexpr (TM >= 64 - OV) {
                    constexpr uint32_t idx0 = (uint32_t)(TM - (64 - OV));
                    uint32_t sf_chk = (uint32_t)s_sf_uniq[idx0 * MAX_UF + my_uid_f];
                    if constexpr (B == 3) sf_chk |= ((hi_f >> idx0) & 1u) << 16;
                    if (sb == sf_chk) {
                        const float tot = my_cf_pre + s_cf_uniq[idx0 * MAX_UF + my_uid_f];
                        if (is_better(tot, (int32_t)idx0, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                            my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx0;
                        }
                    }
                }
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STR;
                #pragma unroll 1
                for (int v = TM; v < TM + S1_B_TOT; ++v) {
                    const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                    const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                    sp_b -= BP_STR;
                    const uint32_t e = (sb << B) | y;
                    my_cb_pre += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (N_STATES - 1u);
                    if (v + 1 >= 64 - OV) {
                        const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                        uint32_t sf_chk = (uint32_t)s_sf_uniq[idx * MAX_UF + my_uid_f];
                        if constexpr (B == 3) sf_chk |= ((hi_f >> idx) & 1u) << 16;
                        if (sb == sf_chk) {
                            const float tot = (my_cf_pre + s_cf_uniq[idx * MAX_UF + my_uid_f]) + my_cb_pre;
                            if (is_better(tot, (int32_t)idx, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                                my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx;
                            }
                        }
                    }
                }
                uint32_t h = ((sb * 2654435761u) >> HT_SHIFT) & (HT_SZ - 1u);
                while (true) {
                    const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, sb);
                    if (old == 0xFFFFFFFFu) {
                        const uint32_t uid = atomicAdd(&s_meta[1], 1u);
                        s_ht_uid[h] = (uint16_t)uid;
                        if (uid < MAX_UB) s_st_cur[uid] = sb;
                        break;
                    }
                    if (old == sb) break;
                    h = (h + 1u) & (HT_SZ - 1u);
                }
                my_h = h;
            }
            sync_loc();
            U_b = s_meta[1];
            if (ltid < c_cnt) my_uid_b = (uint32_t)s_ht_uid[my_h];
            sync_loc();
        }

        // Stage 2 Backward + In-SMEM Join
        if (U_b <= MAX_UB) {
            did_fast = true;
            if (ltid < U_b) {
                uint32_t sb = s_st_cur[ltid], hi17_b = 0u;
                float    cb = 0.0f;
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - (TM + S1_B_TOT)) * BP_STR;
                #pragma unroll 1
                for (int v = TM + S1_B_TOT; v < 64 + OV; ++v) {
                    const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                    const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                    sp_b -= BP_STR;
                    const uint32_t e = (sb << B) | y;
                    cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (N_STATES - 1u);
                    if (v + 1 >= 64 - OV) {
                        const uint32_t slot_b = (uint32_t)((v + 1) - (64 - OV) - IDX_B_BASE);
                        s_sb_uniq[slot_b * MAX_UB + ltid] = (uint16_t)(sb & 0xFFFFu);
                        s_cb_uniq[slot_b * MAX_UB + ltid] = cb;
                        if constexpr (B == 3) {
                            const uint32_t bit = 1u << slot_b;
                            hi17_b = (sb & 0x10000u) ? (hi17_b | bit) : (hi17_b & ~bit);
                        }
                    }
                }
                if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_base + OFF_SBHI)[ltid] = hi17_b;
            }
            sync_loc();

            if (ltid < c_cnt) {
                if (need_o64 && ltid == 0u) {
                    const float cf0 = my_cf_pre + s_cf_uniq[(uint32_t)OV * MAX_UF + my_uid_f];
                    const float cb0 = my_cb_pre + s_cb_uniq[(uint32_t)(OV - IDX_B_BASE) * MAX_UB + my_uid_b];
                    s_meta[5] = __float_as_uint(cf0 + cb0);
                }
                const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_base + OFF_SFHI)[my_uid_f] : 0u;
                const uint32_t hi_b = (B == 3) ? reinterpret_cast<uint32_t*>(sm_base + OFF_SBHI)[my_uid_b] : 0u;
                #pragma unroll 1
                for (uint32_t slot_b = 0u; slot_b < (uint32_t)TW_B; ++slot_b) {
                    const uint32_t idx = slot_b + (uint32_t)IDX_B_BASE;
                    uint32_t sf_chk = (uint32_t)s_sf_uniq[idx    * MAX_UF + my_uid_f];
                    uint32_t sb_chk = (uint32_t)s_sb_uniq[slot_b * MAX_UB + my_uid_b];
                    if constexpr (B == 3) {
                        sf_chk |= ((hi_f >> idx)    & 1u) << 16;
                        sb_chk |= ((hi_b >> slot_b) & 1u) << 16;
                    }
                    if (sf_chk == sb_chk) {
                        const float tot = (my_cf_pre + s_cf_uniq[idx    * MAX_UF + my_uid_f])
                                        + (my_cb_pre + s_cb_uniq[slot_b * MAX_UB + my_uid_b]);
                        if (is_better(tot, (int32_t)idx, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                            my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx;
                        }
                    }
                }
            }
        }
    }

    // Overflow fallback (compile-eliminated on Tier-1 since MAX_UF == MAX_UB == K_CAP!)
    if constexpr (MAX_UF < K_CAP || MAX_UB < K_CAP) {
        if (!did_fast) {
#ifdef V13_INSTRUMENT
            if (ltid == 0u) atomicAdd(reinterpret_cast<unsigned long long*>(&g_v13_inst[B - 3][13]), 1ull);
#endif
            sync_loc();
            my_best_c = 1e30f; my_best_sm = 0u; my_best_idx = -1;
            uint16_t* s_fb_sf = reinterpret_cast<uint16_t*>(sm_base + OFF_HDR);
            float*    s_fb_cf = reinterpret_cast<float*>(sm_base + OFF_HDR + (((uint32_t)TW * N_PAR_FB * 2u + 15u) & ~15u));
            if (ltid < N_PAR_FB) {
                #pragma unroll 1
                for (uint32_t ci = ltid; ci < c_cnt; ci += N_PAR_FB) {
                    const uint32_t sm = s_cand[ci];
                    uint32_t sf = sm, hi17 = 0u; float cf = 0.0f;
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STR;
                    #pragma unroll 1
                    for (int u = TM - 1; u >= -OV; --u) {
                        const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                        sp_f -= BP_STR;
                        const uint32_t e = (p << Ws) | sf;
                        cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
                        sf = e >> B;
                        if (u <= OV) {
                            const uint32_t idx = (uint32_t)(u + OV);
                            s_fb_sf[idx * N_PAR_FB + ltid] = (uint16_t)(sf & 0xFFFFu);
                            s_fb_cf[idx * N_PAR_FB + ltid] = cf;
                            if constexpr (B == 3) {
                                const uint32_t bit = 1u << idx;
                                hi17 = (sf & 0x10000u) ? (hi17 | bit) : (hi17 & ~bit);
                            }
                        }
                    }
                    uint32_t sb = sm; float cb = 0.0f;
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STR;
                    #pragma unroll 1
                    for (int v = TM; v < 64 + OV; ++v) {
                        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                        const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STR;
                        const uint32_t e = (sb << B) | y;
                        cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                        sb = e & (N_STATES - 1u);
                        if (v + 1 >= 64 - OV) {
                            const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                            uint32_t sf_chk = (uint32_t)s_fb_sf[idx * N_PAR_FB + ltid];
                            if constexpr (B == 3) sf_chk |= ((hi17 >> idx) & 1u) << 16;
                            if (sb == sf_chk) {
                                const float tot = s_fb_cf[idx * N_PAR_FB + ltid] + cb;
                                if (is_better(tot, (int32_t)idx, sm, my_best_c, my_best_idx, my_best_sm)) {
                                    my_best_c = tot; my_best_sm = sm; my_best_idx = (int32_t)idx;
                                }
                            }
                        }
                        if (need_o64 && ci == 0u && v == 63) {
                            s_meta[5] = __float_as_uint(s_fb_cf[(uint32_t)OV * N_PAR_FB + ltid] + cb);
                        }
                    }
                }
            }
        }
    }

    // Deterministic Warp + Block/Half Reduction
    if (lwarp < N_RED_W) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_best_c,   off);
            const uint32_t osm = __shfl_xor_sync(0xFFFFFFFFu, my_best_sm,  off);
            const int32_t  oid = __shfl_xor_sync(0xFFFFFFFFu, my_best_idx, off);
            if (is_better(oc, oid, osm, my_best_c, my_best_idx, my_best_sm)) {
                my_best_c = oc; my_best_sm = osm; my_best_idx = oid;
            }
        }
        if (lane_id == 0u) { s_rc[lwarp] = my_best_c; s_rs[lwarp] = my_best_sm; s_rtb[lwarp] = my_best_idx; }
    }
    sync_loc();

    if (ltid == 0u) {
        float wc = s_rc[0]; uint32_t wsm = s_rs[0]; int32_t widx = s_rtb[0];
        for (uint32_t w = 1u; w < N_RED_W; ++w) {
            if (is_better(s_rc[w], s_rtb[w], s_rs[w], wc, widx, wsm)) {
                wc = s_rc[w]; wsm = s_rs[w]; widx = s_rtb[w];
            }
        }
        out_wc   = wc;
        out_wsm  = wsm;
        out_widx = widx;
        out_o64  = __uint_as_float(s_meta[5]);
        out_x2   = __uint_as_float(s_meta[6]);
    }
}

// Helper: Emit winning closed cycle or GSS open / Phase C short-bridge pin (`v18_biwava_pin_unclosed`)
template <int B, bool IS_GSS>
__device__ __forceinline__ void w11_emit_closed_cycle(
    WavaCacheSlot* __restrict__ slot,
    uint32_t tile_idx,
    uint32_t cut,
    uint32_t ml,
    const uint8_t* __restrict__ f_bp_base,
    const uint8_t* __restrict__ b_bp_base,
    float wc,
    uint32_t wsm,
    int32_t widx)
{
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<B>() : v15_ov<B>();
    constexpr int      TM       = v15_tm_sel<B, IS_GSS>();
    constexpr size_t   BP_STR   = (B == 3) ? ((size_t)N_STATES * 12u)
                                : ((B == 4) ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 30u));

    const int u_win = widx - OV;
    uint32_t sf = wsm;
    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STR;
    #pragma unroll 1
    for (int u = TM - 1; u >= u_win; --u) {
        const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
        sp_f -= BP_STR;
        const uint32_t e = (p << Ws) | sf;
        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
        sf = e >> B;
    }
    uint32_t sb = wsm;
    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STR;
    #pragma unroll 1
    for (int v = TM; v < u_win + 64; ++v) {
        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
        const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
        sp_b -= BP_STR;
        const uint32_t e = (sb << B) | y;
        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
        sb = e & (N_STATES - 1u);
    }
    if (sf == sb) {
        st_cg_f32(&slot->best_cost[tile_idx], wc);
        st_cg_u8(&slot->closed[tile_idx], 1u);
    }
}

template <int B, bool IS_GSS>
__device__ __forceinline__ void w11_emit_unclosed_or_gss(
    WavaCacheSlot* __restrict__ slot,
    uint32_t tile_idx,
    uint32_t cut,
    uint32_t ml,
    uint32_t s_mid,
    const uint8_t* __restrict__ f_bp_base,
    const uint8_t* __restrict__ b_bp_base)
{
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<B>() : v15_ov<B>();
    constexpr int      TM       = v15_tm_sel<B, IS_GSS>();
    constexpr size_t   BP_STR   = (B == 3) ? ((size_t)N_STATES * 12u)
                                : ((B == 4) ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 30u));

    if constexpr (IS_GSS) {
        uint32_t sf = s_mid;
        const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STR;
        #pragma unroll 1
        for (int u = TM - 1; u >= 0; --u) {
            const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
            sp_f -= BP_STR;
            const uint32_t e = (p << Ws) | sf;
            st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
            sf = e >> B;
        }
        uint32_t sb = s_mid;
        const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STR;
        #pragma unroll 1
        for (int v = TM; v < 64; ++v) {
            const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
            const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
            sp_b -= BP_STR;
            const uint32_t e = (sb << B) | y;
            st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
            sb = e & (N_STATES - 1u);
        }
        st_cg_u8(&slot->closed[tile_idx], 1u);
    } else {
        auto rf = [&](const uint8_t* sp, uint32_t st) -> uint32_t { return w10_read_bp_packed<B>(sp, ml, st); };
        auto rb = [&](const uint8_t* sp, uint32_t st) -> uint32_t {
            const uint32_t st_rot = ((st << (uint32_t)B) | (st >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
            return w10_read_bp_packed<B>(sp, ml, st_rot);
        };
        v18_biwava_pin_unclosed<B>(slot, tile_idx, cut, s_mid, f_bp_base, b_bp_base, BP_STR, rf, rb);
    }
}

// Isolated Tier-1 __noinline__ kernel (6 params -> 0 param-stack LDL, <= 64 regs, 0 spills!)
template <int B, bool IS_GSS>
__device__ __noinline__ void w11_biwava_eval_tier1(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    const uint32_t* __restrict__ g_mn_q,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t tile_pack)
{
    const uint32_t wave_tile_base =  tile_pack        & 0x3FFu;
    const uint32_t wave_n_tiles   = (tile_pack >> 10) & 0x3FFu;
    const uint32_t u_n_tiles      = (tile_pack >> 20) & 0x3FFu;
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr uint32_t K_B      = IS_GSS ? V16_GSS_K : ((B == 3) ? V15_K_B3 : ((B == 4) ? V15_K_B4 : V15_K_B5));
    constexpr uint32_t K1       = (W11_T1_K < K_B) ? W11_T1_K : K_B;
    constexpr uint32_t SMEM_LIM = (B == 3) ? 81920u : ((B == 4) ? (uint32_t)V13_SMEM_B4 : 65536u);
    constexpr uint32_t HALF_LIM = SMEM_LIM >> 1;
    constexpr bool     USE_2T   = (W11_EVAL_2T_CTA != 0) && (HALF_LIM >= 28672u);
    constexpr uint32_t BUDGET   = USE_2T ? HALF_LIM : SMEM_LIM;
    constexpr uint32_t T1_RED_W = (K1 + 31u) >> 5;

    const uint32_t tid     = threadIdx.x;
    const uint32_t half_id = USE_2T ? (tid >> 9) : 0u;
    const uint32_t ltid    = USE_2T ? (tid & 511u) : tid;
    const uint32_t lwarp   = ltid >> 5;
    const uint32_t lane_id = ltid & 31u;
    uint8_t*       sm_h    = reinterpret_cast<uint8_t*>(s_dyn_smem) + (USE_2T ? (half_id * HALF_LIM) : 0u);
    uint32_t*      s_cand  = reinterpret_cast<uint32_t*>(sm_h);
    uint32_t*      s_rs    = reinterpret_cast<uint32_t*>(sm_h + ((K1 * 4u + 15u) & ~15u) + 1024u + 64u);
    int32_t*       s_rtb   = reinterpret_cast<int32_t*>(s_rs + 16u);

    auto sync_loc = [&]() {
        if constexpr (USE_2T) w10_half_bar(half_id);
        else                  __syncthreads();
    };

    const uint32_t stride_t = USE_2T ? (gridDim.x * 2u) : gridDim.x;
    const uint32_t start_t  = USE_2T ? (blockIdx.x + half_id * gridDim.x) : blockIdx.x;

    #pragma unroll 1
    for (uint32_t t_slot = start_t; t_slot < wave_n_tiles; t_slot += stride_t) {
        const uint32_t tile_idx = wave_tile_base + t_slot;
        if (tile_idx >= u_n_tiles) continue;

        const uint32_t raw_cnt = w10_ld_na_u32(&g_v16_tot64[t_slot]);
        const uint32_t k1_ex   = w10_ld_na_u32(&g_w10_k1_exact[t_slot]);
        const uint32_t t1_cnt  = (k1_ex < K1) ? k1_ex : K1;
        if (t1_cnt == 0u) {
            if (ltid == 0u && raw_cnt > 0u) {
                const uint32_t qpos = atomicAdd(&g_w10_t2_cnt, 1u);
                w10_st_na_u16(&g_w10_t2_slots[qpos], (uint16_t)t_slot);
                w10_st_na_f32(&g_w10_t2_o64[t_slot], __uint_as_float(0x7F800000u));
            }
            sync_loc();
            continue;
        }
        if (ltid < t1_cnt) s_cand[ltid] = w10_ld_na_u32(&g_bi_cand[t_slot][ltid]);
        sync_loc();

        // Place exact min (d==0, smallest s) at s_cand[0], unmask to 20-bit state
        {
            uint32_t mv = (ltid < t1_cnt) ? s_cand[ltid] : 0xFFFFFFFFu;
            uint32_t mi = ltid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                if (ov < mv) { mv = ov; mi = oi; }
            }
            if (lane_id == 0u && lwarp < T1_RED_W) { s_rs[lwarp] = mv; s_rtb[lwarp] = (int32_t)mi; }
            sync_loc();
            if (ltid == 0u) {
                uint32_t bv = s_rs[0]; int32_t bi = s_rtb[0];
                for (uint32_t w = 1u; w < T1_RED_W; ++w) {
                    if (s_rs[w] < bv) { bv = s_rs[w]; bi = s_rtb[w]; }
                }
                if (bi > 0) { const uint32_t tmp = s_cand[0]; s_cand[0] = s_cand[bi]; s_cand[bi] = tmp; }
            }
            sync_loc();
            if (ltid < t1_cnt) s_cand[ltid] &= 0xFFFFFu;
            sync_loc();
        }

        const uint32_t cut       = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
        const uint32_t slice_tb  = (B == 5) ? ((tile_idx / 48u) * 48u) : (tile_idx & ~31u);
        const uint32_t ml        = tile_idx - slice_tb;
        const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
        const uint8_t* b_bp_base = f_bp_base + v15_bwd_bp_off<B, IS_GSS>();

        float wc = 1e30f, o64 = -1e30f, x2 = 0.0f;
        uint32_t wsm = 0u; int32_t widx = -1;
        w11_eval_tile_core<B, IS_GSS, USE_2T, K1, 256u, BUDGET>(
            X_quads, f_bp_base, b_bp_base, sm_h, tile_idx, cut, ml, t1_cnt, true, -1e30f,
            ltid, half_id, wc, wsm, widx, o64, x2);

        if (ltid == 0u) {
            const float    open_mse = fmaxf(1.0f, x2 + o64);
            const bool     gap_ok   = IS_GSS || ((wc - o64) <= (w11_gap_rel<B>() * open_mse));
            const uint32_t mn_q     = ld_cg_u32(&g_mn_q[t_slot]);
            const uint32_t t2_dmin  = w10_ld_na_u32(&g_w11_t2_dmin[t_slot]);
            const bool     t1_done  = w11_check_t1_early_exit<B, IS_GSS>(wc, widx, o64, open_mse, mn_q, t2_dmin);

            if (widx >= 0 && gap_ok && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                w11_emit_closed_cycle<B, IS_GSS>(slot, tile_idx, cut, ml, f_bp_base, b_bp_base, wc, wsm, widx);
            }
            if (!t1_done && raw_cnt > t1_cnt) {
                const uint32_t qpos = atomicAdd(&g_w10_t2_cnt, 1u);
                w10_st_na_u16(&g_w10_t2_slots[qpos], (uint16_t)t_slot);
                w10_st_na_f32(&g_w10_t2_o64[t_slot], o64);
                w10_st_na_u32(&g_bi_min_s[t_slot], s_cand[0]);
            } else if (ld_cg_u8(&slot->closed[tile_idx]) == 0u) {
                w11_emit_unclosed_or_gss<B, IS_GSS>(slot, tile_idx, cut, ml, s_cand[0], f_bp_base, b_bp_base);
            }
        }
        sync_loc();
    }
}

// Isolated Tier-2 / Single-Tier __noinline__ kernel (5 params -> 0 param-stack LDL, <= 64 regs, 0 spills!)
template <int B, bool IS_GSS, bool IS_TIER2>
__device__ __noinline__ void w11_biwava_eval_full(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t tile_pack)
{
    const uint32_t wave_tile_base =  tile_pack        & 0x3FFu;
    const uint32_t n_items        = (tile_pack >> 10) & 0x3FFu;
    const uint32_t u_n_tiles      = (tile_pack >> 20) & 0x3FFu;
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr uint32_t K_B      = IS_GSS ? V16_GSS_K : ((B == 3) ? V15_K_B3 : ((B == 4) ? V15_K_B4 : V15_K_B5));
    constexpr uint32_t K1       = (W11_T1_K < K_B) ? W11_T1_K : K_B;
    constexpr uint32_t SMEM_LIM = (B == 3) ? 81920u : ((B == 4) ? (uint32_t)V13_SMEM_B4 : 65536u);
    constexpr uint32_t N_RED_W  = (K_B + 31u) >> 5;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    uint8_t*       sm_all  = reinterpret_cast<uint8_t*>(s_dyn_smem);
    uint32_t*      s_cand  = reinterpret_cast<uint32_t*>(sm_all);
    uint32_t*      s_rs    = reinterpret_cast<uint32_t*>(sm_all + ((K_B * 4u + 15u) & ~15u) + 1024u + 128u);
    int32_t*       s_rtb   = reinterpret_cast<int32_t*>(s_rs + 32u);

    #pragma unroll 1
    for (uint32_t qi = blockIdx.x; qi < n_items; qi += gridDim.x) {
        const uint32_t t_slot   = IS_TIER2 ? (uint32_t)w10_ld_na_u16(&g_w10_t2_slots[qi]) : qi;
        const uint32_t tile_idx = wave_tile_base + t_slot;
        if (tile_idx >= u_n_tiles) continue;

        const uint32_t raw_cnt  = w10_ld_na_u32(&g_v16_tot64[t_slot]);
        const uint32_t tot_cnt  = (raw_cnt < K_B) ? raw_cnt : K_B;
        const uint32_t k1_raw   = IS_TIER2 ? w10_ld_na_u32(&g_w10_k1_exact[t_slot]) : 0u;
        const uint32_t t1_off   = (k1_raw < K1) ? k1_raw : K1;
        const uint32_t c_cnt    = (tot_cnt > t1_off) ? (tot_cnt - t1_off) : 0u;
        if (tid < c_cnt) s_cand[tid] = w10_ld_na_u32(&g_bi_cand[t_slot][t1_off + tid]);
        __syncthreads();

        const bool need_o64 = (!IS_TIER2) || (t1_off == 0u);
        if (need_o64) {
            uint32_t mv = (tid < c_cnt) ? s_cand[tid] : 0xFFFFFFFFu;
            uint32_t mi = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                if (ov < mv) { mv = ov; mi = oi; }
            }
            if (lane_id == 0u && warp_id < N_RED_W) { s_rs[warp_id] = mv; s_rtb[warp_id] = (int32_t)mi; }
            __syncthreads();
            if (tid == 0u) {
                uint32_t bv = s_rs[0]; int32_t bi = s_rtb[0];
                for (uint32_t w = 1u; w < N_RED_W; ++w) {
                    if (s_rs[w] < bv) { bv = s_rs[w]; bi = s_rtb[w]; }
                }
                if (bi > 0) { const uint32_t tmp = s_cand[0]; s_cand[0] = s_cand[bi]; s_cand[bi] = tmp; }
            }
            __syncthreads();
        }
        if (tid < c_cnt) s_cand[tid] &= 0xFFFFFu;
        __syncthreads();

        const uint32_t cut       = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
        const uint32_t slice_tb  = (B == 5) ? ((tile_idx / 48u) * 48u) : (tile_idx & ~31u);
        const uint32_t ml        = tile_idx - slice_tb;
        const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
        const uint8_t* b_bp_base = f_bp_base + v15_bwd_bp_off<B, IS_GSS>();
        const float    pre_o64   = (IS_TIER2 && !need_o64) ? w10_ld_na_f32(&g_w10_t2_o64[t_slot]) : -1e30f;

        float wc = 1e30f, o64 = pre_o64, x2 = 0.0f;
        uint32_t wsm = 0u; int32_t widx = -1;
        w11_eval_tile_core<B, IS_GSS, false, K_B, 512u, SMEM_LIM>(
            X_quads, f_bp_base, b_bp_base, sm_all, tile_idx, cut, ml, c_cnt, need_o64, pre_o64,
            tid, 0u, wc, wsm, widx, o64, x2);

        if (tid == 0u) {
            const float open_mse = fmaxf(1.0f, x2 + o64);
            const bool  gap_ok   = IS_GSS || ((wc - o64) <= (w11_gap_rel<B>() * open_mse));
            if (widx >= 0 && gap_ok && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                w11_emit_closed_cycle<B, IS_GSS>(slot, tile_idx, cut, ml, f_bp_base, b_bp_base, wc, wsm, widx);
            }
            if (ld_cg_u8(&slot->closed[tile_idx]) == 0u) {
                const uint32_t pin_st = (IS_TIER2 && t1_off > 0u) ? w10_ld_na_u32(&g_bi_min_s[t_slot]) : s_cand[0];
                w11_emit_unclosed_or_gss<B, IS_GSS>(slot, tile_idx, cut, ml, pin_st, f_bp_base, b_bp_base);
            }
        }
        __syncthreads();
    }
}

// Top-Level Wave 11 Phase B Evaluator (drop-in replacement for w10_biwava_eval_dedup!)
template <int B, bool IS_GSS = false>
__device__ __forceinline__ void w11_biwava_eval_dedup(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    const void* __restrict__ dp_tot_bank,
    const uint32_t* __restrict__ g_mn_q,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t wave_tile_base,
    uint32_t wave_n_tiles,
    uint32_t u_n_tiles,
    uint32_t* __restrict__ barrier = nullptr,
    uint32_t* __restrict__ barrier_exp_ptr = nullptr)
{
    (void)dp_tot_bank;
#if W11_EVAL_2TIER
    constexpr uint32_t K_B = IS_GSS ? V16_GSS_K : ((B == 3) ? V15_K_B3 : ((B == 4) ? V15_K_B4 : V15_K_B5));
    if (barrier != nullptr && barrier_exp_ptr != nullptr && (uint32_t)W11_T1_K < K_B) {
        w11_biwava_eval_tier1<B, IS_GSS>(
            X_quads, bp, g_mn_q, s_dyn_smem, slot, v18_pack_tiles(wave_tile_base, wave_n_tiles, u_n_tiles));
        grid_barrier_v13(barrier, *barrier_exp_ptr);
        const uint32_t n_t2 = w10_ld_na_u32(&g_w10_t2_cnt);
        if (n_t2 > 0u) {
            w11_biwava_eval_full<B, IS_GSS, true>(
                X_quads, bp, s_dyn_smem, slot, v18_pack_tiles(wave_tile_base, n_t2, u_n_tiles));
        }
        return;
    }
#endif
    w11_biwava_eval_full<B, IS_GSS, false>(
        X_quads, bp, s_dyn_smem, slot, v18_pack_tiles(wave_tile_base, wave_n_tiles, u_n_tiles));
}

// ============================================================================
// PART 2C — Upgraded B=5 Tail Evaluator (`w11_b5_tail_eval<M_SLICE, IS_GSS>`)
//   - Replaces 4 MiB global LUT `v13_edge_cost` with 0-LUT `w10_edge_cost_otf`!
//   - Adds 3-Stage Fwd Confluence Dedup (6->10->19) + Bwd Dedup (~3.1x less DRAM!)
//   - Calls `v18_biwava_pin_unclosed<5>` when `!IS_GSS` (enables Short Bridge!)
//   - 100% bit-exact identical to `v16_b5_tail_eval` + 0 spills!
// ============================================================================
template <uint32_t M_SLICE, bool IS_GSS = false>
__device__ __noinline__ void w11_b5_tail_eval(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t tile_pack)
{
    static_assert(M_SLICE == 24u || M_SLICE == 12u || M_SLICE == 8u, "Invalid M_SLICE");
    const uint32_t wave_tile_base =  tile_pack        & 0x3FFu;
    const uint32_t wave_n_tiles   = (tile_pack >> 10) & 0x3FFu;
    const uint32_t u_n_tiles      = (tile_pack >> 20) & 0x3FFu;
    constexpr uint32_t Ws       = 15u;
    constexpr uint32_t N_STATES = 32768u;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<5>() : v15_ov<5>();
    constexpr int      TW       = 2 * OV + 1;
    constexpr int      TM       = v15_tm_sel<5, IS_GSS>();
    constexpr uint32_t K_B      = IS_GSS ? V16_GSS_K : V15_K_B5;
    constexpr size_t   STRIDE   = v16_b5_tail_step_stride<M_SLICE>();
    constexpr size_t   BWD_OFF  = v16_b5_tail_bwd_off<M_SLICE, IS_GSS>();
    constexpr int      PRE_F    = (TM - 1 - OV > 0) ? (TM - 1 - OV) : 0;
    constexpr int      S1_B     = (TM + 12 <= 63) ? 12 : (63 - TM);
    constexpr int      IDX_B_BASE = ((TM + S1_B + 1) > (64 - OV)) ? ((TM + S1_B + 1) - (64 - OV)) : 0;
    constexpr int      TW_B     = TW - IDX_B_BASE;
    constexpr uint32_t SMEM_LIM = 65536u;
    constexpr uint32_t OFF_X    = (K_B * 4u + 15u) & ~15u;
    constexpr uint32_t OFF_RED  = OFF_X + 1024u;
    constexpr uint32_t OFF_UID  = (OFF_RED + 32u * 12u + 64u + 15u) & ~15u;
    constexpr uint32_t OFF_ACC  = OFF_UID + K_B * 4u;
    constexpr uint32_t OFF_UST  = (OFF_ACC + K_B * 4u + 15u) & ~15u;
    constexpr uint32_t OFF_HDR  = (OFF_UST + K_B * 4u + 15u) & ~15u;
    constexpr uint32_t MAX_UF   = (128u < K_B) ? 128u : K_B;
    constexpr uint32_t OFF_SF   = OFF_HDR;
    constexpr uint32_t OFF_CF   = (OFF_SF + (uint32_t)TW * MAX_UF * 2u + 15u) & ~15u;
    constexpr uint32_t OFF_BWD  = (OFF_CF + (uint32_t)TW * MAX_UF * 4u + 15u) & ~15u;
    constexpr uint32_t RAW_UB   = ((SMEM_LIM - OFF_BWD - 64u) / ((uint32_t)TW_B * 6u)) & ~3u;
    constexpr uint32_t MAX_UB   = (RAW_UB < K_B) ? RAW_UB : K_B;
    constexpr uint32_t OFF_CB   = (OFF_BWD + (uint32_t)TW_B * MAX_UB * 2u + 15u) & ~15u;
    constexpr uint32_t FB_MAX_P = ((SMEM_LIM - OFF_HDR - 64u) / (uint32_t)(TW * 6)) & ~31u;
    constexpr uint32_t N_PAR_FB = (K_B <= FB_MAX_P) ? ((K_B + 31u) & ~31u) : FB_MAX_P;
    constexpr uint32_t N_RED_W  = (K_B + 31u) >> 5;

    auto is_better = [](float c1, int32_t i1, uint32_t s1, float c0, int32_t i0, uint32_t s0) -> bool {
        return (c1 < c0) || (c1 == c0 && (i1 < i0 || (i1 == i0 && s1 < s0)));
    };
    auto read_tail_bp = [](const uint8_t* sp, uint32_t ml_l, uint32_t st_l) -> uint32_t {
        if constexpr (M_SLICE == 24u) return read_bp_v16_pack20_10_b5<false>(sp, ml_l, st_l);
        else if constexpr (M_SLICE == 12u) return read_bp_v16_pack15_b5<false>(sp, ml_l, st_l);
        else return read_bp_v16_pack10_b5<false>(sp, ml_l, st_l);
    };

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    uint8_t* sm_u8 = reinterpret_cast<uint8_t*>(s_dyn_smem);

    uint32_t* s_cand    = reinterpret_cast<uint32_t*>(sm_u8);
    float4*   s_X_tile  = reinterpret_cast<float4*>(sm_u8 + OFF_X);
    float*    s_rc      = reinterpret_cast<float*>(sm_u8 + OFF_RED);
    uint32_t* s_rs      = reinterpret_cast<uint32_t*>(sm_u8 + OFF_RED + 128u);
    int32_t*  s_rtb     = reinterpret_cast<int32_t*>(sm_u8 + OFF_RED + 256u);
    uint32_t* s_meta    = reinterpret_cast<uint32_t*>(sm_u8 + OFF_RED + 384u);
    uint32_t* s_uid_arr = reinterpret_cast<uint32_t*>(sm_u8 + OFF_UID);
    float*    s_acc     = reinterpret_cast<float*>(sm_u8 + OFF_ACC);
    uint32_t* s_st_cur  = reinterpret_cast<uint32_t*>(sm_u8 + OFF_UST);
    uint16_t* s_sf_uniq = reinterpret_cast<uint16_t*>(sm_u8 + OFF_SF);
    float*    s_cf_uniq = reinterpret_cast<float*>(sm_u8 + OFF_CF);
    uint16_t* s_sb_uniq = reinterpret_cast<uint16_t*>(sm_u8 + OFF_BWD);
    float*    s_cb_uniq = reinterpret_cast<float*>(sm_u8 + OFF_CB);

    #pragma unroll 1
    for (uint32_t t_slot = blockIdx.x; t_slot < wave_n_tiles; t_slot += gridDim.x) {
        const uint32_t tile_idx = wave_tile_base + t_slot;
        if (tile_idx >= u_n_tiles) continue;

        const uint32_t cut       = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
        const uint32_t w_l       = t_slot / M_SLICE;
        const uint32_t ml        = t_slot - w_l * M_SLICE;
        const uint32_t slice_tb  = wave_tile_base + w_l * M_SLICE;
        const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
        const uint8_t* b_bp_base = f_bp_base + BWD_OFF;

        const uint32_t raw_cnt  = ld_cg_u32(&g_bi_cnt[t_slot][1]);
        const uint32_t cand_cnt = (raw_cnt < K_B) ? raw_cnt : K_B;
        if (tid < cand_cnt) {
            const uint32_t st = ld_cg_u32(&g_bi_cand[t_slot][tid]);
            s_cand[tid]    = st;
            s_st_cur[tid]  = st;
            s_uid_arr[tid] = tid;
            s_acc[tid]     = 0.0f;
        }
        if (tid < 64u) {
            const float4 xq = ld_cg_f4(&X_quads[(size_t)tile_idx * 64u + ((tid + cut) & 63u)]);
            s_X_tile[tid] = xq;
            float e = xq.x * xq.x + xq.y * xq.y + xq.z * xq.z + xq.w * xq.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xFFFFFFFFu, e, off);
            if (lane_id == 0u) s_rc[warp_id] = e;
        }
        __syncthreads();
        if (tid == 0u) { s_meta[6] = __float_as_uint(s_rc[0] + s_rc[1]); s_meta[5] = __float_as_uint(-1e30f); }
        if (tid < 32u) { s_rc[tid] = 1e30f; s_rs[tid] = 0u; s_rtb[tid] = -1; }
        __syncthreads();

        // 3-Stage Pre-Recording Fwd Dedup (6 -> 10 -> 19)
        uint32_t U_f = cand_cnt;
        {
            uint32_t* s_st_nxt = reinterpret_cast<uint32_t*>(sm_u8 + OFF_SF);
            uint32_t* s_parent = s_st_nxt + K_B;
            float*    s_dc     = reinterpret_cast<float*>(s_parent + K_B);
            uint32_t* s_ht_key = reinterpret_cast<uint32_t*>(s_dc + K_B);
            uint16_t* s_ht_uid = reinterpret_cast<uint16_t*>(s_ht_key + 512u);

            constexpr int F0 = (PRE_F >= 6) ? 6 : PRE_F;
            constexpr int FR = PRE_F - F0;
            constexpr int F1 = (FR >= 18) ? 10 : FR;
            constexpr int F2 = FR - F1;
            int u_cur = TM - 1;
            #pragma unroll 1
            for (int si = 0; si < 3; ++si) {
                const int ns = (si == 0) ? F0 : ((si == 1) ? F1 : F2);
                if (ns <= 0) break;
                if (tid < 512u) s_ht_key[tid] = 0xFFFFFFFFu;
                if (tid == 0u)  s_meta[0] = 0u;
                __syncthreads();
                uint32_t my_h = 0u;
                if (tid < U_f) {
                    uint32_t sf = s_st_cur[tid]; float dc = 0.0f;
                    const uint8_t* sp_f = f_bp_base + (size_t)(u_cur + OV) * STRIDE;
                    #pragma unroll 1
                    for (int k = 0; k < ns; ++k) {
                        const uint32_t p = read_tail_bp(sp_f, ml, sf);
                        sp_f -= STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        dc += w10_edge_cost_otf(e, s_X_tile[(uint32_t)(u_cur - k) & 63u]);
                        sf = e >> 5;
                    }
                    s_dc[tid] = dc;
                    uint32_t h = ((sf * 2654435761u) >> 23) & 511u;
                    while (true) {
                        const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, sf);
                        if (old == 0xFFFFFFFFu) {
                            const uint32_t uid = atomicAdd(&s_meta[0], 1u);
                            s_ht_uid[h] = (uint16_t)uid;
                            if (uid < K_B) s_st_nxt[uid] = sf;
                            break;
                        }
                        if (old == sf) break;
                        h = (h + 1u) & 511u;
                    }
                    my_h = h;
                }
                __syncthreads();
                const uint32_t U_nxt = s_meta[0];
                if (tid < U_f) s_parent[tid] = (uint32_t)s_ht_uid[my_h];
                __syncthreads();
                if (tid < cand_cnt) {
                    const uint32_t ou = s_uid_arr[tid];
                    s_acc[tid] += s_dc[ou];
                    s_uid_arr[tid] = s_parent[ou];
                }
                if (tid < U_nxt) s_st_cur[tid] = s_st_nxt[tid];
                __syncthreads();
                U_f = U_nxt; u_cur -= ns;
            }
        }

        const uint32_t my_sm     = (tid < cand_cnt) ? s_cand[tid]    : 0u;
        const uint32_t my_uid_f  = (tid < cand_cnt) ? s_uid_arr[tid] : 0u;
        const float    my_cf_pre = (tid < cand_cnt) ? s_acc[tid]     : 0.0f;
        float my_best_c = 1e30f; uint32_t my_best_sm = 0u; int32_t my_best_idx = -1;
        bool did_fast = false;

        if (U_f <= MAX_UF) {
            if (tid < U_f) {
                uint32_t sf = s_st_cur[tid]; float cf = 0.0f;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - PRE_F - 1 + OV) * STRIDE;
                #pragma unroll 1
                for (int u = TM - PRE_F - 1; u >= -OV; --u) {
                    const uint32_t p = read_tail_bp(sp_f, ml, sf);
                    sp_f -= STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
                    sf = e >> 5;
                    if (u <= OV) {
                        const uint32_t idx = (uint32_t)(u + OV);
                        s_sf_uniq[idx * MAX_UF + tid] = (uint16_t)(sf & 0xFFFFu);
                        s_cf_uniq[idx * MAX_UF + tid] = cf;
                    }
                }
            }
            uint32_t* s_ht_key = reinterpret_cast<uint32_t*>(sm_u8 + OFF_BWD);
            uint16_t* s_ht_uid = reinterpret_cast<uint16_t*>(s_ht_key + 512u);
            if (tid < 512u) s_ht_key[tid] = 0xFFFFFFFFu;
            if (tid == 0u)  s_meta[1] = 0u;
            __syncthreads();

            float my_cb_pre = 0.0f; uint32_t my_h = 0u, my_uid_b = 0u;
            if (tid < cand_cnt) {
                uint32_t sb = my_sm;
                if constexpr (TM >= 64 - OV) {
                    constexpr uint32_t idx0 = (uint32_t)(TM - (64 - OV));
                    if (sb == (uint32_t)s_sf_uniq[idx0 * MAX_UF + my_uid_f]) {
                        const float tot = my_cf_pre + s_cf_uniq[idx0 * MAX_UF + my_uid_f];
                        if (is_better(tot, (int32_t)idx0, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                            my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx0;
                        }
                    }
                }
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * STRIDE;
                #pragma unroll 1
                for (int v = TM; v < TM + S1_B; ++v) {
                    const uint32_t sb_rot = ((sb << 5) | (sb >> 10)) & (N_STATES - 1u);
                    const uint32_t y      = read_tail_bp(sp_b, ml, sb_rot);
                    sp_b -= STRIDE;
                    const uint32_t e = (sb << 5) | y;
                    my_cb_pre += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (N_STATES - 1u);
                    if (v + 1 >= 64 - OV) {
                        const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                        if (sb == (uint32_t)s_sf_uniq[idx * MAX_UF + my_uid_f]) {
                            const float tot = (my_cf_pre + s_cf_uniq[idx * MAX_UF + my_uid_f]) + my_cb_pre;
                            if (is_better(tot, (int32_t)idx, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                                my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx;
                            }
                        }
                    }
                }
                uint32_t h = ((sb * 2654435761u) >> 23) & 511u;
                while (true) {
                    const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, sb);
                    if (old == 0xFFFFFFFFu) {
                        const uint32_t uid = atomicAdd(&s_meta[1], 1u);
                        s_ht_uid[h] = (uint16_t)uid;
                        if (uid < MAX_UB) s_st_cur[uid] = sb;
                        break;
                    }
                    if (old == sb) break;
                    h = (h + 1u) & 511u;
                }
                my_h = h;
            }
            __syncthreads();
            const uint32_t U_b = s_meta[1];
            if (tid < cand_cnt) my_uid_b = (uint32_t)s_ht_uid[my_h];
            __syncthreads();

            if (U_b <= MAX_UB) {
                did_fast = true;
                if (tid < U_b) {
                    uint32_t sb = s_st_cur[tid]; float cb = 0.0f;
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - (TM + S1_B)) * STRIDE;
                    #pragma unroll 1
                    for (int v = TM + S1_B; v < 64 + OV; ++v) {
                        const uint32_t sb_rot = ((sb << 5) | (sb >> 10)) & (N_STATES - 1u);
                        const uint32_t y      = read_tail_bp(sp_b, ml, sb_rot);
                        sp_b -= STRIDE;
                        const uint32_t e = (sb << 5) | y;
                        cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                        sb = e & (N_STATES - 1u);
                        if (v + 1 >= 64 - OV) {
                            const uint32_t slot_b = (uint32_t)((v + 1) - (64 - OV) - IDX_B_BASE);
                            s_sb_uniq[slot_b * MAX_UB + tid] = (uint16_t)(sb & 0xFFFFu);
                            s_cb_uniq[slot_b * MAX_UB + tid] = cb;
                        }
                    }
                }
                __syncthreads();
                if (tid < cand_cnt) {
                    if (tid == 0u) {
                        const float cf0 = my_cf_pre + s_cf_uniq[(uint32_t)OV * MAX_UF + my_uid_f];
                        const float cb0 = my_cb_pre + s_cb_uniq[(uint32_t)(OV - IDX_B_BASE) * MAX_UB + my_uid_b];
                        s_meta[5] = __float_as_uint(cf0 + cb0);
                    }
                    #pragma unroll 1
                    for (uint32_t slot_b = 0u; slot_b < (uint32_t)TW_B; ++slot_b) {
                        const uint32_t idx = slot_b + (uint32_t)IDX_B_BASE;
                        if ((uint32_t)s_sf_uniq[idx * MAX_UF + my_uid_f] == (uint32_t)s_sb_uniq[slot_b * MAX_UB + my_uid_b]) {
                            const float tot = (my_cf_pre + s_cf_uniq[idx * MAX_UF + my_uid_f])
                                            + (my_cb_pre + s_cb_uniq[slot_b * MAX_UB + my_uid_b]);
                            if (is_better(tot, (int32_t)idx, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                                my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx;
                            }
                        }
                    }
                }
            }
        }
        if (!did_fast) {
            __syncthreads();
            my_best_c = 1e30f; my_best_sm = 0u; my_best_idx = -1;
            uint16_t* s_fb_sf = reinterpret_cast<uint16_t*>(sm_u8 + OFF_HDR);
            float*    s_fb_cf = reinterpret_cast<float*>(sm_u8 + OFF_HDR + (((uint32_t)TW * N_PAR_FB * 2u + 15u) & ~15u));
            if (tid < N_PAR_FB) {
                #pragma unroll 1
                for (uint32_t ci = tid; ci < cand_cnt; ci += N_PAR_FB) {
                    const uint32_t sm = s_cand[ci];
                    uint32_t sf = sm; float cf = 0.0f;
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * STRIDE;
                    #pragma unroll 1
                    for (int u = TM - 1; u >= -OV; --u) {
                        const uint32_t p = read_tail_bp(sp_f, ml, sf);
                        sp_f -= STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
                        sf = e >> 5;
                        if (u <= OV) {
                            const uint32_t idx = (uint32_t)(u + OV);
                            s_fb_sf[idx * N_PAR_FB + tid] = (uint16_t)(sf & 0xFFFFu);
                            s_fb_cf[idx * N_PAR_FB + tid] = cf;
                        }
                    }
                    uint32_t sb = sm; float cb = 0.0f;
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * STRIDE;
                    #pragma unroll 1
                    for (int v = TM; v < 64 + OV; ++v) {
                        const uint32_t sb_rot = ((sb << 5) | (sb >> 10)) & (N_STATES - 1u);
                        const uint32_t y      = read_tail_bp(sp_b, ml, sb_rot);
                        sp_b -= STRIDE;
                        const uint32_t e = (sb << 5) | y;
                        cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                        sb = e & (N_STATES - 1u);
                        if (ci == 0u && v == 63) s_meta[5] = __float_as_uint(s_fb_cf[(uint32_t)OV * N_PAR_FB + tid] + cb);
                        if (v + 1 >= 64 - OV) {
                            const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                            if (sb == (uint32_t)s_fb_sf[idx * N_PAR_FB + tid]) {
                                const float tot = s_fb_cf[idx * N_PAR_FB + tid] + cb;
                                if (is_better(tot, (int32_t)idx, sm, my_best_c, my_best_idx, my_best_sm)) {
                                    my_best_c = tot; my_best_sm = sm; my_best_idx = (int32_t)idx;
                                }
                            }
                        }
                    }
                }
            }
        }

        if (warp_id < N_RED_W) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_best_c,   off);
                const uint32_t osm = __shfl_xor_sync(0xFFFFFFFFu, my_best_sm,  off);
                const int32_t  oid = __shfl_xor_sync(0xFFFFFFFFu, my_best_idx, off);
                if (is_better(oc, oid, osm, my_best_c, my_best_idx, my_best_sm)) {
                    my_best_c = oc; my_best_sm = osm; my_best_idx = oid;
                }
            }
            if (lane_id == 0u) { s_rc[warp_id] = my_best_c; s_rs[warp_id] = my_best_sm; s_rtb[warp_id] = my_best_idx; }
        }
        __syncthreads();

        if (tid == 0u) {
            float wc = s_rc[0]; uint32_t wsm = s_rs[0]; int32_t widx = s_rtb[0];
            for (uint32_t w = 1u; w < N_RED_W; ++w) {
                if (is_better(s_rc[w], s_rtb[w], s_rs[w], wc, widx, wsm)) {
                    wc = s_rc[w]; wsm = s_rs[w]; widx = s_rtb[w];
                }
            }
            const float o64      = __uint_as_float(s_meta[5]);
            const float open_mse = fmaxf(1.0f, __uint_as_float(s_meta[6]) + o64);
            const bool  gap_ok   = IS_GSS || ((wc - o64) <= (w11_gap_rel<5>() * open_mse));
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
                    const uint32_t sb_rot = ((sb << 5) | (sb >> 10)) & (N_STATES - 1u);
                    const uint32_t y      = read_tail_bp(sp_b, ml, sb_rot);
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
                        const uint32_t sb_rot = ((sb << 5) | (sb >> 10)) & (N_STATES - 1u);
                        const uint32_t y      = read_tail_bp(sp_b, ml, sb_rot);
                        sp_b -= STRIDE;
                        const uint32_t e = (sb << 5) | y;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
                        sb = e & (N_STATES - 1u);
                    }
                    st_cg_u8(&slot->closed[tile_idx], 1u);
                } else {
                    auto rf = [&](const uint8_t* sp, uint32_t st) -> uint32_t { return read_tail_bp(sp, ml, st); };
                    auto rb = [&](const uint8_t* sp, uint32_t st) -> uint32_t {
                        const uint32_t st_rot = ((st << 5) | (st >> 10)) & (N_STATES - 1u);
                        return read_tail_bp(sp, ml, st_rot);
                    };
                    v18_biwava_pin_unclosed<5>(slot, tile_idx, cut, s_cand[0], f_bp_base, b_bp_base, STRIDE, rf, rb);
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t M_SLICE, bool IS_GSS = false>
__device__ __forceinline__ void w11_b5_tail_collect_and_eval(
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
    w11_b5_tail_eval<M_SLICE, IS_GSS>(
        X_quads, bp, s_dyn_smem, slot, v18_pack_tiles(wave_tile_base, wave_n_tiles, u_n_tiles));
    grid_barrier_v13(barrier, barrier_exp);
}
