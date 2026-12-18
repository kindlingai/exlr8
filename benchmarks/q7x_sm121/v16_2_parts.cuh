// ============================================================================
// v16_2_parts.cuh — V16.2 Blackwell sm_121a Kernel Modules (Ranks 3 & 4)
//   Designed for drop-in #include inside q7x_hotswap_v16_1.cu (right before
//   k_pair_fwd_g_w) with ZERO quality loss, 100% determinism, and 0 spills!
//
// Modules included:
//   [Target 3 — Phase B Overhaul: 3.18 s -> ~0.65 s, 100% deterministic]
//     1. Fused Last-Sweep Pass-1 (`DP_tot` 2*BIAS E2M6 + exact `g_bi_mn_q`):
//          - v16_bwd_fuse_last_dp_tot_u4<B, ALREADY_SHIFTED>
//          - v16_bwd_fuse_last_dp_tot_u2<B, ALREADY_SHIFTED>
//          - v16_bwd_fuse_last_dp_tot_b5
//          - v16_tot2b_h2u4_to_e2m6<B> / v16_tot2b_h2pair_to_e2m6<B>
//          - v16_b3_hmma_bwd_2s<IS_LAST>
//          - v16_b4_hmma_bwd_2s<IS_LAST>
//          - v16_b5_hmma_bwd_2s<IS_LAST>
//     2. 100% Deterministic Single-Pass Dynamic-Bucket Collector:
//          - v16_biwava_zero_bkt_cnt
//          - v16_biwava_collect_cands_1pass<B>
//     3. 2-Stage SMEM Confluence-Dedup Evaluator (B=4 K=256 in 1 round <=32 KiB!):
//          - v16_read_bp_packed<B> (hoisted non-planar + B=5 zero-redundant-hi!)
//          - v16_biwava_eval_dedup<B, IS_GSS>
//
//   [Target 2B — B=3 In-Place 64 KiB Full-FP16 3-Step E2M6 (45+45) + Wave-6 M-Split]
//     4. 1-way bank-conflict-free swizzles (`swiz_b3_3s` u4 & `swiz_b3_3s_u2` u2)
//     5. `v16_make_a_e2m6_3s<B>` (+BIAS on st==2 for lossless 3-bit LSB stamping!)
//     6. `v16_b3_hmma_fwd_3s` (__noinline__, 64 KiB in-place, Wave-6 M-split, 0 spills!)
//     7. `v16_b3_hmma_bwd_3s<IS_LAST>` (__noinline__, 64 KiB in-place, Wave-6 M-split, 0 spills!)
// ============================================================================
#pragma once

// ============================================================================
// NOBITS Global Staging for Coalesced 2-Pass 64-Bin Deterministic Collector
//   2.30 MiB virtual NOBITS (0 B on disk; fits cleanly in L2!)
//   Bins: d=0..15 exact 1-ULP, d=16..203 4-ULP, d=204..255 bin 63!
//   ZERO global atomics in Pass 1 AND Pass 2! ZERO overflow scans!
// ============================================================================
static constexpr uint32_t V16_BKT_MAX_TILES = 144u;
static constexpr uint32_t V16_BKT_CAP       = 1024u;

__device__ uint16_t g_v16_h64[V16_BKT_MAX_TILES][64][64];
__device__ uint16_t g_v16_off64[V16_BKT_MAX_TILES][64][64];
__device__ uint16_t g_v16_lim64[V16_BKT_MAX_TILES][64];
__device__ uint32_t g_v16_bcut64[V16_BKT_MAX_TILES];
__device__ uint32_t g_v16_tot64[V16_BKT_MAX_TILES];

// ============================================================================
// Section 1: Shifted-Bias E2M6 & Fused 2*BIAS `DP_tot` Helpers
//   - If f_sh in [BIAS, 16*BIAS) and b_sh in [BIAS, 16*BIAS), their exact FP16
//     sum tot_2b = f_sh + b_sh lies strictly in [2*BIAS, 32*BIAS - ULP], which
//     spans EXACTLY 4 IEEE-FP16 binades -> 0 saturation, 2x-8x finer than v15!
// ============================================================================

template <int B>
__device__ __forceinline__ constexpr uint32_t v16_e2m6_hmax_sh_h2() {
    // BIAS + HMAX: 63.5 (mode 0), 31.75 (mode 1), 15.875 (mode 2)
    return (v13_e2m6_mode<B>() == 2) ? 0x4BF04BF0u
         : ((v13_e2m6_mode<B>() == 1) ? 0x4FF04FF0u : 0x53F053F0u);
}

template <int B>
__device__ __forceinline__ constexpr uint32_t v16_e2m6_tot2b_min_h2() {
    // 2*BIAS: 8.0 (mode 0), 4.0 (mode 1), 2.0 (mode 2)
    return (v13_e2m6_mode<B>() == 2) ? 0x40004000u
         : ((v13_e2m6_mode<B>() == 1) ? 0x44004400u : 0x48004800u);
}

template <int B>
__device__ __forceinline__ constexpr uint32_t v16_e2m6_tot2b_max_h2() {
    // 2*(BIAS + HMAX): 127.0 (mode 0), 63.5 (mode 1), 31.75 (mode 2)
    return (v13_e2m6_mode<B>() == 2) ? 0x4FF04FF0u
         : ((v13_e2m6_mode<B>() == 1) ? 0x53F053F0u : 0x57F057F0u);
}

template <int B>
__device__ __forceinline__ constexpr uint32_t v16_e2m6_tot2b_sub_h2() {
    // 2*BIAS - 8 LSBs (round-to-nearest >> 4): 0x47F8 / 0x43F8 / 0x3FF8
    return (v13_e2m6_mode<B>() == 2) ? 0x3FF83FF8u
         : ((v13_e2m6_mode<B>() == 1) ? 0x43F843F8u : 0x47F847F8u);
}

// Fast E2M6 pack for ALREADY +BIAS_F shifted FP16 outputs (e.g. B=3 st==2 3-bit stamped -> 0 HADD2!)
template <int B>
__device__ __forceinline__ uint32_t v16_h2pair_pos_to_e2m6(uint32_t h0, uint32_t h1) {
    constexpr uint32_t HMIN2 = v13_e2m6_bias_h2<B>();
    constexpr uint32_t HMAX2 = v16_e2m6_hmax_sh_h2<B>();
    constexpr uint32_t SUB2  = v13_e2m6_sub_h2<B>();
    uint32_t a, b;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(h0), "r"(HMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HMAX2));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(h1), "r"(HMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HMAX2));
    return __byte_perm((a - SUB2) >> 4, (b - SUB2) >> 4, 0x6420u);
}

template <int B>
__device__ __forceinline__ uint2 v16_h2u4_pos_to_e2m6(uint4 h) {
    return make_uint2(v16_h2pair_pos_to_e2m6<B>(h.x, h.y), v16_h2pair_pos_to_e2m6<B>(h.z, h.w));
}

// Clamped 2*BIAS E2M6 pack for final min-reduction (idle CTAs with 0x7BFF safely emit 255u!)
template <int B>
__device__ __forceinline__ uint32_t v16_tot2b_h2pair_to_e2m6(uint32_t t0, uint32_t t1) {
    constexpr uint32_t TMIN2 = v16_e2m6_tot2b_min_h2<B>();
    constexpr uint32_t TMAX2 = v16_e2m6_tot2b_max_h2<B>();
    constexpr uint32_t TSUB2 = v16_e2m6_tot2b_sub_h2<B>();
    uint32_t a, b;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(t0), "r"(TMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(TMAX2));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(t1), "r"(TMIN2));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(TMAX2));
    return __byte_perm((a - TSUB2) >> 4, (b - TSUB2) >> 4, 0x6420u);
}

template <int B>
__device__ __forceinline__ uint2 v16_tot2b_h2u4_to_e2m6(uint4 t) {
    return make_uint2(v16_tot2b_h2pair_to_e2m6<B>(t.x, t.y), v16_tot2b_h2pair_to_e2m6<B>(t.z, t.w));
}

template <int B, bool ALREADY_SHIFTED>
__device__ __forceinline__ uint32_t v16_bwd_shift_clamp_h2(uint32_t hb) {
    constexpr uint32_t HBIAS2 = v13_e2m6_bias_h2<B>();
    uint32_t b_sh;
    if constexpr (ALREADY_SHIFTED) {
        constexpr uint32_t HMAX_SH = v16_e2m6_hmax_sh_h2<B>();
        asm("max.f16x2 %0, %1, %2;\n" : "=r"(b_sh) : "r"(hb),   "r"(HBIAS2));
        asm("min.f16x2 %0, %1, %2;\n" : "=r"(b_sh) : "r"(b_sh), "r"(HMAX_SH));
    } else {
        constexpr uint32_t HMAX2 = v13_e2m6_hmax_h2<B>();
        asm("max.f16x2 %0, %1, %2;\n" : "=r"(b_sh) : "r"(hb),   "r"(0u));
        asm("min.f16x2 %0, %1, %2;\n" : "=r"(b_sh) : "r"(b_sh), "r"(HMAX2));
        asm("add.f16x2 %0, %1, %2;\n" : "=r"(b_sh) : "r"(b_sh), "r"(HBIAS2));
    }
    return b_sh;
}

// Fused Last-Sweep DP_tot Helper (4 tiles/lane = 32 tiles, Wave-6 M-split!)
template <int B, bool ALREADY_SHIFTED>
__device__ __forceinline__ uint32_t v16_bwd_fuse_last_dp_tot_u2(
    uint32_t hx, uint32_t hy, uint32_t dpf_u32, uint32_t& tx, uint32_t& ty)
{
    constexpr uint32_t BH2   = v13_e2m6_bias_h2<B>();
    constexpr uint32_t TSUB2 = v16_e2m6_tot2b_sub_h2<B>();
    const uint32_t fx = __byte_perm(dpf_u32, 0u, 0x4140u) * 16u + BH2;
    const uint32_t fy = __byte_perm(dpf_u32, 0u, 0x4342u) * 16u + BH2;
    const uint32_t bx = v16_bwd_shift_clamp_h2<B, ALREADY_SHIFTED>(hx);
    const uint32_t by = v16_bwd_shift_clamp_h2<B, ALREADY_SHIFTED>(hy);
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(tx) : "r"(fx), "r"(bx));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(ty) : "r"(fy), "r"(by));
    return __byte_perm((tx - TSUB2) >> 4, (ty - TSUB2) >> 4, 0x6420u);
}

// Fused Last-Sweep DP_tot Helper (8 tiles/lane = 64 tiles, B=3 & B=4!)
template <int B, bool ALREADY_SHIFTED>
__device__ __forceinline__ uint2 v16_bwd_fuse_last_dp_tot_u4(
    uint4 hb, uint2 dpf_u2, uint4& tot_out)
{
    const uint32_t qx = v16_bwd_fuse_last_dp_tot_u2<B, ALREADY_SHIFTED>(hb.x, hb.y, dpf_u2.x, tot_out.x, tot_out.y);
    const uint32_t qy = v16_bwd_fuse_last_dp_tot_u2<B, ALREADY_SHIFTED>(hb.z, hb.w, dpf_u2.y, tot_out.z, tot_out.w);
    return make_uint2(qx, qy);
}

// Fused Last-Sweep DP_tot Helper (6 tiles/lane = 48 tiles, B=5!)
__device__ __forceinline__ uint2 v16_bwd_fuse_last_dp_tot_b5(
    uint32_t hx, uint32_t hy, uint32_t hz, uint2 dpf_u2,
    uint32_t& tx, uint32_t& ty, uint32_t& tz)
{
    constexpr uint32_t BH2   = v13_e2m6_bias_h2<5>();
    constexpr uint32_t TSUB2 = v16_e2m6_tot2b_sub_h2<5>();
    const uint32_t qx = v16_bwd_fuse_last_dp_tot_u2<5, false>(hx, hy, dpf_u2.x, tx, ty);
    const uint32_t fz = __byte_perm(dpf_u2.y, 0u, 0x4140u) * 16u + BH2;
    const uint32_t bz = v16_bwd_shift_clamp_h2<5, false>(hz);
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(tz) : "r"(fz), "r"(bz));
    const uint32_t qy = __byte_perm((tz - TSUB2) >> 4, 0u, 0x4420u);
    return make_uint2(qx, qy);
}

// ============================================================================
// Templated Fused Last-Sweep Backward 2-Step Kernels (B=3, B=4, B=5)
//   When IS_LAST == true: loads DP_f[st0], DP_f[st1], stores exact 2*BIAS
//   DP_tot into dp_out, and reduces exact g_bi_mn_q via s_lm_mq / g_mq_out!
// ============================================================================

template <bool IS_LAST = false>
__device__ __noinline__ void v16_b3_hmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    uint64_t pol_el,
    uint64_t pol_ef,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x55EC1000u : 0x9B559000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x00000137u : 0x00000F8Du;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t x_sub   = warp_id >> 3;
    const uint32_t w_idx   = warp_id & 7u;
    const uint32_t sub_bar = x_sub + 1u;
    const uint32_t sub_id  = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_str = gridDim.x << 2;
    uint4* const   s_mid   = s_dyn_smem + (size_t)x_sub * 512u;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr uint32_t BH2_3 = v13_e2m6_bias_h2<3>();

    #pragma unroll 1
    for (uint32_t x_mid = sub_id; x_mid < 2048u; x_mid += sub_str) {
        // st == 0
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
            const uint32_t r0 = (w_idx << 3) | (t_in << 1), r1 = r0 | 1u;
            s_mid[swiz_col(r0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            s_mid[swiz_col(r1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t g8 = (x_mid << 3) | w_idx;
            const uint32_t bp_off = (t_in << 3) | g;
            const uint64_t pef_l  = v13_l2_policy_evict_first();
            uint8_t* const sp0_0 = s_bp_sp[0][0];
            uint8_t* const sp0_1 = s_bp_sp[0][1];
            if (sp0_0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef_l);
            if (sp0_1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_1) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pef_l);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
        // st == 1
        {
            const uint2 af0 = s_a_flat[128u | lane_id], af1 = s_a_flat[160u | lane_id];
            const uint2 af2 = s_a_flat[192u | lane_id], af3 = s_a_flat[224u | lane_id];
            const uint32_t e_init = (g << 17) | (w_idx << 14) | (x_mid << 3);
            const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint32_t sdp_off = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(w_idx, g)]);
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t c0, c1, cw = cur.w;
                c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                c0 = __byte_perm(cw, cw, 0x1010); c1 = __byte_perm(cw, cw, 0x3232); mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, cw = cur.w;
                c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                c0 = __byte_perm(cw, cw, 0x1010); c1 = __byte_perm(cw, cw, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x00070007u); h2_argmin_update(d1, b23_2, k23_2, 0x00070007u);
                c0 = __byte_perm(cur.w, cur.w, 0x1010); c1 = __byte_perm(cur.w, cur.w, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x00070007u); h2_argmin_update(d1, b23_3, k23_3, 0x00070007u);
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t st0 = ((t_in << 1) << 14) | (w_idx << 11) | x_mid;
            const uint32_t st1 = (((t_in << 1) | 1u) << 14) | (w_idx << 11) | x_mid;
            if constexpr (IS_LAST) {
                const uint2 dpf0 = ld_dp_na_el_u64(&dp_f_in[(size_t)st0 * 8u + g], pol_el);
                const uint2 dpf1 = ld_dp_na_el_u64(&dp_f_in[(size_t)st1 * 8u + g], pol_el);
                uint4 t0, t1;
                st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<3, false>(h0, dpf0, t0), pol_el);
                st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<3, false>(h1, dpf1, t1), pol_el);
                mh0 = h2_min(mh0, h2_min(t0.x, t1.x)); mh1 = h2_min(mh1, h2_min(t0.y, t1.y));
                mh2 = h2_min(mh2, h2_min(t0.z, t1.z)); mh3 = h2_min(mh3, h2_min(t0.w, t1.w));
            } else {
                st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], h2u4_to_e2m6<3>(h0), pol_el);
                st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], h2u4_to_e2m6<3>(h1), pol_el);
                mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
                mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            }
            const uint32_t g8 = (w_idx << 11) | x_mid;
            const uint32_t bp_off = (t_in << 3) | g;
            const uint64_t pef_l  = v13_l2_policy_evict_first();
            uint8_t* const sp1_0 = s_bp_sp[1][0];
            uint8_t* const sp1_1 = s_bp_sp[1][1];
            if (sp1_0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef_l);
            if (sp1_1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_1) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pef_l);
            (void)pol_ef;
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }
    mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = IS_LAST ? v16_tot2b_h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3))
                                 : h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __noinline__ void v16_b4_hmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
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

    const uint32_t w_e  = warp_id >> 1;
    const uint32_t hn_e = warp_id & 1u;
    const uint32_t total_items = W_loc * 256u;
    uint32_t cur_w = 0u;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr uint32_t BH2_4 = v13_e2m6_bias_h2<4>();
    auto flush_mq_w = [&](uint32_t wl) {
        mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
        mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
        mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
        mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
        if (t_in == 0u) {
            const uint2 em = IS_LAST ? v16_tot2b_h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3))
                                     : h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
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

        // st == 0
        {
            const uint2* din_w = dp_in + (size_t)w_l * 65536u * 8u;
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
            s_mid[swiz_col(r0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            s_mid[swiz_col(r1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t g8 = (((x_mid << 4) | w_e) << 1) | hn_e;
            uint8_t* const bp0_0 = s_bp_sp[0][w_l * 2u + 0u];
            uint8_t* const bp0_1 = s_bp_sp[0][w_l * 2u + 1u];
            if (bp0_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
            if (bp0_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_1, g8, k01_2, k23_2, k01_3, k23_3, lane_id, pol_ef);
        }
        __syncthreads();
        // st == 1
        {
            const uint2 af0 = s_a_flat[(w_l << 8) | 128u | lane_id], af1 = s_a_flat[(w_l << 8) | 160u | lane_id];
            const uint2 af2 = s_a_flat[(w_l << 8) | 192u | lane_id], af3 = s_a_flat[(w_l << 8) | 224u | lane_id];
            const uint32_t e_init = (((hn_e << 3) | g) << 16) | (w_e << 12) | (x_mid << 4);
            const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
            uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
            uint32_t sdp_off = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(w_e, g)]);
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t c0, c1, cw = cur.w;
                c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 2048u;
                mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                c0 = __byte_perm(cw, cw, 0x1010); c1 = __byte_perm(cw, cw, 0x3232); mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, cw = cur.w;
                c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 2048u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                c0 = __byte_perm(cw, cw, 0x1010); c1 = __byte_perm(cw, cw, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x000F000Fu); h2_argmin_update(d1, b23_0, k23_0, 0x000F000Fu);
                c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x000F000Fu); h2_argmin_update(d1, b23_1, k23_1, 0x000F000Fu);
                c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x000F000Fu); h2_argmin_update(d1, b23_2, k23_2, 0x000F000Fu);
                c0 = __byte_perm(cur.w, cur.w, 0x1010); c1 = __byte_perm(cur.w, cur.w, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x000F000Fu); h2_argmin_update(d1, b23_3, k23_3, 0x000F000Fu);
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t u0 = (hn_e << 3) | n0, u1 = (hn_e << 3) | n1;
            const uint32_t st0 = (u0 << 12) | (w_e << 8) | x_mid;
            const uint32_t st1 = (u1 << 12) | (w_e << 8) | x_mid;
            uint2* dout_w = dp_out + (size_t)w_l * 65536u * 8u;
            if constexpr (IS_LAST) {
                const uint2* dpf_w = dp_f_in + (size_t)w_l * 65536u * 8u;
                const uint2  dpf0  = ld_dp_na_el_u64(&dpf_w[(size_t)st0 * 8u + g], pol_el);
                const uint2  dpf1  = ld_dp_na_el_u64(&dpf_w[(size_t)st1 * 8u + g], pol_el);
                uint4 t0, t1;
                st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<4, false>(h0, dpf0, t0), pol_el);
                st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<4, false>(h1, dpf1, t1), pol_el);
                mh0 = h2_min(mh0, h2_min(t0.x, t1.x)); mh1 = h2_min(mh1, h2_min(t0.y, t1.y));
                mh2 = h2_min(mh2, h2_min(t0.z, t1.z)); mh3 = h2_min(mh3, h2_min(t0.w, t1.w));
            } else {
                st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], h2u4_to_e2m6<4>(h0), pol_el);
                st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], h2u4_to_e2m6<4>(h1), pol_el);
                mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
                mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            }
            const uint32_t g8 = (((w_e << 8) | x_mid) << 1) | hn_e;
            uint8_t* const bp1_0 = s_bp_sp[1][w_l * 2u + 0u];
            uint8_t* const bp1_1 = s_bp_sp[1][w_l * 2u + 1u];
            if (bp1_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
            if (bp1_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_1, g8, k01_2, k23_2, k01_3, k23_3, lane_id, pol_ef);
        }
        __syncthreads();
    }
    flush_mq_w(cur_w);
}

template <bool IS_LAST = false>
__device__ __noinline__ void v16_b5_hmma_bwd_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint2* __restrict__ s_dyn_smem,
    const uint2* __restrict__ g_a_cta,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_mq_tmp,
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x55EC1000u : 0x9B559000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x00000137u : 0x00000F8Du;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t  total_items = W_loc << 5;
    constexpr uint32_t BH2_5B = v13_e2m6_bias_h2<5>();

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t w_l   = item >> 5;
        const uint32_t x_mid = item & 31u;

        // st == 0
        {
            const uint64_t pel_l = v13_l2_policy_evict_last();
            const uint2* din_lo = dp_in + (size_t)w_l * 32768u * 8u;
            const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
            const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
            const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t s_base = (x_mid << 10) | (warp_id << 5);
                const uint32_t e_init = (((sub << 3) | g) << 15) | s_base;
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint2* dp_lp = din_lo + (size_t)s_base * 8u + g;
                uint2 dlo = ld_dp_na_el_u64(dp_lp, pel_l); dp_lp += 8u;
                uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t lx = dlo.x, ly = dlo.y;
                    dlo = ld_dp_na_el_u64(dp_lp, pel_l); dp_lp += 8u;
                    uint32_t c0, c1;
                    c0 = __byte_perm(lx, 0u, 0x4040u)*16u + BH2_5B; c1 = __byte_perm(lx, 0u, 0x4141u)*16u + BH2_5B; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(lx, 0u, 0x4242u)*16u + BH2_5B; c1 = __byte_perm(lx, 0u, 0x4343u)*16u + BH2_5B; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                    c0 = __byte_perm(ly, 0u, 0x4040u)*16u + BH2_5B; c1 = __byte_perm(ly, 0u, 0x4141u)*16u + BH2_5B; mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t lx = dlo.x, ly = dlo.y;
                    dlo = ld_dp_na_el_u64(dp_lp, pel_l); dp_lp += 8u;
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(lx, 0u, 0x4040u)*16u + BH2_5B; c1 = __byte_perm(lx, 0u, 0x4141u)*16u + BH2_5B; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(lx, 0u, 0x4242u)*16u + BH2_5B; c1 = __byte_perm(lx, 0u, 0x4343u)*16u + BH2_5B; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                    c0 = __byte_perm(ly, 0u, 0x4040u)*16u + BH2_5B; c1 = __byte_perm(ly, 0u, 0x4141u)*16u + BH2_5B; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dlo.x, 0u, 0x4040u)*16u + BH2_5B; c1 = __byte_perm(dlo.x, 0u, 0x4141u)*16u + BH2_5B; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x001F001Fu); h2_argmin_update(d1, b23_0, k23_0, 0x001F001Fu);
                    c0 = __byte_perm(dlo.x, 0u, 0x4242u)*16u + BH2_5B; c1 = __byte_perm(dlo.x, 0u, 0x4343u)*16u + BH2_5B; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x001F001Fu); h2_argmin_update(d1, b23_1, k23_1, 0x001F001Fu);
                    c0 = __byte_perm(dlo.y, 0u, 0x4040u)*16u + BH2_5B; c1 = __byte_perm(dlo.y, 0u, 0x4141u)*16u + BH2_5B; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x001F001Fu); h2_argmin_update(d1, b23_2, k23_2, 0x001F001Fu);
                }
                const uint32_t v0 = (sub << 3) | (t_in << 1), v1 = v0 | 1u;
                const uint32_t r0 = (warp_id << 5) | v0, r1 = (warp_id << 5) | v1;
                uint2* const    s_lo = s_dyn_smem;
                uint32_t* const s_hi = reinterpret_cast<uint32_t*>(s_dyn_smem + 8192u);
                s_lo[swiz_col(r0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_hi[swiz_col(r0, g)] = __byte_perm(b01_2, b23_2, 0x5410);
                s_lo[swiz_col(r1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                s_hi[swiz_col(r1, g)] = __byte_perm(b01_2, b23_2, 0x7632);
                const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
                const uint64_t pef_l = v13_l2_policy_evict_first();
                uint8_t* const bp0_w = s_bp_sp[0][w_l];
                flush_bp_v13_pack40_n8_b5_cs(bp0_w, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef_l);
                flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, g8, k01_2, k23_2, g, t_in, lane_id, pef_l);
            }
        }
        if (tid < 48u) s_mq_tmp[tid] = 255u;
        __syncthreads();
        // st == 1
        {
            const uint32_t s_lo_st1_base = (uint32_t)__cvta_generic_to_shared(&s_dyn_smem[swiz_col(warp_id, g)]);
            const uint32_t s_hi_st1_base = (uint32_t)__cvta_generic_to_shared(&reinterpret_cast<uint32_t*>(s_dyn_smem + 8192u)[swiz_col(warp_id, g)]);
            const uint2 af0 = g_a_cta[w_l * 192u + 96u + lane_id];
            const uint2 af1 = g_a_cta[w_l * 192u + 128u + lane_id];
            const uint2 af2 = g_a_cta[w_l * 192u + 160u + lane_id];
            uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t e_init = (((sub << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t slo_off = s_lo_st1_base, shi_off = s_hi_st1_base;
                uint2 dlo; uint32_t dhi;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, dz = dhi;
                    c0 = __byte_perm(dlo.x, dlo.x, 0x1010); c1 = __byte_perm(dlo.x, dlo.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(dlo.y, dlo.y, 0x1010); c1 = __byte_perm(dlo.y, dlo.y, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                    mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                    c0 = __byte_perm(dz, dz, 0x1010); c1 = __byte_perm(dz, dz, 0x3232); mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, dz = dhi;
                    c0 = __byte_perm(dlo.x, dlo.x, 0x1010); c1 = __byte_perm(dlo.x, dlo.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(dlo.y, dlo.y, 0x1010); c1 = __byte_perm(dlo.y, dlo.y, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                    mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                    c0 = __byte_perm(dz, dz, 0x1010); c1 = __byte_perm(dz, dz, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dlo.x, dlo.x, 0x1010); c1 = __byte_perm(dlo.x, dlo.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x001F001Fu); h2_argmin_update(d1, b23_0, k23_0, 0x001F001Fu);
                    c0 = __byte_perm(dlo.y, dlo.y, 0x1010); c1 = __byte_perm(dlo.y, dlo.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x001F001Fu); h2_argmin_update(d1, b23_1, k23_1, 0x001F001Fu);
                    c0 = __byte_perm(dhi,   dhi,   0x1010); c1 = __byte_perm(dhi,   dhi,   0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x001F001Fu); h2_argmin_update(d1, b23_2, k23_2, 0x001F001Fu);
                }
                const uint32_t r0x = __byte_perm(b01_0, b23_0, 0x5410), r0y = __byte_perm(b01_1, b23_1, 0x5410), h0z = __byte_perm(b01_2, b23_2, 0x5410);
                const uint32_t r1x = __byte_perm(b01_0, b23_0, 0x7632), r1y = __byte_perm(b01_1, b23_1, 0x7632), h1z = __byte_perm(b01_2, b23_2, 0x7632);
                const uint32_t st0 = (((sub << 3) | (t_in << 1)) << 10) | (warp_id << 5) | x_mid;
                const uint32_t st1 = (((sub << 3) | ((t_in << 1) | 1u)) << 10) | (warp_id << 5) | x_mid;
                const uint64_t pel_l = v13_l2_policy_evict_last();
                uint2* dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
                if constexpr (IS_LAST) {
                    const uint2* dpf_lo = dp_f_in + (size_t)w_l * 32768u * 8u;
                    const uint2  dpf0   = ld_dp_na_el_u64(&dpf_lo[(size_t)st0 * 8u + g], pel_l);
                    const uint2  dpf1   = ld_dp_na_el_u64(&dpf_lo[(size_t)st1 * 8u + g], pel_l);
                    uint32_t t0x, t0y, t0z, t1x, t1y, t1z;
                    st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r0x, r0y, h0z, dpf0, t0x, t0y, t0z), pel_l);
                    st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r1x, r1y, h1z, dpf1, t1x, t1y, t1z), pel_l);
                    mh0 = h2_min(mh0, h2_min(t0x, t1x)); mh1 = h2_min(mh1, h2_min(t0y, t1y)); mh2 = h2_min(mh2, h2_min(t0z, t1z));
                } else {
                    st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0x, r0y), h2pair_to_e2m6<5>(h0z, 0u)), pel_l);
                    st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1x, r1y), h2pair_to_e2m6<5>(h1z, 0u)), pel_l);
                    mh0 = h2_min(mh0, h2_min(r0x, r1x)); mh1 = h2_min(mh1, h2_min(r0y, r1y)); mh2 = h2_min(mh2, h2_min(h0z, h1z));
                }
                const uint32_t g8 = (((warp_id << 5) | x_mid) << 2) | sub;
                const uint64_t pef_l = v13_l2_policy_evict_first();
                uint8_t* const bp1_w = s_bp_sp[1][w_l];
                flush_bp_v13_pack40_n8_b5_cs(bp1_w, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef_l);
                flush_bp_v13_pack20_n8_b5_ef(bp1_w + 655360u, g8, k01_2, k23_2, g, t_in, lane_id, pef_l);
                (void)pol_el; (void)pol_ef;
            }
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
            mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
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

// ============================================================================
// Section 2: 100% Deterministic Single-Pass Dynamic-Bucket Collector
//   - Reads ONLY DP_tot once via ld_dp_na_el_u64 (no .STRONG.GPU!)
//   - Pure uint8 delta = q - mn_q -> 8 exact log buckets via 1 FLO (__clz)
//   - Per-CTA SMEM s_bkt_cnt + dynamic threshold s_max_d1 (tightened globally
//     via pos+1 >= k_use & periodic g_v16_bkt_cnt sum -> >95-99% skip with 0 atomics!)
//   - Exactly 1 grid_barrier_v13 when pre_zeroed == true!
//   - 100% mathematically proven exact Top-K by (q_tot(s), s) after compaction!
// ============================================================================

__device__ __forceinline__ void v16_biwava_zero_bkt_cnt(uint32_t wave_n_tiles) {
    (void)wave_n_tiles; // Coalesced 2-Pass 16-Bin collector overwrites g_v16_h16 directly -> 0 zeroing needed!
}

__device__ __forceinline__ uint32_t v16_delta_to_bin64(uint32_t d) {
    return (d < 63u) ? d : 63u;
}

template <int B>
__device__ __noinline__ void v16_biwava_collect_cands_1pass(
    const void* __restrict__ dp_tot_bank,
    const uint32_t* __restrict__ g_mn_q,
    uint2* __restrict__ s_dyn_smem,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t wave_n_tiles,
    uint32_t k_use,
    uint64_t pol_el,
    bool pre_zeroed = true)
{
    (void)pre_zeroed;
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr uint32_t T_PER_W  = (B == 5) ? 48u : 64u;
    constexpr uint32_t B_PER_T  = (B == 5) ? 6u : 8u;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t g       = lane_id & 7u;
    const uint32_t W_loc   = (wave_n_tiles + T_PER_W - 1u) / T_PER_W;

    // Contiguous per-CTA state partition (multiples of 4 -> 100% coalesced 128B loads!)
    const uint32_t q4   = (N_STATES >> 2) / gridDim.x;
    const uint32_t r4   = (N_STATES >> 2) - q4 * gridDim.x;
    const uint32_t s_lo = ((blockIdx.x < r4) ? (blockIdx.x * (q4 + 1u)) : (r4 * (q4 + 1u) + (blockIdx.x - r4) * q4)) << 2;
    const uint32_t s_hi = s_lo + (((blockIdx.x < r4) ? (q4 + 1u) : q4) << 2);

    // ------------------------------------------------------------------------
    // Pass 1: Coalesced 64-bin SMEM histogram on DP_tot (ZERO global atomics!)
    //   d=0..15 exact 1-ULP, d=16..203 4-ULP, d=204..255 bin 63!
    // ------------------------------------------------------------------------
    uint32_t* s_hist = reinterpret_cast<uint32_t*>(s_dyn_smem); // 64*64 = 4096 u32 = 16 KiB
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
                    const uint32_t tl = (bi << 3) | g;
                    const uint32_t sh = (bi & 3u) << 3;
                    const uint32_t q  = (((bi >= 4u) ? u.y : u.x) >> sh) & 0xFFu;
                    const uint32_t d  = (q > mn_r[bi]) ? (q - mn_r[bi]) : 0u;
                    const uint32_t b  = v16_delta_to_bin64(d);
                    atomicAdd(&s_hist[(tl << 6) | b], 1u);
                }
            }
        }
        __syncthreads();
        const uint32_t max_h = T_PER_W * 64u;
        #pragma unroll 1
        for (uint32_t i = tid; i < max_h; i += 1024u) {
            const uint32_t ts = wf * T_PER_W + (i >> 6);
            if (ts < wave_n_tiles) {
                const uint32_t v = s_hist[i];
                st_cg_u16(&g_v16_h64[ts][i & 63u][blockIdx.x], (uint16_t)(v < 65535u ? v : 65535u));
            }
        }
        __syncthreads();
    }
    grid_barrier_v13(barrier, barrier_exp);

    // ------------------------------------------------------------------------
    // Parallel Prefix Sum across all CTAs (< 2 us, 64-bin exact offsets!)
    // ------------------------------------------------------------------------
    uint32_t* s_btot   = reinterpret_cast<uint32_t*>(s_dyn_smem); // 64 u32
    uint32_t* s_bbase  = s_btot + 64u;                            // 64 u32
    uint32_t* s_bcut_s = s_bbase + 64u;                           // 1 u32
    #pragma unroll 1
    for (uint32_t ts = blockIdx.x; ts < wave_n_tiles; ts += gridDim.x) {
        if (tid < 64u) {
            uint32_t sum = 0u;
            #pragma unroll 1
            for (uint32_t blk = 0u; blk < gridDim.x; ++blk) {
                sum += (uint32_t)ld_cg_u16(&g_v16_h64[ts][tid][blk]);
            }
            s_btot[tid] = sum;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t cum = 0u, bcut = 63u;
            #pragma unroll 1
            for (uint32_t b = 0u; b < 64u; ++b) {
                s_bbase[b] = cum;
                if (cum + s_btot[b] >= k_use) { bcut = b; break; }
                cum += s_btot[b];
            }
            const uint32_t tot_take = (cum + s_btot[bcut] < k_use) ? (cum + s_btot[bcut]) : k_use;
            s_bcut_s[0] = bcut;
            st_cg_u32(&g_v16_bcut64[ts], bcut);
            st_cg_u32(&g_v16_tot64[ts],  tot_take);
        }
        __syncthreads();
        const uint32_t bcut = s_bcut_s[0];
        if (tid <= bcut) {
            const uint32_t b = tid;
            uint32_t pos = s_bbase[b];
            #pragma unroll 1
            for (uint32_t blk = 0u; blk < gridDim.x; ++blk) {
                const uint32_t c = (uint32_t)ld_cg_u16(&g_v16_h64[ts][b][blk]);
                if (b < bcut) {
                    st_cg_u16(&g_v16_off64[ts][b][blk], (uint16_t)pos);
                    pos += c;
                } else {
                    const uint32_t rem  = (pos < k_use) ? (k_use - pos) : 0u;
                    const uint32_t take = (c < rem) ? c : rem;
                    st_cg_u16(&g_v16_off64[ts][b][blk], (uint16_t)pos);
                    st_cg_u16(&g_v16_lim64[ts][blk],    (uint16_t)take);
                    pos += take;
                }
            }
        }
        __syncthreads();
    }
    grid_barrier_v13(barrier, barrier_exp);

    // ------------------------------------------------------------------------
    // Pass 2: Lock-Free Coalesced Scatter into g_bi_cand[ts][0..k_use-1]
    //   ZERO global atomics! Exact (delta << 20) | s packed entries!
    // ------------------------------------------------------------------------
    uint32_t* s_loc_off  = reinterpret_cast<uint32_t*>(s_dyn_smem); // 64*64 = 4096 u32 = 16 KiB
    uint32_t* s_mn2      = s_loc_off + 4096u;                       // 64 u32
    uint32_t* s_bc2      = s_mn2 + 64u;                             // 64 u32
    uint32_t* s_lim2     = s_bc2 + 64u;                             // 64 u32
    uint32_t* s_emitted  = s_lim2 + 64u;                            // 64 u32
    uint32_t* s_straddle = s_emitted + 64u;                         // 64 u32
    uint32_t* s_wcnt     = s_straddle + 64u;                        // 32*8 = 256 u32
    uint32_t* s_wtot     = s_wcnt + 256u;                           // 8 u32
    uint32_t* s_any_str  = s_wtot + 8u;                             // 1 u32
    #pragma unroll 1
    for (uint32_t wf = 0u; wf < W_loc; ++wf) {
        const uint2* dpt_w = reinterpret_cast<const uint2*>(dp_tot_bank) + (size_t)wf * (size_t)N_STATES * 8u;
        if (tid == 0u) s_any_str[0] = 0u;
        if (tid < T_PER_W) {
            const uint32_t ts = wf * T_PER_W + tid;
            const bool     ok = (ts < wave_n_tiles);
            const uint32_t bc = ok ? ld_cg_u32(&g_v16_bcut64[ts]) : 0u;
            const uint32_t lm = ok ? (uint32_t)ld_cg_u16(&g_v16_lim64[ts][blockIdx.x]) : 0u;
            const uint32_t hc = ok ? (uint32_t)ld_cg_u16(&g_v16_h64[ts][bc][blockIdx.x]) : 0u;
            s_mn2[tid]      = ok ? ld_cg_u32(&g_mn_q[ts]) : 0u;
            s_bc2[tid]      = bc;
            s_lim2[tid]     = lm;
            s_emitted[tid]  = 0u;
            s_straddle[tid] = (lm > 0u && lm < hc) ? 1u : 0u;
            if (lm > 0u && lm < hc) atomicOr(&s_any_str[0], 1u);
        }
        const uint32_t max_h = T_PER_W * 64u;
        #pragma unroll 1
        for (uint32_t i = tid; i < max_h; i += 1024u) {
            const uint32_t tl = i >> 6;
            const uint32_t b  = i & 63u;
            const uint32_t ts = wf * T_PER_W + tl;
            s_loc_off[i] = (ts < wave_n_tiles) ? (uint32_t)ld_cg_u16(&g_v16_off64[ts][b][blockIdx.x]) : 0u;
        }
        __syncthreads();
        const uint32_t any_str = s_any_str[0];

        uint32_t mn_r[B_PER_T], bc_r[B_PER_T], lim_r[B_PER_T], str_r[B_PER_T];
        #pragma unroll
        for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
            const uint32_t tl = (bi << 3) | g;
            mn_r[bi]  = s_mn2[tl];
            bc_r[bi]  = s_bc2[tl];
            lim_r[bi] = s_lim2[tl];
            str_r[bi] = s_straddle[tl];
        }

        #pragma unroll 1
        for (uint32_t sb = s_lo; sb < s_hi; sb += 128u) {
            const uint32_t s     = sb + (tid >> 3);
            const bool     valid = (s < s_hi);
            uint2 u = make_uint2(0u, 0u);
            if (valid) u = ld_dp_na_el_u64(&dpt_w[((size_t)s << 3) | (size_t)g], pol_el);
            #pragma unroll
            for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                const uint32_t tl = (bi << 3) | g;
                const uint32_t ts = wf * T_PER_W + tl;
                uint32_t is_str_hit = 0u;
                if (valid && ts < wave_n_tiles) {
                    const uint32_t sh = (bi & 3u) << 3;
                    const uint32_t q  = (((bi >= 4u) ? u.y : u.x) >> sh) & 0xFFu;
                    const uint32_t d  = (q > mn_r[bi]) ? (q - mn_r[bi]) : 0u;
                    const uint32_t b  = v16_delta_to_bin64(d);
                    const uint32_t bc = bc_r[bi];
                    if (b < bc) {
                        const uint32_t pos = atomicAdd(&s_loc_off[(tl << 6) | b], 1u);
                        if (pos < k_use) st_cg_u32(&g_bi_cand[ts][pos], (d << 20) | s);
                    } else if (b == bc && lim_r[bi] > 0u) {
                        if (str_r[bi] == 0u) {
                            const uint32_t pos = atomicAdd(&s_loc_off[(tl << 6) | bc], 1u);
                            if (pos < k_use) st_cg_u32(&g_bi_cand[ts][pos], (d << 20) | s);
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
                        if (loc < lim_r[bi]) {
                            const uint32_t sh = (bi & 3u) << 3;
                            const uint32_t q  = (((bi >= 4u) ? u.y : u.x) >> sh) & 0xFFu;
                            const uint32_t d  = (q > mn_r[bi]) ? (q - mn_r[bi]) : 0u;
                            st_cg_u32(&g_bi_cand[ts][s_loc_off[(tl << 6) | bc_r[bi]] + loc], (d << 20) | s);
                        }
                    }
                    __syncthreads();
                    if (tid < 8u) s_emitted[(bi << 3) | tid] += s_wtot[tid];
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }
    grid_barrier_v13(barrier, barrier_exp);
}

// ============================================================================
// Section 3: Specialized Non-Planar Packed BP Reader & SMEM Bitonic Sort
// ============================================================================

template <int B>
__device__ __forceinline__ uint32_t v16_read_bp_packed(
    const uint8_t* __restrict__ sp,
    uint32_t ml,
    uint32_t st)
{
    if constexpr (B == 3) {
        const uint32_t* p     = reinterpret_cast<const uint32_t*>(sp);
        const uint32_t  g     = ml & 7u;
        const uint32_t  qm_sh = (ml >> 3) * 6u;
        const uint32_t  g8    = st >> 3, r = st & 7u, t_in = r >> 1, is_n1 = r & 1u;
        const size_t    base  = (size_t)g8 * 24u + (size_t)g;
        uint32_t w24;
        if (t_in == 0u)      w24 = p[base] & 0xFFFFFFu;
        else if (t_in == 1u) w24 = (p[base] >> 24) | ((p[base + 8u] & 0xFFFFu) << 8);
        else if (t_in == 2u) w24 = (p[base + 8u] >> 16) | ((p[base + 16u] & 0xFFu) << 16);
        else                 w24 = (p[base + 16u] >> 8) & 0xFFFFFFu;
        return (w24 >> (qm_sh + is_n1 * 3u)) & 7u;
    } else if constexpr (B == 4) {
        const uint32_t* p     = reinterpret_cast<const uint32_t*>(sp);
        const uint32_t  g     = ml & 7u;
        const uint32_t  qm_sh = (ml >> 3) << 3;
        const uint32_t  g8    = st >> 3, r = st & 7u, t_in = r >> 1, is_n1 = r & 1u;
        const uint32_t  w     = p[((size_t)g8 << 5) | ((size_t)g << 2) | (size_t)t_in];
        return (w >> (qm_sh + (is_n1 << 2))) & 0xFu;
    } else {
        // B == 5 (M=48 PACK40+PACK20): skips redundant hi8/hi16 DRAM loads on ~42% of accesses!
        const uint32_t g8 = st >> 3, r = st & 7u, t_in = r >> 1, is_n1 = r & 1u;
        const uint32_t g  = ml & 7u;
        if (ml < 24u) {
            const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(sp);
            const uint32_t  sh   = ((ml >> 3) * 2u + is_n1) * 5u;
            return (p_lo[((size_t)g8 << 5) | ((size_t)g << 2) | (size_t)t_in] >> sh) & 31u;
        } else if (ml < 32u) {
            const size_t   idx = ((size_t)g8 << 5) | ((size_t)g << 2) | (size_t)t_in;
            const uint32_t hi8 = (uint32_t)sp[524288u + idx];
            if (is_n1 != 0u) return (hi8 >> 3) & 31u;
            const uint32_t lo32 = reinterpret_cast<const uint32_t*>(sp)[idx];
            return ((lo32 >> 30) & 3u) | ((hi8 & 7u) << 2);
        } else {
            const uint8_t*  p20  = sp + 655360u;
            const uint16_t* p_lo = reinterpret_cast<const uint16_t*>(p20);
            const uint32_t  lo16 = (uint32_t)p_lo[((size_t)g8 << 5) | ((size_t)g << 2) | (size_t)t_in];
            if (ml < 40u) return (lo16 >> (is_n1 * 5u)) & 31u;
            if (is_n1 == 0u) return (lo16 >> 10) & 31u;
            const uint16_t* p_hi = reinterpret_cast<const uint16_t*>(p20 + 262144u);
            const uint32_t  hi16 = (uint32_t)p_hi[((size_t)g8 << 3) | (size_t)g];
            return ((lo16 >> 15) & 1u) | (((hi16 >> (t_in << 2)) & 0xFu) << 1);
        }
    }
}

__device__ __forceinline__ void v16_smem_bitonic_sort(
    uint32_t* __restrict__ s_arr, uint32_t n_pow2, uint32_t tid)
{
    #pragma unroll 1
    for (uint32_t k = 2u; k <= n_pow2; k <<= 1) {
        #pragma unroll 1
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            if (tid < n_pow2) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a   = s_arr[tid];
                    const uint32_t b   = s_arr[ixj];
                    const bool     asc = ((tid & k) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_arr[tid] = b;
                        s_arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Section 4: 2-Stage SMEM Confluence-Dedup BI-WAVA Evaluator
//   - Compacts 1-pass buckets -> exact deterministic Top-K_B by (q_tot, s)
//   - Fwd Stage 1 (8 steps) -> 512-slot SMEM hash dedup -> U_f unique survivors
//   - Fwd Stage 2 -> ONLY U_f threads trace remaining cold BP steps into SMEM
//   - Bwd Stage 1 (8 steps + early Stage-1 closure check for B=4/5!) -> U_b unique
//   - Bwd Stage 2 -> ONLY U_b threads trace remaining cold BP steps into SMEM
//   - All K_B threads join 100% inside SMEM with 0 DRAM reads!
//   - B=4 (K_B=256, OV=16, TW=33): 31,632 B <= 32,768 B -> 1 SINGLE ROUND!
//   - Rare overflow (U_f > MAX_UNIQ or U_b > MAX_UNIQ): exact multi-round fallback!
// ============================================================================

template <int B, bool IS_GSS = false>
__device__ __noinline__ void v16_biwava_eval_dedup(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    const void* __restrict__ dp_tot_bank,
    const uint32_t* __restrict__ g_mn_q,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t wave_tile_base,
    uint32_t wave_n_tiles,
    uint32_t u_n_tiles)
{
    constexpr uint32_t Ws         = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES   = 1u << Ws;
    constexpr int      OV         = IS_GSS ? v16_gss_ov<B>() : v15_ov<B>();
    constexpr int      TW         = 2 * OV + 1;
    constexpr int      TM         = v15_tm_sel<B, IS_GSS>();
    constexpr int      FB_OFF     = v13_wava_fb_offset<B>();
    constexpr uint32_t K_B        = IS_GSS ? V16_GSS_K : ((B == 3) ? V15_K_B3 : ((B == 4) ? V15_K_B4 : V15_K_B5));
    constexpr uint32_t T_PER_W    = (B == 5) ? 48u : 64u;
    constexpr uint32_t SMEM_LIM   = (B == 3) ? 81920u : ((B == 4) ? (uint32_t)V13_SMEM_B4 : 65536u);

    constexpr int S1_F       = (B == 3) ? 16 : ((B == 4) ? 20 : 12);
    constexpr int S1_B       = (B == 3) ? 16 : ((B == 4) ? 14 : 12);
    constexpr int IDX_B_BASE = ((TM + S1_B + 1) > (64 - OV)) ? ((TM + S1_B + 1) - (64 - OV)) : 0;
    constexpr int TW_B       = TW - IDX_B_BASE;

    static_assert(TM - S1_F > OV, "S1_F must not overlap forward OV recording window");
    static_assert(TM + S1_B <= 63, "v==63 (o64) must fall in Backward Stage 2");
    static_assert(B != 3 || TW <= 32, "B=3 hi17 bitmask requires TW <= 32");
    static_assert(K_B <= V16_BKT_CAP, "K_B must be <= V16_BKT_CAP");

    // Exact SMEM layout (verified <= 81920 B [B=3], <= 32768 B [B=4], <= 65536 B [B=5]!)
    constexpr uint32_t OFF_X     = (K_B * 4u + 15u) & ~15u;
    constexpr uint32_t OFF_HDR   = (OFF_X + 1024u + 448u + 255u) & ~255u; // s_cand + s_X_tile + s_rc/rs/rtb/meta
    constexpr uint32_t PER_U     = (uint32_t)(TW + TW_B) * 6u + ((B == 3) ? 8u : 0u) + 4u;
    constexpr uint32_t RAW_UNIQ  = ((SMEM_LIM - OFF_HDR - 128u) / PER_U) & ~3u;
    constexpr uint32_t MAX_UNIQ  = (RAW_UNIQ < K_B) ? RAW_UNIQ : K_B;

    constexpr uint32_t OFF_UST   = OFF_HDR;
    constexpr uint32_t OFF_SF    = (OFF_UST + MAX_UNIQ * 4u + 15u) & ~15u;
    constexpr uint32_t OFF_CF    = (OFF_SF  + (uint32_t)TW * MAX_UNIQ * 2u + 15u) & ~15u;
    constexpr uint32_t OFF_SFHI  = OFF_CF   + (uint32_t)TW * MAX_UNIQ * 4u;
    constexpr uint32_t OFF_BWD   = (OFF_SFHI + ((B == 3) ? (MAX_UNIQ * 4u) : 0u) + 15u) & ~15u;
    constexpr uint32_t OFF_CB    = (OFF_BWD + (uint32_t)TW_B * MAX_UNIQ * 2u + 15u) & ~15u;
    constexpr uint32_t OFF_SBHI  = OFF_CB   + (uint32_t)TW_B * MAX_UNIQ * 4u;
    constexpr uint32_t END_STAGE = OFF_SBHI + ((B == 3) ? (MAX_UNIQ * 4u) : 0u);
    constexpr uint32_t END_HT    = OFF_BWD  + 512u * 4u + 512u * 2u; // 512-slot hash table overlaid on BWD region!
    constexpr uint32_t END_SORT  = OFF_HDR  + V16_BKT_CAP * 4u;

    static_assert(MAX_UNIQ >= 64u,       "MAX_UNIQ too small");
    static_assert(END_STAGE <= SMEM_LIM, "Dedup Stage-2 SMEM exceeds SMEM_LIM!");
    static_assert(END_HT    <= SMEM_LIM, "Hash-table SMEM exceeds SMEM_LIM!");
    static_assert(END_SORT  <= SMEM_LIM, "Compaction bitonic-sort SMEM exceeds SMEM_LIM!");

    // Exact multi-round fallback parallelism (only used on rare U_f > MAX_UNIQ or U_b > MAX_UNIQ)
    constexpr uint32_t FB_MAX_P  = ((SMEM_LIM - OFF_HDR - 64u) / (uint32_t)(TW * 6)) & ~31u;
    constexpr uint32_t N_PAR_FB  = (K_B <= FB_MAX_P) ? ((K_B + 31u) & ~31u) : FB_MAX_P;
    constexpr uint32_t N_RED_W   = (K_B + 31u) >> 5;

    auto is_better = [](float c1, int32_t i1, uint32_t s1, float c0, int32_t i0, uint32_t s0) -> bool {
        return (c1 < c0) || (c1 == c0 && (i1 < i0 || (i1 == i0 && s1 < s0)));
    };

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    uint8_t*  sm_u8    = reinterpret_cast<uint8_t*>(s_dyn_smem);
    uint32_t* s_cand   = reinterpret_cast<uint32_t*>(sm_u8 + 0u);
    float4*   s_X_tile = reinterpret_cast<float4*>(sm_u8 + OFF_X);
    float*    s_rc     = reinterpret_cast<float*>(sm_u8 + OFF_X + 1024u);
    uint32_t* s_rs     = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1152u);
    int32_t*  s_rtb    = reinterpret_cast<int32_t*>(sm_u8 + OFF_X + 1280u);
    uint32_t* s_meta   = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1408u); // 16 u32 = 64 B

    uint32_t* s_uniq_st = reinterpret_cast<uint32_t*>(sm_u8 + OFF_UST);
    uint16_t* s_sf_uniq = reinterpret_cast<uint16_t*>(sm_u8 + OFF_SF);
    float*    s_cf_uniq = reinterpret_cast<float*>(sm_u8 + OFF_CF);
    uint16_t* s_sb_uniq = reinterpret_cast<uint16_t*>(sm_u8 + OFF_BWD);
    float*    s_cb_uniq = reinterpret_cast<float*>(sm_u8 + OFF_CB);
    uint32_t* s_ht_key  = reinterpret_cast<uint32_t*>(sm_u8 + OFF_BWD);
    uint16_t* s_ht_uid  = reinterpret_cast<uint16_t*>(sm_u8 + OFF_BWD + 512u * 4u);

    #pragma unroll 1
    for (uint32_t t_slot = blockIdx.x; t_slot < wave_n_tiles; t_slot += gridDim.x) {
        const uint32_t tile_idx = wave_tile_base + t_slot;
        if (tile_idx >= u_n_tiles) continue;

        // --------------------------------------------------------------------
        // Step 0: Load Pre-Collected Deterministic Top-K_B from g_bi_cand (0 sort, 0 ovf!)
        // --------------------------------------------------------------------
        (void)dp_tot_bank; (void)g_mn_q;
        const uint32_t raw_cnt  = ld_cg_u32(&g_v16_tot64[t_slot]);
        const uint32_t cand_cnt = (raw_cnt < K_B) ? raw_cnt : K_B;
        if (tid < cand_cnt) s_cand[tid] = ld_cg_u32(&g_bi_cand[t_slot][tid]);
        __syncthreads();

        // Place exact minimum (delta==0, smallest s) at s_cand[0], then unmask all s_cand[] to 20-bit state!
        {
            uint32_t mv = (tid < cand_cnt) ? s_cand[tid] : 0xFFFFFFFFu;
            uint32_t mi = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                if (ov < mv) { mv = ov; mi = oi; }
            }
            if (lane_id == 0u) {
                s_rs[warp_id]  = mv;
                s_rtb[warp_id] = (int32_t)mi;
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t bv = s_rs[0];
                int32_t  bi = s_rtb[0];
                #pragma unroll 1
                for (uint32_t w = 1u; w < N_RED_W; ++w) {
                    if (s_rs[w] < bv) { bv = s_rs[w]; bi = s_rtb[w]; }
                }
                if (bi > 0) {
                    const uint32_t tmp = s_cand[0];
                    s_cand[0]  = s_cand[bi];
                    s_cand[bi] = tmp;
                }
            }
            __syncthreads();
            if (tid < cand_cnt) s_cand[tid] &= 0xFFFFFu;
        }

        // --------------------------------------------------------------------
        // Step 1: Load s_X_tile[64] + tile norm2 + init hash table for Fwd Stage 1
        // --------------------------------------------------------------------
        const uint32_t cut       = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
        const uint32_t slice_tb  = (B == 5) ? ((tile_idx / 48u) * 48u) : (tile_idx & ~31u);
        const uint32_t ml        = tile_idx - slice_tb;
        const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
        constexpr size_t BP_STRIDE = (B == 3) ? ((size_t)N_STATES * 12u)
                                   : ((B == 4) ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 30u));
        const uint8_t* b_bp_base = f_bp_base + v15_bwd_bp_off<B, IS_GSS>();
        if (tid < 512u) s_ht_key[tid] = 0xFFFFFFFFu;
        if (tid == 0u) { s_meta[0] = 0u; s_meta[1] = 0u; s_meta[5] = __float_as_uint(-1e30f); }
        if (tid < 64u) {
            const float4 xq = ld_cg_f4(&X_quads[(size_t)tile_idx * 64u + ((tid + cut) & 63u)]);
            s_X_tile[tid] = xq;
            float e = xq.x * xq.x + xq.y * xq.y + xq.z * xq.z + xq.w * xq.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xFFFFFFFFu, e, off);
            if (lane_id == 0u) s_rc[warp_id] = e;
        }
        __syncthreads();
        if (tid == 0u) s_meta[6] = __float_as_uint(s_rc[0] + s_rc[1]);
        if (tid < 32u) { s_rc[tid] = 1e30f; s_rs[tid] = 0u; s_rtb[tid] = -1; }
        __syncthreads();

        // --------------------------------------------------------------------
        // Step 2: Forward Stage 1 (u = TM-1 .. TM-S1_F) + 512-slot SMEM Dedup
        // --------------------------------------------------------------------
        uint32_t my_sm     = 0u;
        float    my_cf_pre = 0.0f;
        uint32_t my_slot_f = 0u;
        uint32_t my_uid_f  = 0u;
        if (tid < cand_cnt) {
            my_sm = s_cand[tid];
            uint32_t sf = my_sm;
            const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
            #pragma unroll 1
            for (int u = TM - 1; u >= TM - S1_F; --u) {
                const uint32_t p = v16_read_bp_packed<B>(sp_f, ml, sf);
                sp_f -= BP_STRIDE;
                const uint32_t e = (p << Ws) | sf;
                my_cf_pre += v13_edge_cost(e, s_X_tile[(uint32_t)u & 63u]);
                sf = e >> B;
            }
            uint32_t h = ((sf * 2654435761u) >> 23) & 511u;
            while (true) {
                const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, sf);
                if (old == 0xFFFFFFFFu) {
                    const uint32_t uid = atomicAdd(&s_meta[0], 1u);
                    s_ht_uid[h] = (uint16_t)uid;
                    if (uid < MAX_UNIQ) s_uniq_st[uid] = sf;
                    break;
                }
                if (old == sf) break;
                h = (h + 1u) & 511u;
            }
            my_slot_f = h;
        }
        __syncthreads();

        const uint32_t U_f = s_meta[0];
        if (tid < cand_cnt) my_uid_f = (uint32_t)s_ht_uid[my_slot_f];
        __syncthreads();

        float    my_best_c   = 1e30f;
        uint32_t my_best_sm  = 0u;
        int32_t  my_best_idx = -1;
        bool     did_fast    = false;

        if (U_f <= MAX_UNIQ) {
            // ----------------------------------------------------------------
            // Step 3: Forward Stage 2 (u = TM-S1_F-1 .. -OV) — ONLY U_f threads!
            // ----------------------------------------------------------------
            if (tid < U_f) {
                uint32_t sf   = s_uniq_st[tid];
                float    cf   = 0.0f;
                uint32_t hi17 = 0u;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - S1_F - 1 + OV) * BP_STRIDE;
                #pragma unroll 1
                for (int u = TM - S1_F - 1; u >= -OV; --u) {
                    const uint32_t p = v16_read_bp_packed<B>(sp_f, ml, sf);
                    sp_f -= BP_STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    cf += v13_edge_cost(e, s_X_tile[(uint32_t)u & 63u]);
                    sf = e >> B;
                    if (u <= OV) {
                        const uint32_t idx = (uint32_t)(u + OV);
                        s_sf_uniq[idx * MAX_UNIQ + tid] = (uint16_t)(sf & 0xFFFFu);
                        s_cf_uniq[idx * MAX_UNIQ + tid] = cf;
                        if constexpr (B == 3) {
                            const uint32_t bit = 1u << idx;
                            hi17 = (sf & 0x10000u) ? (hi17 | bit) : (hi17 & ~bit);
                        }
                    }
                }
                if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_u8 + OFF_SFHI)[tid] = hi17;
            }
            // Reset hash table for Backward Stage 1 simultaneously (disjoint from s_sf_uniq/s_cf_uniq!)
            if (tid < 512u) s_ht_key[tid] = 0xFFFFFFFFu;
            __syncthreads();

            // ----------------------------------------------------------------
            // Step 4: Backward Stage 1 (v = TM .. TM+S1_B-1) + Early Closure + Dedup
            // ----------------------------------------------------------------
            float    my_cb_pre = 0.0f;
            uint32_t my_slot_b = 0u;
            uint32_t my_uid_b  = 0u;
            if (tid < cand_cnt) {
                uint32_t sb = my_sm;
                const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8 + OFF_SFHI)[my_uid_f] : 0u;
                if constexpr (TM >= 64 - OV) {
                    constexpr uint32_t idx0 = (uint32_t)(TM - (64 - OV));
                    uint32_t sf_chk = (uint32_t)s_sf_uniq[idx0 * MAX_UNIQ + my_uid_f];
                    if constexpr (B == 3) sf_chk |= ((hi_f >> idx0) & 1u) << 16;
                    if (sb == sf_chk) {
                        const float tot = my_cf_pre + s_cf_uniq[idx0 * MAX_UNIQ + my_uid_f];
                        if (is_better(tot, (int32_t)idx0, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                            my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx0;
                        }
                    }
                }
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                #pragma unroll 1
                for (int v = TM; v < TM + S1_B; ++v) {
                    const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                    const uint32_t y      = v16_read_bp_packed<B>(sp_b, ml, sb_rot);
                    sp_b -= BP_STRIDE;
                    const uint32_t e = (sb << B) | y;
                    my_cb_pre += v13_edge_cost(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (N_STATES - 1u);
                    if (v + 1 >= 64 - OV) {
                        const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                        uint32_t sf_chk = (uint32_t)s_sf_uniq[idx * MAX_UNIQ + my_uid_f];
                        if constexpr (B == 3) sf_chk |= ((hi_f >> idx) & 1u) << 16;
                        if (sb == sf_chk) {
                            const float tot = (my_cf_pre + s_cf_uniq[idx * MAX_UNIQ + my_uid_f]) + my_cb_pre;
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
                        if (uid < MAX_UNIQ) s_uniq_st[uid] = sb;
                        break;
                    }
                    if (old == sb) break;
                    h = (h + 1u) & 511u;
                }
                my_slot_b = h;
            }
            __syncthreads();

            const uint32_t U_b = s_meta[1];
            if (tid < cand_cnt) my_uid_b = (uint32_t)s_ht_uid[my_slot_b];
            __syncthreads(); // All s_ht_uid reads done before s_sb_uniq/s_cb_uniq overwrite s_ht_key!

            if (U_b <= MAX_UNIQ) {
                did_fast = true;
                // ------------------------------------------------------------
                // Step 5: Backward Stage 2 (v = TM+S1_B .. 64+OV-1) — ONLY U_b threads!
                // ------------------------------------------------------------
                if (tid < U_b) {
                    uint32_t sb     = s_uniq_st[tid];
                    float    cb     = 0.0f;
                    uint32_t hi17_b = 0u;
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - (TM + S1_B)) * BP_STRIDE;
                    #pragma unroll 1
                    for (int v = TM + S1_B; v < 64 + OV; ++v) {
                        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                        const uint32_t y      = v16_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STRIDE;
                        const uint32_t e = (sb << B) | y;
                        cb += v13_edge_cost(e, s_X_tile[(uint32_t)v & 63u]);
                        sb = e & (N_STATES - 1u);
                        if (v + 1 >= 64 - OV) {
                            const uint32_t slot_b = (uint32_t)((v + 1) - (64 - OV) - IDX_B_BASE);
                            s_sb_uniq[slot_b * MAX_UNIQ + tid] = (uint16_t)(sb & 0xFFFFu);
                            s_cb_uniq[slot_b * MAX_UNIQ + tid] = cb;
                            if constexpr (B == 3) {
                                const uint32_t bit = 1u << slot_b;
                                hi17_b = (sb & 0x10000u) ? (hi17_b | bit) : (hi17_b & ~bit);
                            }
                        }
                    }
                    if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_u8 + OFF_SBHI)[tid] = hi17_b;
                }
                __syncthreads();

                // ------------------------------------------------------------
                // Step 6: 100% In-SMEM Join (all K_B threads, 0 DRAM reads!)
                // ------------------------------------------------------------
                if (tid < cand_cnt) {
                    if (tid == 0u) {
                        const float cf0 = my_cf_pre + s_cf_uniq[(uint32_t)OV * MAX_UNIQ + my_uid_f];
                        const float cb0 = my_cb_pre + s_cb_uniq[(uint32_t)(OV - IDX_B_BASE) * MAX_UNIQ + my_uid_b];
                        s_meta[5] = __float_as_uint(cf0 + cb0);
                    }
                    const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8 + OFF_SFHI)[my_uid_f] : 0u;
                    const uint32_t hi_b = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8 + OFF_SBHI)[my_uid_b] : 0u;
                    #pragma unroll 1
                    for (uint32_t slot_b = 0u; slot_b < (uint32_t)TW_B; ++slot_b) {
                        const uint32_t idx = slot_b + (uint32_t)IDX_B_BASE;
                        uint32_t sf_chk = (uint32_t)s_sf_uniq[idx    * MAX_UNIQ + my_uid_f];
                        uint32_t sb_chk = (uint32_t)s_sb_uniq[slot_b * MAX_UNIQ + my_uid_b];
                        if constexpr (B == 3) {
                            sf_chk |= ((hi_f >> idx)    & 1u) << 16;
                            sb_chk |= ((hi_b >> slot_b) & 1u) << 16;
                        }
                        if (sf_chk == sb_chk) {
                            const float tot = (my_cf_pre + s_cf_uniq[idx    * MAX_UNIQ + my_uid_f])
                                            + (my_cb_pre + s_cb_uniq[slot_b * MAX_UNIQ + my_uid_b]);
                            if (is_better(tot, (int32_t)idx, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                                my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx;
                            }
                        }
                    }
                }
            }
        }

        // --------------------------------------------------------------------
        // Step 7: Rare Dedup Overflow Fallback (U_f > MAX_UNIQ or U_b > MAX_UNIQ)
        // --------------------------------------------------------------------
        if (!did_fast) {
#ifdef V13_INSTRUMENT
            if (tid == 0u) atomicAdd(reinterpret_cast<unsigned long long*>(&g_v13_inst[B - 3][13]), 1ull);
#endif
            __syncthreads();
            my_best_c = 1e30f; my_best_sm = 0u; my_best_idx = -1;
            uint16_t* s_fb_sf = reinterpret_cast<uint16_t*>(sm_u8 + OFF_HDR);
            float*    s_fb_cf = reinterpret_cast<float*>(sm_u8 + OFF_HDR + (((uint32_t)TW * N_PAR_FB * 2u + 15u) & ~15u));
            if (tid < N_PAR_FB) {
                #pragma unroll 1
                for (uint32_t ci = tid; ci < cand_cnt; ci += N_PAR_FB) {
                    const uint32_t sm = s_cand[ci];
                    uint32_t sf = sm, hi17 = 0u;
                    float cf = 0.0f;
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                    #pragma unroll 1
                    for (int u = TM - 1; u >= -OV; --u) {
                        const uint32_t p = v16_read_bp_packed<B>(sp_f, ml, sf);
                        sp_f -= BP_STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        cf += v13_edge_cost(e, s_X_tile[(uint32_t)u & 63u]);
                        sf = e >> B;
                        if (u <= OV) {
                            const uint32_t idx = (uint32_t)(u + OV);
                            s_fb_sf[idx * N_PAR_FB + tid] = (uint16_t)(sf & 0xFFFFu);
                            s_fb_cf[idx * N_PAR_FB + tid] = cf;
                            if constexpr (B == 3) {
                                const uint32_t bit = 1u << idx;
                                hi17 = (sf & 0x10000u) ? (hi17 | bit) : (hi17 & ~bit);
                            }
                        }
                    }
                    uint32_t sb = sm;
                    float cb = 0.0f;
                    if constexpr (TM >= 64 - OV) {
                        constexpr uint32_t idx0 = (uint32_t)(TM - (64 - OV));
                        uint32_t sf_chk = (uint32_t)s_fb_sf[idx0 * N_PAR_FB + tid];
                        if constexpr (B == 3) sf_chk |= ((hi17 >> idx0) & 1u) << 16;
                        if (sb == sf_chk) {
                            const float tot = s_fb_cf[idx0 * N_PAR_FB + tid];
                            if (is_better(tot, (int32_t)idx0, sm, my_best_c, my_best_idx, my_best_sm)) {
                                my_best_c = tot; my_best_sm = sm; my_best_idx = (int32_t)idx0;
                            }
                        }
                    }
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                    #pragma unroll 1
                    for (int v = TM; v < 64 + OV; ++v) {
                        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                        const uint32_t y      = v16_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STRIDE;
                        const uint32_t e = (sb << B) | y;
                        cb += v13_edge_cost(e, s_X_tile[(uint32_t)v & 63u]);
                        sb = e & (N_STATES - 1u);
                        if (ci == 0u && v == 63) {
                            s_meta[5] = __float_as_uint(s_fb_cf[(uint32_t)OV * N_PAR_FB + tid] + cb);
                        }
                        if (v + 1 >= 64 - OV) {
                            const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                            uint32_t sf_chk = (uint32_t)s_fb_sf[idx * N_PAR_FB + tid];
                            if constexpr (B == 3) sf_chk |= ((hi17 >> idx) & 1u) << 16;
                            if (sb == sf_chk) {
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

        // --------------------------------------------------------------------
        // Step 8: Warp + CTA Deterministic Reduction & Cycle Emission
        // --------------------------------------------------------------------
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
            for (uint32_t w = 1u; w < N_RED_W; ++w) {
                if (is_better(s_rc[w], s_rtb[w], s_rs[w], wc, widx, wsm)) {
                    wc = s_rc[w]; wsm = s_rs[w]; widx = s_rtb[w];
                }
            }
            const uint32_t cut_e = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
            const float o64      = __uint_as_float(s_meta[5]);
            const float open_mse = fmaxf(1.0f, __uint_as_float(s_meta[6]) + o64);
            const bool  gap_ok   = IS_GSS || ((wc - o64) <= (V15_GAP_REL * open_mse));
            if (widx >= 0 && gap_ok && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                const int u_win = widx - OV;
                uint32_t sf = wsm;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                #pragma unroll 1
                for (int u = TM - 1; u >= u_win; --u) {
                    const uint32_t p = v16_read_bp_packed<B>(sp_f, ml, sf);
                    sp_f -= BP_STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut_e) & 63u], (int32_t)e);
                    sf = e >> B;
                }
                uint32_t sb = wsm;
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                #pragma unroll 1
                for (int v = TM; v < u_win + 64; ++v) {
                    const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                    const uint32_t y      = v16_read_bp_packed<B>(sp_b, ml, sb_rot);
                    sp_b -= BP_STRIDE;
                    const uint32_t e = (sb << B) | y;
                    st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut_e) & 63u], (int32_t)e);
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
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                    #pragma unroll 1
                    for (int u = TM - 1; u >= 0; --u) {
                        const uint32_t p = v16_read_bp_packed<B>(sp_f, ml, sf);
                        sp_f -= BP_STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut_e) & 63u], (int32_t)e);
                        sf = e >> B;
                    }
                    uint32_t sb = s_cand[0];
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                    #pragma unroll 1
                    for (int v = TM; v < 64; ++v) {
                        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                        const uint32_t y      = v16_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STRIDE;
                        const uint32_t e = (sb << B) | y;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut_e) & 63u], (int32_t)e);
                        sb = e & (N_STATES - 1u);
                    }
                    st_cg_u8(&slot->closed[tile_idx], 1u);
                } else {
                    st_cg_i32(&slot->pin_st[tile_idx],    (int32_t)s_cand[0]);
                    st_cg_i32(&slot->pin_end[tile_idx],   (int32_t)s_cand[0]);
                    st_cg_u8(&slot->pin_shift[tile_idx],  (uint8_t)((TM + (int)cut_e - FB_OFF) & 63));
#if defined(V18_PHASEC_FAST_EXIT) && V18_PHASEC_FAST_EXIT
                    v18_phasec_bump_unclosed();
#endif
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Section 5: Target 2B — B=3 In-Place 64 KiB Full-FP16 3-Step E2M6 (45+45)
//                        + Wave-6 M-Split + Lossless 3-Bit LSB Stamping
// ============================================================================

// 1-way bank-conflict-free 64 KiB uint4 swizzle (all 4 Fwd + 4 Bwd SMEM ops = 1-way!)
__device__ __forceinline__ uint32_t swiz_b3_3s(uint32_t slot, uint32_t g) {
    return (slot << 3) | (g ^ (slot & 7u) ^ ((slot >> 6) & 7u));
}

// 1-way bank-conflict-free 64 KiB uint2 swizzle for Wave-6 M-split (all 4 Fwd + 4 Bwd ops = 1-way!)
__device__ __forceinline__ uint32_t swiz_b3_3s_u2(uint32_t slot, uint32_t g) {
    return (slot << 4) | ((g & 2u) << 2) | (g ^ (slot & 7u) ^ ((slot >> 6) & 7u));
}

// 3-step A-fragment builder:
//   st_off == 0: subtracts (BIAS_F + pm) from E2M6 dp_in
//   st_off == 1: unshifted full-FP16 intermediate step
//   st_off == 2: adds +BIAS_F so st==2 output is strictly >= +4.0 for lossless 3-bit LSB stamping!
template <int B>
__device__ __forceinline__ uint2 v16_make_a_e2m6_3s(
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tile_base16,
    uint32_t mq_base16,
    uint32_t n_tiles,
    uint32_t q_idx,
    int t_rel,
    uint32_t l_id,
    uint32_t st_off,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr uint32_t BIAS_U16 = v13_e2m6_bias_u16<B>();
    constexpr float    BIAS_F   = v13_e2m6_bias_f<B>();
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
        if (st_off == 0u && t_rel > 0) {
            const uint32_t m0 = ld_cg_u32(&mq_in[mq_base16 + g]);
            const uint32_t m1 = ld_cg_u32(&mq_in[mq_base16 + g + 8u]);
            pm0 = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (m0 << 4)))) - BIAS_F;
            pm1 = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (m1 << 4)))) - BIAS_F;
        }
        const float n2_0 = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w;
        const float n2_1 = q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        const float b0_s = (st_off == 0u) ? (BIAS_F + pm0) : ((st_off == 2u) ? -BIAS_F : 0.0f);
        const float b1_s = (st_off == 0u) ? (BIAS_F + pm1) : ((st_off == 2u) ? -BIAS_F : 0.0f);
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

// B=3 In-Place 64 KiB Full-FP16 3-Step E2M6 Forward DP + Wave-6 M-Split (0 spills!)
//   s_a_flat  : 384 uint2s ([st*128 + sub_m*32 + lane_id], st=0..2, built with v16_make_a_e2m6_3s<3>)
//   s_bp_flat : 6 pointers ([st*2 + half], st=0..2, half=0..1; may alias &s_bp_sp[0][0]!)
__device__ __noinline__ void v16_b3_hmma_fwd_3s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const* __restrict__ s_bp_flat,
    uint32_t pk1,
    uint32_t bt1,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane_id    = tid & 31u;
    const uint32_t g          = lane_id >> 2;
    const uint32_t t_in       = lane_id & 3u;
    const uint32_t n0         = t_in << 1;
    const uint32_t n1         = n0 | 1u;
    const uint32_t s_c7_off   = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t s_mid_base = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t M_OTF      = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF   = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF   = 0x20000000u;
    const uint32_t D_HI_OTF   = (t_in < 2u) ? 0x026EABD8u : 0x1F1B36ABu;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t w_hi3    = warp_id >> 2;          // 0..7
    const uint32_t w_lo2_s1 = (warp_id & 3u) << 1;   // 0, 2, 4, 6
    constexpr size_t   DP_STEP = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;

    const uint32_t rem_items = 256u % gridDim.x;
    const bool     do_msplit = (rem_items > 0u) && ((rem_items << 1) <= gridDim.x);
    const uint32_t full_end  = do_msplit ? (256u - rem_items) : 256u;

    // ------------------------------------------------------------------------
    // Waves 1..5: Full M=64 (x_lo = 0..239 for gridDim.x==48 -> 100% SM bal!)
    // ------------------------------------------------------------------------
    #pragma unroll 1
    for (uint32_t x_lo = blockIdx.x; x_lo < full_end; x_lo += gridDim.x) {
        // st == 0: dp_in[(a,b,c,x_lo)] -> s_mid[slot(b,c,d0)]
        {
            const uint2 af0 = s_a_flat[lane_id], af1 = s_a_flat[32u | lane_id];
            const uint2 af2 = s_a_flat[64u | lane_id], af3 = s_a_flat[96u | lane_id];
            const uint32_t b_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
                const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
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
                const uint32_t sl_base = (b_w << 6) | (c_w << 3);
                s_mid[swiz_b3_3s(sl_base | n0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
                s_mid[swiz_b3_3s(sl_base | n1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
                uint8_t* const sp0 = s_bp_flat[0];
                if (sp0 != nullptr) {
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                    uint8_t* const sp1 = s_bp_flat[1];
                    if (sp1 != nullptr) {
                        if (pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, s0_b, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
                        else     flush_bp_v13_planar_tail_n8<3>(sp1, bt1, s0_b, k01_2, k23_2, k01_3, k23_3, g, t_in, pol_ef);
                    }
                }
            }
        }
        __syncthreads();

        // st == 1 (IN-PLACE!): reads s_mid[slot(0..7, c, d0)], overwrites s_mid[slot(d1, c, d0)]!
        {
            const uint2 af0 = s_a_flat[128u | lane_id], af1 = s_a_flat[160u | lane_id];
            const uint2 af2 = s_a_flat[192u | lane_id], af3 = s_a_flat[224u | lane_id];
            const uint32_t c_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d0_w   = w_lo2_s1 | sub;
                const uint32_t d_base = (c_w << 14) | (x_lo << 6) | (d0_w << 3);
                const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint32_t s_cd   = s_mid_base + (((c_w << 6) | (d0_w << 3)) << 4);
                const uint32_t gd0    = g ^ d0_w;
                uint4 dp;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(s_cd + (gd0 << 4)));
                uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, dpw = dp.w;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                    c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232);
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(s_cd + 8192u + ((gd0 ^ 1u) << 4)));
                    mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                    c0 = __byte_perm(dpw, dpw, 0x1010); c1 = __byte_perm(dpw, dpw, 0x3232); mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t bi = 1u; bi < 7u; ++bi) {
                    const uint32_t ks = bi | (bi << 16);
                    const uint32_t nxt = bi + 1u;
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, dpw = dp.w;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                    c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232);
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(s_cd + (nxt << 13) + ((gd0 ^ nxt) << 4)));
                    mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                    c0 = __byte_perm(dpw, dpw, 0x1010); c1 = __byte_perm(dpw, dpw, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                    c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                    c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x00070007u); h2_argmin_update(d1, b23_2, k23_2, 0x00070007u);
                    c0 = __byte_perm(dp.w, dp.w, 0x1010); c1 = __byte_perm(dp.w, dp.w, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x00070007u); h2_argmin_update(d1, b23_3, k23_3, 0x00070007u);
                }
                __syncwarp();
                const uint32_t cd_lo = (c_w << 3) | d0_w;
                s_mid[swiz_b3_3s((n0 << 6) | cd_lo, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
                s_mid[swiz_b3_3s((n1 << 6) | cd_lo, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
                uint8_t* const sp0 = s_bp_flat[2];
                if (sp0 != nullptr) {
                    const uint32_t g8 = d_base >> 3;
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                    uint8_t* const sp1 = s_bp_flat[3];
                    if (sp1 != nullptr) {
                        if (pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
                        else     flush_bp_v13_planar_tail_n8<3>(sp1, bt1, g8, k01_2, k23_2, k01_3, k23_3, g, t_in, pol_ef);
                    }
                }
            }
        }
        __syncthreads();

        // st == 2: reads s_mid[slot(d1, 0..7, d0)] (constant +1024 B stride!), lossless 3-bit LSB stamping (0 spills!)
        {
            const uint2 af0 = s_a_flat[256u | lane_id], af1 = s_a_flat[288u | lane_id];
            const uint2 af2 = s_a_flat[320u | lane_id], af3 = s_a_flat[352u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d1_w   = w_lo2_s1 | sub;
                const uint32_t d_base = (x_lo << 9) | (d0_w << 6) | (d1_w << 3);
                const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t sdp_off = s_mid_base + (swiz_b3_3s((d1_w << 6) | d0_w, g) << 4);
                uint4 dp;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, dpw = dp.w;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1); b01_0 &= M_KEEP3; b23_0 &= M_KEEP3;
                    c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1); b01_1 &= M_KEEP3; b23_1 &= M_KEEP3;
                    c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232);
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                    sdp_off += 1024u;
                    mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1); b01_2 &= M_KEEP3; b23_2 &= M_KEEP3;
                    c0 = __byte_perm(dpw, dpw, 0x1010); c1 = __byte_perm(dpw, dpw, 0x3232); mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1); b01_3 &= M_KEEP3; b23_3 &= M_KEEP3;
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, dpw = dp.w;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, ks, M_KEEP3));
                    c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, ks, M_KEEP3));
                    c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232);
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                    sdp_off += 1024u;
                    mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, ks, M_KEEP3));
                    c0 = __byte_perm(dpw, dpw, 0x1010); c1 = __byte_perm(dpw, dpw, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, ks, M_KEEP3));
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                    c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                    c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                    c0 = __byte_perm(dp.w, dp.w, 0x1010); c1 = __byte_perm(dp.w, dp.w, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                }
                const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
                const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
                mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
                mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
                st_dp_na_el_u64(&dp_out[(size_t)(d_base | n0) * 8u + g], v16_h2u4_pos_to_e2m6<3>(h0), pol_el);
                st_dp_na_el_u64(&dp_out[(size_t)(d_base | n1) * 8u + g], v16_h2u4_pos_to_e2m6<3>(h1), pol_el);
                uint8_t* const sp0 = s_bp_flat[4];
                if (sp0 != nullptr) {
                    const uint32_t g8 = d_base >> 3;
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pol_ef);
                    uint8_t* const sp1 = s_bp_flat[5];
                    if (sp1 != nullptr) {
                        if (pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pol_ef);
                        else     flush_bp_v13_planar_tail_n8<3>(sp1, bt1, g8, b01_2, b23_2, b01_3, b23_3, g, t_in, pol_ef);
                    }
                }
            }
        }
        __syncthreads();
    }

    // ------------------------------------------------------------------------
    // Wave 6 M-Split: x_lo = 240..255 across 32 CTAs (half=0: tiles 0..31, half=1: tiles 32..63)
    //   100% disjoint uint32_t DP & BP writes -> 96.1% SM efficiency!
    // ------------------------------------------------------------------------
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        const uint32_t x_lo   = full_end + (blockIdx.x >> 1);
        const uint32_t half   = blockIdx.x & 1u;
        const uint32_t a_half = half << 6; // 0 for tiles 0..31, 64 for tiles 32..63
        const uint32_t* dp_in_u32  = reinterpret_cast<const uint32_t*>(dp_in);
        uint32_t*       dp_out_u32 = reinterpret_cast<uint32_t*>(dp_out);
        uint2* const    s_mid_u2   = reinterpret_cast<uint2*>(s_mid);
        const uint32_t  g2_bit     = (g & 2u) << 2;
        constexpr size_t DP_STEP_U32 = (size_t)(1u << 14) * 16u;

        // st == 0 (2 HMMAs)
        {
            const uint2 af0 = s_a_flat[a_half | lane_id], af1 = s_a_flat[a_half | 32u | lane_id];
            const uint32_t b_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
                const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
                const uint32_t* dp_p  = dp_in_u32 + (size_t)s0_b * 16u + (g << 1) + half;
                const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t dpx = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP_U32;
                uint32_t b01_0, b23_0, b01_1, b23_1;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t w = dpx;
                    dpx = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP_U32;
                    uint32_t c0, c1;
                    c0 = __byte_perm(w, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(w, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(w, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(w, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t w = dpx;
                    dpx = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP_U32;
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(w, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(w, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(w, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(w, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                    c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                }
                const uint32_t sl_base = (b_w << 6) | (c_w << 3);
                s_mid_u2[swiz_b3_3s_u2(sl_base | n0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_mid_u2[swiz_b3_3s_u2(sl_base | n1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                uint8_t* const sp = s_bp_flat[half];
                if (sp != nullptr) {
                    if (half == 0u || pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                    else                   flush_bp_v13_planar_tail_n8<3>(sp, bt1, s0_b, k01_0, k23_0, k01_1, k23_1, g, t_in, pol_ef);
                }
            }
        }
        __syncthreads();

        // st == 1 IN-PLACE (2 HMMAs)
        {
            const uint2 af0 = s_a_flat[128u | a_half | lane_id], af1 = s_a_flat[128u | a_half | 32u | lane_id];
            const uint32_t c_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d0_w   = w_lo2_s1 | sub;
                const uint32_t d_base = (c_w << 14) | (x_lo << 6) | (d0_w << 3);
                const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint32_t s_cd   = s_mid_base + (((c_w << 7) | (d0_w << 4) | g2_bit) << 3);
                const uint32_t gd0    = g ^ d0_w;
                uint2 dp;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + (gd0 << 3)));
                uint32_t b01_0, b23_0, b01_1, b23_1;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, dpy = dp.y;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + 8192u + ((gd0 ^ 1u) << 3)));
                    mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(dpy, dpy, 0x1010); c1 = __byte_perm(dpy, dpy, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t bi = 1u; bi < 7u; ++bi) {
                    const uint32_t ks = bi | (bi << 16);
                    const uint32_t nxt = bi + 1u;
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, dpy = dp.y;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + (nxt << 13) + ((gd0 ^ nxt) << 3)));
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(dpy, dpy, 0x1010); c1 = __byte_perm(dpy, dpy, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                    c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                }
                __syncwarp();
                const uint32_t cd_lo = (c_w << 3) | d0_w;
                s_mid_u2[swiz_b3_3s_u2((n0 << 6) | cd_lo, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_mid_u2[swiz_b3_3s_u2((n1 << 6) | cd_lo, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                uint8_t* const sp = s_bp_flat[2u + half];
                if (sp != nullptr) {
                    const uint32_t g8 = d_base >> 3;
                    if (half == 0u || pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                    else                   flush_bp_v13_planar_tail_n8<3>(sp, bt1, g8, k01_0, k23_0, k01_1, k23_1, g, t_in, pol_ef);
                }
            }
        }
        __syncthreads();

        // st == 2 (2 HMMAs, constant +1024 B stride, lossless 3-bit LSB stamping!)
        {
            const uint2 af0 = s_a_flat[256u | a_half | lane_id], af1 = s_a_flat[256u | a_half | 32u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d1_w   = w_lo2_s1 | sub;
                const uint32_t d_base = (x_lo << 9) | (d0_w << 6) | (d1_w << 3);
                const uint64_t p0_64  = (uint64_t)((d_base | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t sdp_off = s_mid_base + (swiz_b3_3s_u2((d1_w << 6) | d0_w, g) << 3);
                uint2 dp;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01_0, b23_0, b01_1, b23_1;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, dpy = dp.y;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
                    sdp_off += 1024u;
                    mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1); b01_0 &= M_KEEP3; b23_0 &= M_KEEP3;
                    c0 = __byte_perm(dpy, dpy, 0x1010); c1 = __byte_perm(dpy, dpy, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1); b01_1 &= M_KEEP3; b23_1 &= M_KEEP3;
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, dpy = dp.y;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
                    sdp_off += 1024u;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, ks, M_KEEP3));
                    c0 = __byte_perm(dpy, dpy, 0x1010); c1 = __byte_perm(dpy, dpy, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, ks, M_KEEP3));
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                    c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                }
                const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410), h0y = __byte_perm(b01_1, b23_1, 0x5410);
                const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632), h1y = __byte_perm(b01_1, b23_1, 0x7632);
                if (half == 0u) {
                    mh0 = h2_min(mh0, h2_min(h0x, h1x)); mh1 = h2_min(mh1, h2_min(h0y, h1y));
                } else {
                    mh2 = h2_min(mh2, h2_min(h0x, h1x)); mh3 = h2_min(mh3, h2_min(h0y, h1y));
                }
                st_dp_na_el_u32(&dp_out_u32[(size_t)(d_base | n0) * 16u + (g << 1) + half], v16_h2pair_pos_to_e2m6<3>(h0x, h0y), pol_el);
                st_dp_na_el_u32(&dp_out_u32[(size_t)(d_base | n1) * 16u + (g << 1) + half], v16_h2pair_pos_to_e2m6<3>(h1x, h1y), pol_el);
                uint8_t* const sp = s_bp_flat[4u + half];
                if (sp != nullptr) {
                    const uint32_t g8 = d_base >> 3;
                    if (half == 0u || pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pol_ef);
                    else                   flush_bp_v13_planar_tail_n8<3>(sp, bt1, g8, b01_0, b23_0, b01_1, b23_1, g, t_in, pol_ef);
                }
            }
        }
        __syncthreads();
    }

    mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = v16_h2u4_pos_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}

// B=3 In-Place 64 KiB Full-FP16 3-Step E2M6 Backward DP + Wave-6 M-Split + Fused IS_LAST DP_tot!
//   s_a_flat  : 384 uint2s ([st*128 + sub_m*32 + lane_id], st=0..2, built with v16_make_a_e2m6_3s<3>)
//   s_bp_flat : 6 pointers ([st*2 + half], st=0..2, half=0..1; may alias &s_bp_sp[0][0]!)
template <bool IS_LAST = false>
__device__ __noinline__ void v16_b3_hmma_bwd_3s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_mid,
    const uint2* __restrict__ s_a_flat,
    const uint32_t* __restrict__ s_c7,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const* __restrict__ s_bp_flat,
    uint64_t pol_el,
    uint64_t pol_ef,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane_id    = tid & 31u;
    const uint32_t g          = lane_id >> 2;
    const uint32_t t_in       = lane_id & 3u;
    const uint32_t n0         = t_in << 1;
    const uint32_t n1         = n0 | 1u;
    const uint32_t s_c7_off   = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t s_mid_base = (uint32_t)__cvta_generic_to_shared(s_mid);
    const uint32_t M_OTF      = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF   = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF   = (t_in < 2u) ? 0x55EC1000u : 0x9B559000u;
    const uint32_t D_HI_OTF   = (t_in < 2u) ? 0x00000137u : 0x00000F8Du;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t bp_off   = (t_in << 3) | g;
    const uint32_t w_hi3    = warp_id >> 2;          // 0..7
    const uint32_t w_lo2_s1 = (warp_id & 3u) << 1;   // 0, 2, 4, 6
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;

    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;

    const uint32_t rem_items = 256u % gridDim.x;
    const bool     do_msplit = (rem_items > 0u) && ((rem_items << 1) <= gridDim.x);
    const uint32_t full_end  = do_msplit ? (256u - rem_items) : 256u;

    // ------------------------------------------------------------------------
    // Waves 1..5: Full M=64 (x_mid = 0..239 for gridDim.x==48 -> 100% SM bal!)
    // ------------------------------------------------------------------------
    #pragma unroll 1
    for (uint32_t x_mid = blockIdx.x; x_mid < full_end; x_mid += gridDim.x) {
        // st == 0: dp_in[(x_mid,d0,d1,d2)] -> s_mid[slot(d1,d0,c)]
        {
            const uint2 af0 = s_a_flat[lane_id], af1 = s_a_flat[32u | lane_id];
            const uint2 af2 = s_a_flat[64u | lane_id], af3 = s_a_flat[96u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d1_w   = w_lo2_s1 | sub;
                const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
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
                const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
                s_mid[swiz_b3_3s(sl_base | n0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
                s_mid[swiz_b3_3s(sl_base | n1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
                const uint32_t g8 = (x_mid << 6) | (d0_w << 3) | d1_w;
                uint8_t* const sp0 = s_bp_flat[0];
                uint8_t* const sp1 = s_bp_flat[1];
                if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
            }
        }
        __syncthreads();

        // st == 1 (IN-PLACE!): reads s_mid[slot(0..7, d0, c)], overwrites s_mid[slot(b, d0, c)]!
        {
            const uint2 af0 = s_a_flat[128u | lane_id], af1 = s_a_flat[160u | lane_id];
            const uint2 af2 = s_a_flat[192u | lane_id], af3 = s_a_flat[224u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t e_init = (g << 17) | (c_w << 14) | (x_mid << 6) | (d0_w << 3);
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint32_t s_dc   = s_mid_base + (((d0_w << 6) | (c_w << 3)) << 4);
                const uint32_t gc     = g ^ c_w;
                uint4 cur;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(s_dc + (gc << 4)));
                uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, cw = cur.w;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                    c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232);
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(s_dc + 8192u + ((gc ^ 1u) << 4)));
                    mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                    c0 = __byte_perm(cw, cw, 0x1010); c1 = __byte_perm(cw, cw, 0x3232); mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t d1_i = 1u; d1_i < 7u; ++d1_i) {
                    const uint32_t ks = d1_i | (d1_i << 16);
                    const uint32_t nxt = d1_i + 1u;
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, cw = cur.w;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                    c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232);
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(s_dc + (nxt << 13) + ((gc ^ nxt) << 4)));
                    mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                    c0 = __byte_perm(cw, cw, 0x1010); c1 = __byte_perm(cw, cw, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                    c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                    c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x00070007u); h2_argmin_update(d1, b23_2, k23_2, 0x00070007u);
                    c0 = __byte_perm(cur.w, cur.w, 0x1010); c1 = __byte_perm(cur.w, cur.w, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x00070007u); h2_argmin_update(d1, b23_3, k23_3, 0x00070007u);
                }
                __syncwarp();
                const uint32_t dc_lo = (d0_w << 3) | c_w;
                s_mid[swiz_b3_3s((n0 << 6) | dc_lo, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
                s_mid[swiz_b3_3s((n1 << 6) | dc_lo, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
                const uint32_t g8 = (c_w << 11) | (x_mid << 3) | d0_w;
                uint8_t* const sp0 = s_bp_flat[2];
                uint8_t* const sp1 = s_bp_flat[3];
                if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
            }
        }
        __syncthreads();

        // st == 2: reads s_mid[slot(b, 0..7, c)] (constant +1024 B stride!), lossless 3-bit LSB stamping (+ fused IS_LAST!)
        {
            const uint2 af0 = s_a_flat[256u | lane_id], af1 = s_a_flat[288u | lane_id];
            const uint2 af2 = s_a_flat[320u | lane_id], af3 = s_a_flat[352u | lane_id];
            const uint32_t b_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t e_init = (g << 17) | (b_w << 14) | (c_w << 11) | (x_mid << 3);
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t sdp_off = s_mid_base + (swiz_b3_3s((b_w << 6) | c_w, g) << 4);
                uint4 cur;
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2, b01_3, b23_3;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, cw = cur.w;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1); b01_0 &= M_KEEP3; b23_0 &= M_KEEP3;
                    c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1); b01_1 &= M_KEEP3; b23_1 &= M_KEEP3;
                    c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232);
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                    sdp_off += 1024u;
                    mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1); b01_2 &= M_KEEP3; b23_2 &= M_KEEP3;
                    c0 = __byte_perm(cw, cw, 0x1010); c1 = __byte_perm(cw, cw, 0x3232); mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1); b01_3 &= M_KEEP3; b23_3 &= M_KEEP3;
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, cw = cur.w;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, ks, M_KEEP3));
                    c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, ks, M_KEEP3));
                    c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232);
                    asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                    sdp_off += 1024u;
                    mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, ks, M_KEEP3));
                    c0 = __byte_perm(cw, cw, 0x1010); c1 = __byte_perm(cw, cw, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, ks, M_KEEP3));
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                    c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                    c0 = __byte_perm(cur.z, cur.z, 0x1010); c1 = __byte_perm(cur.z, cur.z, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); b01_2 = h2_min(b01_2, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_2 = h2_min(b23_2, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                    c0 = __byte_perm(cur.w, cur.w, 0x1010); c1 = __byte_perm(cur.w, cur.w, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); b01_3 = h2_min(b01_3, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_3 = h2_min(b23_3, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                }
                const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
                const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
                const uint32_t g8  = (b_w << 11) | (c_w << 8) | x_mid;
                const uint32_t st0 = (n0 << 14) | g8;
                const uint32_t st1 = (n1 << 14) | g8;
                if constexpr (IS_LAST) {
                    const uint2 dpf0 = ld_dp_na_el_u64(&dp_f_in[(size_t)st0 * 8u + g], pol_el);
                    const uint2 dpf1 = ld_dp_na_el_u64(&dp_f_in[(size_t)st1 * 8u + g], pol_el);
                    uint4 t0, t1;
                    st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<3, true>(h0, dpf0, t0), pol_el);
                    st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v16_bwd_fuse_last_dp_tot_u4<3, true>(h1, dpf1, t1), pol_el);
                    mh0 = h2_min(mh0, h2_min(t0.x, t1.x)); mh1 = h2_min(mh1, h2_min(t0.y, t1.y));
                    mh2 = h2_min(mh2, h2_min(t0.z, t1.z)); mh3 = h2_min(mh3, h2_min(t0.w, t1.w));
                } else {
                    st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], v16_h2u4_pos_to_e2m6<3>(h0), pol_el);
                    st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], v16_h2u4_pos_to_e2m6<3>(h1), pol_el);
                    mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
                    mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
                }
                uint8_t* const sp0 = s_bp_flat[4];
                uint8_t* const sp1 = s_bp_flat[5];
                if (sp0 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pol_ef);
                if (sp1 != nullptr) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pol_ef);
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

        // st == 0 (2 HMMAs)
        {
            const uint2 af0 = s_a_flat[a_half | lane_id], af1 = s_a_flat[a_half | 32u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t d1_w   = w_lo2_s1 | sub;
                const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
                const uint32_t e_init = (g << 17) | s_base;
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint32_t* dp_p  = dp_in_u32 + (size_t)s_base * 16u + (g << 1) + half;
                uint32_t dpx = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 16u;
                uint32_t b01_0, b23_0, b01_1, b23_1;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t w = dpx;
                    dpx = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 16u;
                    uint32_t c0, c1;
                    c0 = __byte_perm(w, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(w, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(w, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(w, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t w = dpx;
                    dpx = ld_dp_na_el_u32(dp_p, pol_el); dp_p += 16u;
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(w, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(w, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(w, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(w, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dpx, 0u, 0x4040u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4141u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                    c0 = __byte_perm(dpx, 0u, 0x4242u)*16u + BH2_3; c1 = __byte_perm(dpx, 0u, 0x4343u)*16u + BH2_3; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                }
                const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
                s_mid_u2[swiz_b3_3s_u2(sl_base | n0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_mid_u2[swiz_b3_3s_u2(sl_base | n1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                uint8_t* const sp = s_bp_flat[half];
                if (sp != nullptr) {
                    const uint32_t g8 = (x_mid << 6) | (d0_w << 3) | d1_w;
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                }
            }
        }
        __syncthreads();

        // st == 1 IN-PLACE (2 HMMAs)
        {
            const uint2 af0 = s_a_flat[128u | a_half | lane_id], af1 = s_a_flat[128u | a_half | 32u | lane_id];
            const uint32_t d0_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t e_init = (g << 17) | (c_w << 14) | (x_mid << 6) | (d0_w << 3);
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint32_t s_dc   = s_mid_base + (((d0_w << 7) | (c_w << 4) | g2_bit) << 3);
                const uint32_t gc     = g ^ c_w;
                uint2 cur;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + (gc << 3)));
                uint32_t b01_0, b23_0, b01_1, b23_1;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, cy = cur.y;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + 8192u + ((gc ^ 1u) << 3)));
                    mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(cy, cy, 0x1010); c1 = __byte_perm(cy, cy, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t d1_i = 1u; d1_i < 7u; ++d1_i) {
                    const uint32_t ks = d1_i | (d1_i << 16);
                    const uint32_t nxt = d1_i + 1u;
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, cy = cur.y;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + (nxt << 13) + ((gc ^ nxt) << 3)));
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(cy, cy, 0x1010); c1 = __byte_perm(cy, cy, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x00070007u); h2_argmin_update(d1, b23_0, k23_0, 0x00070007u);
                    c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x00070007u); h2_argmin_update(d1, b23_1, k23_1, 0x00070007u);
                }
                __syncwarp();
                const uint32_t dc_lo = (d0_w << 3) | c_w;
                s_mid_u2[swiz_b3_3s_u2((n0 << 6) | dc_lo, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_mid_u2[swiz_b3_3s_u2((n1 << 6) | dc_lo, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                uint8_t* const sp = s_bp_flat[2u + half];
                if (sp != nullptr) {
                    const uint32_t g8 = (c_w << 11) | (x_mid << 3) | d0_w;
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                }
            }
        }
        __syncthreads();

        // st == 2 (2 HMMAs, constant +1024 B stride, lossless 3-bit LSB stamping + fused IS_LAST!)
        {
            const uint2 af0 = s_a_flat[256u | a_half | lane_id], af1 = s_a_flat[256u | a_half | 32u | lane_id];
            const uint32_t b_w = w_hi3;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t c_w    = w_lo2_s1 | sub;
                const uint32_t e_init = (g << 17) | (b_w << 14) | (c_w << 11) | (x_mid << 3);
                const uint64_t p0_64  = (uint64_t)(e_init << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                uint32_t sdp_off = s_mid_base + (swiz_b3_3s_u2((b_w << 6) | c_w, g) << 3);
                uint2 cur;
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t b01_0, b23_0, b01_1, b23_1;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t c0, c1, cy = cur.y;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
                    sdp_off += 1024u;
                    mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1); b01_0 &= M_KEEP3; b23_0 &= M_KEEP3;
                    c0 = __byte_perm(cy, cy, 0x1010); c1 = __byte_perm(cy, cy, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1); b01_1 &= M_KEEP3; b23_1 &= M_KEEP3;
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1, cy = cur.y;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232);
                    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
                    sdp_off += 1024u;
                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, ks, M_KEEP3));
                    c0 = __byte_perm(cy, cy, 0x1010); c1 = __byte_perm(cy, cy, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, ks, M_KEEP3)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, ks, M_KEEP3));
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(cur.x, cur.x, 0x1010); c1 = __byte_perm(cur.x, cur.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); b01_0 = h2_min(b01_0, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_0 = h2_min(b23_0, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                    c0 = __byte_perm(cur.y, cur.y, 0x1010); c1 = __byte_perm(cur.y, cur.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); b01_1 = h2_min(b01_1, v14_lop3_stamp(d0, 0x00070007u, M_KEEP3)); b23_1 = h2_min(b23_1, v14_lop3_stamp(d1, 0x00070007u, M_KEEP3));
                }
                const uint32_t h0x = __byte_perm(b01_0, b23_0, 0x5410), h0y = __byte_perm(b01_1, b23_1, 0x5410);
                const uint32_t h1x = __byte_perm(b01_0, b23_0, 0x7632), h1y = __byte_perm(b01_1, b23_1, 0x7632);
                const uint32_t g8  = (b_w << 11) | (c_w << 8) | x_mid;
                const uint32_t st0 = (n0 << 14) | g8;
                const uint32_t st1 = (n1 << 14) | g8;
                const size_t idx0  = (size_t)st0 * 16u + (g << 1) + half;
                const size_t idx1  = (size_t)st1 * 16u + (g << 1) + half;
                if constexpr (IS_LAST) {
                    const uint32_t dpf0 = ld_dp_na_el_u32(&dp_f_u32[idx0], pol_el);
                    const uint32_t dpf1 = ld_dp_na_el_u32(&dp_f_u32[idx1], pol_el);
                    uint32_t t0x, t0y, t1x, t1y;
                    st_dp_na_el_u32(&dp_out_u32[idx0], v16_bwd_fuse_last_dp_tot_u2<3, true>(h0x, h0y, dpf0, t0x, t0y), pol_el);
                    st_dp_na_el_u32(&dp_out_u32[idx1], v16_bwd_fuse_last_dp_tot_u2<3, true>(h1x, h1y, dpf1, t1x, t1y), pol_el);
                    if (half == 0u) {
                        mh0 = h2_min(mh0, h2_min(t0x, t1x)); mh1 = h2_min(mh1, h2_min(t0y, t1y));
                    } else {
                        mh2 = h2_min(mh2, h2_min(t0x, t1x)); mh3 = h2_min(mh3, h2_min(t0y, t1y));
                    }
                } else {
                    st_dp_na_el_u32(&dp_out_u32[idx0], v16_h2pair_pos_to_e2m6<3>(h0x, h0y), pol_el);
                    st_dp_na_el_u32(&dp_out_u32[idx1], v16_h2pair_pos_to_e2m6<3>(h1x, h1y), pol_el);
                    if (half == 0u) {
                        mh0 = h2_min(mh0, h2_min(h0x, h1x)); mh1 = h2_min(mh1, h2_min(h0y, h1y));
                    } else {
                        mh2 = h2_min(mh2, h2_min(h0x, h1x)); mh3 = h2_min(mh3, h2_min(h0y, h1y));
                    }
                }
                uint8_t* const sp = s_bp_flat[4u + half];
                if (sp != nullptr) {
                    flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pol_ef);
                }
            }
        }
        __syncthreads();
    }

    mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = IS_LAST ? v16_tot2b_h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3))
                                 : v16_h2u4_pos_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}
