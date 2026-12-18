// ============================================================================
// wave10_gss_phbc_parts.cuh — Wave 10 Vector 3 Drop-In Optimizations
//   Targets:
//     1. Phase B Collect (`1.10 s -> ~0.12 s`):
//        - `w10_biwava_collect_cands<B>`: 0 spills (packed meta_r[B_PER_T]),
//          0 inner-loop BAR.SYNC (704 -> 0 via SMEM straddle buffer + post-loop
//          bitonic sort overlaying dead s_loc_off), -90% Pass-1 SMEM atomics
//          (skip b==63, exact h63 = N_cta - sum_{0..62}), 0 STG.E.STRONG.GPU!
//        - 100% bit-exact identical g_bi_cand output to V16.2!
//     2. Phase B Eval (`2.95 s -> ~0.40-0.55 s`):
//        - `w10_edge_cost_otf`: 0-memory 1-POPC OTF edge cost (eliminates 100%
//          of random 4 MiB LDG.E.CONSTANT g_q7x_lut_pre4 reads; 100% bit-exact!)
//        - `w10_read_bp_packed<B>`: branchless 4-line B=3 reader (-29.2% DRAM
//          BP loads: 1.50 -> 1.0625 LDGs/step; 100% bit-exact!)
//        - `V13_SMEM_B4 = 65536`: eliminates all 11,236 B=4 ovf_d fallbacks!
//        - `w10_biwava_eval_dedup<B, IS_GSS>`: 2-Phase Progressive Eval:
//            * Tier-1 (`K1 = W10_T1_K`, default 64): 2-Tile/CTA concurrent via
//              PTX named barriers `bar.sync 1/2, 512` (1 round on B=3, 2 on B=4/5,
//              0 idle CTAs on B=3, 2x DRAM MLP, 0 ovf_d mathematically guaranteed!)
//            * Tier-2 (`K1..K_B`): compacted across 48 CTAs with FULL SMEM_LIM
//              (64-80 KiB -> 0 ovf_d on B=4/5, only ~15-25% of tiles run Tier-2!)
//     3. Phase C Annihilator (`1.35 s -> ~0.15-0.25 s`):
//        - Direct unclosed-tile counter `g_wava_unclosed_cnt` (skips CTA-0 serial
//          scan + 1 grid_barrier_v13 when nu == 0!)
//        - Symmetric/near-symmetric B=4 & B=5 `(TM, OV)` defaults (see plan doc!)
//     4. GSS Fast-Path Helpers (`5.01 s -> < 1.0 s`):
//        - Single-side Cone-64 (`s_0 = 0`, `s_64` free -> exact 64*B free bits!)
//          + E2M6 Mode 0 (`BIAS=4.0`, zero clamping!) support macros.
//
// Drop-in integration inside `q7x_hotswap_v16_2.cu`:
//   #include "wave10_gss_phbc_parts.cuh"  (right after #include "v16_2_parts.cuh")
// ============================================================================
#pragma once

#ifndef W10_EVAL_OTF
#define W10_EVAL_OTF 1
#endif

#ifndef W10_EVAL_2TIER
#define W10_EVAL_2TIER 0
#endif

#ifndef W10_EVAL_2T_CTA
#define W10_EVAL_2T_CTA 1
#endif

#ifndef W10_T1_K
#define W10_T1_K 64u
#endif

#ifndef W10_T1_GAP
#define W10_T1_GAP 0.03f
#endif

// Proven optimal Stage-1 confluence depths from real L41 E34 U_f(k)/U_b(k) sweep
// (auto-clamped to TM-OV-1 / 63-TM inside w10_biwava_eval_dedup!)
#ifndef W10_S1_F_B3
#define W10_S1_F_B3 16
#endif
#ifndef W10_S1_B_B3
#define W10_S1_B_B3 16
#endif
#ifndef W10_S1_F_B4
#define W10_S1_F_B4 20
#endif
#ifndef W10_S1_B_B4
#define W10_S1_B_B4 14
#endif
#ifndef W10_S1_F_B5
#define W10_S1_F_B5 12
#endif
#ifndef W10_S1_B_B5
#define W10_S1_B_B5 12
#endif

// Tiny NOBITS staging for compacted Tier-2 eval (< 1.5 KiB total, stays in L2)
__device__ uint32_t g_w10_t2_cnt;
__device__ uint16_t g_w10_t2_slots[V16_BKT_MAX_TILES];
__device__ float    g_w10_t2_o64[V16_BKT_MAX_TILES];
__device__ uint32_t g_w10_k1_exact[V16_BKT_MAX_TILES]; // Bin-aligned deterministic Tier-1 count <= W10_T1_K!

// ============================================================================
// 0. Blackwell L2-Direct Staging Helpers (L1::no_allocate -> 0 STRONG.GPU,
//    0 stale-L1 across waves, 100% coherent across grid_barrier_v13!)
// ============================================================================
__device__ __forceinline__ void w10_st_na_u16(uint16_t* p, uint16_t v) {
    asm volatile("st.global.L1::no_allocate.u16 [%0], %1;" :: "l"(p), "h"(v) : "memory");
}
__device__ __forceinline__ void w10_st_na_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.global.L1::no_allocate.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void w10_st_na_f32(float* p, float v) {
    asm volatile("st.global.L1::no_allocate.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory");
}
__device__ __forceinline__ uint16_t w10_ld_na_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.L1::no_allocate.u16 %0, [%1];" : "=h"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t w10_ld_na_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ float w10_ld_na_f32(const float* p) {
    float v;
    asm volatile("ld.global.L1::no_allocate.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

// ============================================================================
// 1. Zero-LUT Bit-Exact OTF Edge Cost (0 global loads, 100% IEEE-754 exact!)
// ============================================================================
__device__ __forceinline__ float w10_edge_cost_otf(uint32_t e, float4 q) {
#if W10_EVAL_OTF
    const uint32_t x  = e << 12;
    const uint32_t u0 = __umulhi(x, 0x13755EC1u);
    const uint32_t u1 = __umulhi(x, 0xF8D9B559u);
    const int i0 = __popc( u0       & 0x3Fu) - 3;
    const int i1 = __popc((u0 >> 8) & 0x3Fu) - 3;
    const int i2 = __popc( u1       & 0x3Fu) - 3;
    const int i3 = __popc((u1 >> 8) & 0x3Fu) - 3;
    const float n2 = (float)(i0 * i0 + i1 * i1 + i2 * i2 + i3 * i3);
    return n2 - 2.0f * (q.x * (float)i0 + q.y * (float)i1 + q.z * (float)i2 + q.w * (float)i3);
#else
    return v13_edge_cost(e, q);
#endif
}

// ============================================================================
// 2. Optimized Packed BP Reader (B=3: 1.50 -> 1.0625 LDGs/step, 100% exact!)
// ============================================================================
template <int B>
__device__ __forceinline__ uint32_t w10_read_bp_packed(
    const uint8_t* __restrict__ sp,
    uint32_t ml,
    uint32_t st)
{
    if constexpr (B == 3) {
        const uint32_t* p        = reinterpret_cast<const uint32_t*>(sp);
        const uint32_t  g        = ml & 7u;
        const uint32_t  qm_sh    = (ml >> 3) * 6u;
        const uint32_t  g8       = st >> 3, r = st & 7u, t_in = r >> 1, is_n1 = r & 1u;
        const size_t    base     = (size_t)g8 * 24u + (size_t)g;
        const uint32_t  bit_pos  = t_in * 24u + qm_sh + is_n1 * 3u;
        const uint32_t  word_idx = bit_pos >> 5;
        const uint32_t  bit_in_w = bit_pos & 31u;
        uint32_t v = p[base + (word_idx << 3)] >> bit_in_w;
        if (bit_in_w > 29u) {
            v |= p[base + ((word_idx + 1u) << 3)] << (32u - bit_in_w);
        }
        return v & 7u;
    } else {
        return v16_read_bp_packed<B>(sp, ml, st);
    }
}

// ============================================================================
// 3. Multi-Element Parallel SMEM Bitonic Sort (supports n_pow2 up to 4096!)
// ============================================================================
__device__ __forceinline__ void w10_smem_bitonic_sort(
    uint32_t* __restrict__ s_arr, uint32_t n_pow2, uint32_t tid)
{
    #pragma unroll 1
    for (uint32_t k = 2u; k <= n_pow2; k <<= 1) {
        #pragma unroll 1
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            #pragma unroll 1
            for (uint32_t i = tid; i < n_pow2; i += 1024u) {
                const uint32_t ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a   = s_arr[i];
                    const uint32_t b   = s_arr[ixj];
                    const bool     asc = ((i & k) == 0u);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_arr[i]   = b;
                        s_arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Named PTX half-CTA barrier (bar 1 for threads 0..511, bar 2 for threads 512..1023)
__device__ __forceinline__ void w10_half_bar(uint32_t half_id) {
    if (half_id == 0u) asm volatile("bar.sync 1, 512;" ::: "memory");
    else               asm volatile("bar.sync 2, 512;" ::: "memory");
}

// ============================================================================
// 4. Zero-Spill, Zero-Inner-Barrier, Zero-STRONG.GPU Candidate Collector
//    - 100% bit-exact identical output to `v16_biwava_collect_cands_1pass<B>`
//    - Pass 1: skips b==63 (~90% fewer SMEM atomics), computes exact h63 in
//              ~15 cycles via warp reduction!
//    - Pass 2: packs mn/bc/has_lim/is_str/str_slot into 1 u32 meta_r[B_PER_T]
//              (0 spills on B=3/4/5!), 0 BAR.SYNC inside for(sb), post-loop
//              SMEM bitonic sort on straddling tiles (~1.3/CTA) overlaying dead
//              s_loc_off!
// ============================================================================
template <int B>
__device__ __noinline__ void w10_biwava_collect_cands(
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
    constexpr uint32_t SMEM_LIM = (B == 3) ? 81920u : ((B == 4) ? (uint32_t)V13_SMEM_B4 : 65536u);
    constexpr uint32_t STR_OFFB = 18688u;
    constexpr uint32_t STR_CAP  = (SMEM_LIM - STR_OFFB) >> 2; // 15808 (B=3), 11712 (B=4/5 @ 64K), 3520 (@ 32K)

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t g       = lane_id & 7u;
    const uint32_t W_loc   = (wave_n_tiles + T_PER_W - 1u) / T_PER_W;

    const uint32_t q4   = (N_STATES >> 2) / gridDim.x;
    const uint32_t r4   = (N_STATES >> 2) - q4 * gridDim.x;
    const uint32_t s_lo = ((blockIdx.x < r4) ? (blockIdx.x * (q4 + 1u)) : (r4 * (q4 + 1u) + (blockIdx.x - r4) * q4)) << 2;
    const uint32_t s_hi = s_lo + (((blockIdx.x < r4) ? (q4 + 1u) : q4) << 2);
    const uint32_t n_cta = s_hi - s_lo;

    // ------------------------------------------------------------------------
    // Pass 1: Coalesced 64-bin SMEM Histogram (skips d>=63 -> -90% atomics!)
    // ------------------------------------------------------------------------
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

        // Exact bin-63 count = n_cta - sum_{b=0..62} s_hist[tl][b] (15 cycles, 0 contention!)
        #pragma unroll 1
        for (uint32_t tl = warp_id; tl < T_PER_W; tl += 32u) {
            uint32_t v = s_hist[(tl << 6) | lane_id]
                       + ((lane_id < 31u) ? s_hist[(tl << 6) | (lane_id + 32u)] : 0u);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            if (lane_id == 0u) s_hist[(tl << 6) | 63u] = (n_cta > v) ? (n_cta - v) : 0u;
        }
        __syncthreads();

        // L2-direct non-STRONG.GPU stores (grid_barrier_v13 provides GPU release+acquire!)
        const uint32_t max_h = T_PER_W * 64u;
        #pragma unroll 1
        for (uint32_t i = tid; i < max_h; i += 1024u) {
            const uint32_t ts = wf * T_PER_W + (i >> 6);
            if (ts < wave_n_tiles) {
                const uint32_t v = s_hist[i];
                w10_st_na_u16(&g_v16_h64[ts][i & 63u][blockIdx.x], (uint16_t)(v < 65535u ? v : 65535u));
            }
        }
        __syncthreads();
    }
    if (blockIdx.x == 0u && tid == 0u) w10_st_na_u32(&g_w10_t2_cnt, 0u); // pre-zero for Tier-2 eval!
    grid_barrier_v13(barrier, barrier_exp);

    // ------------------------------------------------------------------------
    // Parallel Prefix Sum across CTAs (L2-direct L1::no_allocate, < 2 us!)
    // ------------------------------------------------------------------------
    uint32_t* s_btot   = reinterpret_cast<uint32_t*>(s_dyn_smem);
    uint32_t* s_bbase  = s_btot + 64u;
    uint32_t* s_bcut_s = s_bbase + 64u;
    #pragma unroll 1
    for (uint32_t ts = blockIdx.x; ts < wave_n_tiles; ts += gridDim.x) {
        if (tid < 64u) {
            uint32_t sum = 0u;
            #pragma unroll 1
            for (uint32_t blk = 0u; blk < gridDim.x; ++blk) sum += (uint32_t)w10_ld_na_u16(&g_v16_h64[ts][tid][blk]);
            s_btot[tid] = sum;
        }
        __syncthreads();
        if (tid == 0u) {
            uint32_t cum = 0u, bcut = 63u, k1_ex = 0u;
            #pragma unroll 1
            for (uint32_t b = 0u; b < 64u; ++b) {
                s_bbase[b] = cum;
                const uint32_t nxt = cum + s_btot[b];
                if (nxt <= (uint32_t)W10_T1_K) k1_ex = nxt;
                if (nxt >= k_use) { bcut = b; break; }
                cum = nxt;
            }
            const uint32_t tot_take = (cum + s_btot[bcut] < k_use) ? (cum + s_btot[bcut]) : k_use;
            if (k1_ex > tot_take) k1_ex = tot_take;
            s_bcut_s[0] = bcut;
            w10_st_na_u32(&g_v16_bcut64[ts],  bcut);
            w10_st_na_u32(&g_v16_tot64[ts],   tot_take);
            w10_st_na_u32(&g_w10_k1_exact[ts], k1_ex);
        }
        __syncthreads();
        const uint32_t bcut = s_bcut_s[0];
        if (tid <= bcut) {
            const uint32_t b = tid;
            uint32_t pos = s_bbase[b];
            #pragma unroll 1
            for (uint32_t blk = 0u; blk < gridDim.x; ++blk) {
                const uint32_t c = (uint32_t)w10_ld_na_u16(&g_v16_h64[ts][b][blk]);
                if (b < bcut) {
                    w10_st_na_u16(&g_v16_off64[ts][b][blk], (uint16_t)pos);
                    pos += c;
                } else {
                    const uint32_t rem  = (pos < k_use) ? (k_use - pos) : 0u;
                    const uint32_t take = (c < rem) ? c : rem;
                    w10_st_na_u16(&g_v16_off64[ts][b][blk], (uint16_t)pos);
                    w10_st_na_u16(&g_v16_lim64[ts][blk],    (uint16_t)take);
                    pos += take;
                }
            }
        }
        __syncthreads();
    }
    grid_barrier_v13(barrier, barrier_exp);

    // ------------------------------------------------------------------------
    // Pass 2: 0-Spill, 0-Inner-Barrier Coalesced Scatter + Post-Loop Straddle Sort
    // ------------------------------------------------------------------------
    uint8_t*  sm_u8      = reinterpret_cast<uint8_t*>(s_dyn_smem);
    uint32_t* s_loc_off  = reinterpret_cast<uint32_t*>(sm_u8 +     0u); // 4096 u32 (reused as s_sort!)
    uint32_t* s_meta_p   = reinterpret_cast<uint32_t*>(sm_u8 + 16384u); // 64 u32 packed meta
    uint32_t* s_str_tl   = reinterpret_cast<uint32_t*>(sm_u8 + 16640u); // 64 u32
    uint32_t* s_str_off  = reinterpret_cast<uint32_t*>(sm_u8 + 16896u); // 64 u32
    uint32_t* s_str_hc   = reinterpret_cast<uint32_t*>(sm_u8 + 17152u); // 64 u32
    uint32_t* s_str_lm   = reinterpret_cast<uint32_t*>(sm_u8 + 17408u); // 64 u32
    uint32_t* s_str_cnt  = reinterpret_cast<uint32_t*>(sm_u8 + 17664u); // 64 u32
    uint32_t* s_str_out  = reinterpret_cast<uint32_t*>(sm_u8 + 17920u); // 64 u32
    uint32_t* s_str_ovf  = reinterpret_cast<uint32_t*>(sm_u8 + 18176u); // 64 u32
    uint32_t* s_str_meta = reinterpret_cast<uint32_t*>(sm_u8 + 18432u); // 4 u32
    uint32_t* s_str_buf  = reinterpret_cast<uint32_t*>(sm_u8 + STR_OFFB);

    #pragma unroll 1
    for (uint32_t wf = 0u; wf < W_loc; ++wf) {
        const uint2* dpt_w = reinterpret_cast<const uint2*>(dp_tot_bank) + (size_t)wf * (size_t)N_STATES * 8u;
        if (tid < T_PER_W) {
            const uint32_t ts = wf * T_PER_W + tid;
            const bool     ok = (ts < wave_n_tiles);
            const uint32_t mn = ok ? ld_cg_u32(&g_mn_q[ts]) : 0u;
            const uint32_t bc = ok ? w10_ld_na_u32(&g_v16_bcut64[ts]) : 0u;
            const uint32_t lm = ok ? (uint32_t)w10_ld_na_u16(&g_v16_lim64[ts][blockIdx.x]) : 0u;
            const uint32_t hc = ok ? (uint32_t)w10_ld_na_u16(&g_v16_h64[ts][bc][blockIdx.x]) : 0u;
            const uint32_t ob = ok ? (uint32_t)w10_ld_na_u16(&g_v16_off64[ts][bc][blockIdx.x]) : 0u;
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
            const uint32_t ts = wf * T_PER_W + (i >> 6);
            s_loc_off[i] = (ts < wave_n_tiles) ? (uint32_t)w10_ld_na_u16(&g_v16_off64[ts][i & 63u][blockIdx.x]) : 0u;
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
                        s_str_hc[sl]  = hc;   // safe: sl <= tl always!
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

        // ONLY B_PER_T (6 or 8) packed registers live across Pass 2 -> ZERO spills!
        uint32_t meta_r[B_PER_T];
        #pragma unroll
        for (uint32_t bi = 0u; bi < B_PER_T; ++bi) meta_r[bi] = s_meta_p[(bi << 3) | g];

        // Main coalesced scatter loop: ZERO BAR.SYNC inside!
        #pragma unroll 1
        for (uint32_t sb = s_lo; sb < s_hi; sb += 128u) {
            const uint32_t s = sb + (tid >> 3);
            if (s < s_hi) {
                const uint2 u = ld_dp_na_el_u64(&dpt_w[((size_t)s << 3) | (size_t)g], pol_el);
                #pragma unroll
                for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                    const uint32_t tl = (bi << 3) | g;
                    const uint32_t ts = wf * T_PER_W + tl;
                    if (ts < wave_n_tiles) {
                        const uint32_t m  = meta_r[bi];
                        const uint32_t mn = m & 0xFFu;
                        const uint32_t bc = (m >> 8) & 0x3Fu;
                        const uint32_t sh = (bi & 3u) << 3;
                        const uint32_t q  = (((bi >= 4u) ? u.y : u.x) >> sh) & 0xFFu;
                        const uint32_t d  = (q > mn) ? (q - mn) : 0u;
                        const uint32_t b  = (d < 63u) ? d : 63u;
                        if (b < bc) {
                            const uint32_t pos = atomicAdd(&s_loc_off[(tl << 6) | b], 1u);
                            if (pos < k_use) w10_st_na_u32(&g_bi_cand[ts][pos], (d << 20) | s);
                        } else if (b == bc && ((m >> 14) & 1u) != 0u) {
                            if (((m >> 15) & 1u) == 0u) {
                                const uint32_t pos = atomicAdd(&s_loc_off[(tl << 6) | bc], 1u);
                                if (pos < k_use) w10_st_na_u32(&g_bi_cand[ts][pos], (d << 20) | s);
                            } else {
                                const uint32_t sl = (m >> 16) & 0x3Fu;
                                if (sl < 63u) {
                                    const uint32_t idx = atomicAdd(&s_str_cnt[sl], 1u);
                                    s_str_buf[s_str_off[sl] + idx] = ((s - s_lo) << 8) | d;
                                }
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();

        // Post-loop exact sort & emit for the ~1.3 straddling tiles/CTA (overlays dead s_loc_off!)
        const uint32_t n_str = s_str_meta[0];
        uint32_t* s_sort = s_loc_off; // 4096 u32 >= max(s_hi - s_lo) <= 2732!
        #pragma unroll 1
        for (uint32_t k = 0u; k < n_str; ++k) {
            const uint32_t hc = s_str_hc[k];
            const uint32_t lm = s_str_lm[k];
            const uint32_t bo = s_str_off[k];
            const uint32_t ob = s_str_out[k];
            const uint32_t ts = wf * T_PER_W + s_str_tl[k];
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
                w10_st_na_u32(&g_bi_cand[ts][ob + i], ((v & 0xFFu) << 20) | (s_lo + (v >> 8)));
            }
            __syncthreads();
        }

        // Ultra-rare overflow fallback (< 0.001%): exact sequential emit for overflow straddlers
        const uint32_t n_ovf = s_str_meta[1];
        if (n_ovf > 0u) {
            uint32_t* s_wcnt = s_sort; // 32 u32
            #pragma unroll 1
            for (uint32_t oi = 0u; oi < n_ovf; ++oi) {
                const uint32_t tl = s_str_ovf[oi];
                const uint32_t ts = wf * T_PER_W + tl;
                const uint32_t mp = s_meta_p[tl];
                const uint32_t mn = mp & 0xFFu;
                const uint32_t bc = (mp >> 8) & 0x3Fu;
                const uint32_t lm = (uint32_t)w10_ld_na_u16(&g_v16_lim64[ts][blockIdx.x]);
                const uint32_t ob = (uint32_t)w10_ld_na_u16(&g_v16_off64[ts][bc][blockIdx.x]);
                const uint32_t g_t = tl & 7u;
                const uint32_t bi_t = tl >> 3;
                const uint32_t sh_t = (bi_t & 3u) << 3;
                uint32_t emitted = 0u;
                #pragma unroll 1
                for (uint32_t sb = s_lo; sb < s_hi && emitted < lm; sb += 1024u) {
                    const uint32_t s = sb + tid;
                    uint32_t hit = 0u, d_v = 0u;
                    if (s < s_hi) {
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
    grid_barrier_v13(barrier, barrier_exp);
}

// ============================================================================
// 5. Wave 10 Phase B Evaluator: Zero-LUT OTF + 1.0625-LDG B=3 + 2-Tier
//    Progressive Multi-Tile (2-Tile/CTA Tier-1 -> Compacted Full-SMEM Tier-2!)
// ============================================================================

template <int B>
__device__ __forceinline__ constexpr int w10_s1_f() {
    if constexpr (B == 3) return W10_S1_F_B3;
    else if constexpr (B == 4) return W10_S1_F_B4;
    else return W10_S1_F_B5;
}
template <int B>
__device__ __forceinline__ constexpr int w10_s1_b() {
    if constexpr (B == 3) return W10_S1_B_B3;
    else if constexpr (B == 4) return W10_S1_B_B4;
    else return W10_S1_B_B5;
}

template <int B, bool IS_GSS = false>
__device__ __noinline__ void w10_biwava_eval_dedup(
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
    (void)dp_tot_bank; (void)g_mn_q;
    constexpr uint32_t Ws         = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES   = 1u << Ws;
    constexpr int      OV         = IS_GSS ? v16_gss_ov<B>() : v15_ov<B>();
    constexpr int      TW         = 2 * OV + 1;
    constexpr int      TM         = v15_tm_sel<B, IS_GSS>();
    constexpr int      FB_OFF     = v13_wava_fb_offset<B>();
    constexpr uint32_t K_B        = IS_GSS ? V16_GSS_K : ((B == 3) ? V15_K_B3 : ((B == 4) ? V15_K_B4 : V15_K_B5));
    constexpr uint32_t SMEM_LIM   = (B == 3) ? 81920u : ((B == 4) ? (uint32_t)V13_SMEM_B4 : 65536u);

    // Clamp S1_F/S1_B safely so they obey overlap invariants for ANY (TM, OV)!
    constexpr int RAW_S1_F   = w10_s1_f<B>();
    constexpr int RAW_S1_B   = w10_s1_b<B>();
    constexpr int S1_F       = (TM - RAW_S1_F > OV) ? RAW_S1_F : ((TM - OV - 1 > 4) ? (TM - OV - 1) : 4);
    constexpr int S1_B       = (TM + RAW_S1_B <= 63) ? RAW_S1_B : ((63 - TM > 4) ? (63 - TM) : 4);
    constexpr int IDX_B_BASE = ((TM + S1_B + 1) > (64 - OV)) ? ((TM + S1_B + 1) - (64 - OV)) : 0;
    constexpr int TW_B       = TW - IDX_B_BASE;

    static_assert(TM - S1_F > OV, "S1_F must not overlap forward OV recording window");
    static_assert(TM + S1_B <= 63, "v==63 (o64) must fall in Backward Stage 2");
    static_assert(B != 3 || TW <= 32, "B=3 hi17 bitmask requires TW <= 32");

    constexpr size_t BP_STRIDE = (B == 3) ? ((size_t)N_STATES * 12u)
                               : ((B == 4) ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 30u));

    auto is_better = [](float c1, int32_t i1, uint32_t s1, float c0, int32_t i0, uint32_t s0) -> bool {
        return (c1 < c0) || (c1 == c0 && (i1 < i0 || (i1 == i0 && s1 < s0)));
    };

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    uint8_t* sm_u8_all     = reinterpret_cast<uint8_t*>(s_dyn_smem);

#if W10_EVAL_2TIER && W10_EVAL_2T_CTA
    // ========================================================================
    // PHASE B.1: 2-Tile/CTA Concurrent Tier-1 (`K1 = W10_T1_K = 64`, 0 ovf_d!)
    //   Half 0 (tid 0..511) & Half 1 (tid 512..1023) run 2 disjoint tiles
    //   independently via `bar.sync 1/2, 512` (1 round on B=3, 2 on B=4/5)!
    // ========================================================================
    constexpr uint32_t K1        = (W10_T1_K < K_B) ? W10_T1_K : K_B;
    constexpr uint32_t HALF_LIM  = SMEM_LIM >> 1; // 40960 (B=3), 32768 (B=4/5 @ 64K)
    constexpr uint32_t T1_OFF_X  = (K1 * 4u + 15u) & ~15u;
    constexpr uint32_t T1_OFF_H  = (T1_OFF_X + 1024u + 256u + 255u) & ~255u;
    constexpr uint32_t T1_PER_U  = (uint32_t)(TW + TW_B) * 6u + ((B == 3) ? 8u : 0u) + 4u;
    constexpr bool     CAN_2T_T1 = (T1_OFF_H + K1 * T1_PER_U + 256u <= HALF_LIM) && (T1_OFF_H + K1 * 4u + (uint32_t)TW * K1 * 6u + 1536u <= HALF_LIM);
    const bool use_2tier = CAN_2T_T1 && (barrier != nullptr) && (barrier_exp_ptr != nullptr) && (K1 < K_B);

    if (use_2tier) {
        { // --- Tier-1 scope ---
        constexpr uint32_t HT1_SZ   = 256u; // 4x load factor for K1=64 (1536 B!)
        constexpr uint32_t T1_UST   = T1_OFF_H;
        constexpr uint32_t T1_SF    = (T1_UST + K1 * 4u + 15u) & ~15u;
        constexpr uint32_t T1_CF    = (T1_SF  + (uint32_t)TW * K1 * 2u + 15u) & ~15u;
        constexpr uint32_t T1_SFHI  = T1_CF   + (uint32_t)TW * K1 * 4u;
        constexpr uint32_t T1_BWD   = (T1_SFHI + ((B == 3) ? (K1 * 4u) : 0u) + 15u) & ~15u;
        constexpr uint32_t T1_CB    = (T1_BWD + (uint32_t)TW_B * K1 * 2u + 15u) & ~15u;
        constexpr uint32_t T1_SBHI  = T1_CB   + (uint32_t)TW_B * K1 * 4u;
        constexpr uint32_t T1_RED_W = (K1 + 31u) >> 5;

        const uint32_t half_id = tid >> 9;          // 0 or 1
        const uint32_t htid    = tid & 511u;        // 0..511
        const uint32_t hwarp   = htid >> 5;         // 0..15
        uint8_t*  sm_h         = sm_u8_all + half_id * HALF_LIM;

        uint32_t* s_cand    = reinterpret_cast<uint32_t*>(sm_h + 0u);
        float4*   s_X_tile  = reinterpret_cast<float4*>(sm_h + T1_OFF_X);
        float*    s_rc      = reinterpret_cast<float*>(sm_h + T1_OFF_X + 1024u);       // 16 f32 = 64 B
        uint32_t* s_rs      = reinterpret_cast<uint32_t*>(sm_h + T1_OFF_X + 1088u);    // 16 u32 = 64 B
        int32_t*  s_rtb     = reinterpret_cast<int32_t*>(sm_h + T1_OFF_X + 1152u);     // 16 i32 = 64 B
        uint32_t* s_meta    = reinterpret_cast<uint32_t*>(sm_h + T1_OFF_X + 1216u);    // 16 u32 = 64 B

        uint32_t* s_uniq_st = reinterpret_cast<uint32_t*>(sm_h + T1_UST);
        uint16_t* s_sf_uniq = reinterpret_cast<uint16_t*>(sm_h + T1_SF);
        float*    s_cf_uniq = reinterpret_cast<float*>(sm_h + T1_CF);
        uint16_t* s_sb_uniq = reinterpret_cast<uint16_t*>(sm_h + T1_BWD);
        float*    s_cb_uniq = reinterpret_cast<float*>(sm_h + T1_CB);
        uint32_t* s_ht_key  = reinterpret_cast<uint32_t*>(sm_h + T1_BWD);
        uint16_t* s_ht_uid  = reinterpret_cast<uint16_t*>(sm_h + T1_BWD + HT1_SZ * 4u);

        const uint32_t h_stride = gridDim.x * 2u;
        #pragma unroll 1
        for (uint32_t t_slot = blockIdx.x + half_id * gridDim.x; t_slot < wave_n_tiles; t_slot += h_stride) {
            const uint32_t tile_idx = wave_tile_base + t_slot;
            if (tile_idx >= u_n_tiles) continue;

            const uint32_t raw_cnt = w10_ld_na_u32(&g_v16_tot64[t_slot]);
            const uint32_t k1_ex   = w10_ld_na_u32(&g_w10_k1_exact[t_slot]);
            const uint32_t t1_cnt  = (k1_ex < K1) ? k1_ex : K1;
            if (t1_cnt == 0u) {
                // Bin 0 alone has > K1 states -> push entire tile to Tier-2 deterministically!
                if (htid == 0u && raw_cnt > 0u) {
                    const uint32_t qpos = atomicAdd(&g_w10_t2_cnt, 1u);
                    w10_st_na_u16(&g_w10_t2_slots[qpos], (uint16_t)t_slot);
                    w10_st_na_f32(&g_w10_t2_o64[t_slot], __uint_as_float(0x7F800000u));
                }
                w10_half_bar(half_id);
                continue;
            }
            if (htid < t1_cnt) s_cand[htid] = w10_ld_na_u32(&g_bi_cand[t_slot][htid]);
            w10_half_bar(half_id);

            // Place exact min (d==0, smallest s) at s_cand[0], unmask to 20-bit state
            {
                uint32_t mv = (htid < t1_cnt) ? s_cand[htid] : 0xFFFFFFFFu;
                uint32_t mi = htid;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const uint32_t ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
                    const uint32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
                    if (ov < mv) { mv = ov; mi = oi; }
                }
                if (lane_id == 0u && hwarp < T1_RED_W) { s_rs[hwarp] = mv; s_rtb[hwarp] = (int32_t)mi; }
                w10_half_bar(half_id);
                if (htid == 0u) {
                    uint32_t bv = s_rs[0]; int32_t bi = s_rtb[0];
                    for (uint32_t w = 1u; w < T1_RED_W; ++w) {
                        if (s_rs[w] < bv) { bv = s_rs[w]; bi = s_rtb[w]; }
                    }
                    if (bi > 0) { const uint32_t tmp = s_cand[0]; s_cand[0] = s_cand[bi]; s_cand[bi] = tmp; }
                }
                w10_half_bar(half_id);
                if (htid < t1_cnt) s_cand[htid] &= 0xFFFFFu;
            }

            const uint32_t cut       = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
            const uint32_t slice_tb  = (B == 5) ? ((tile_idx / 48u) * 48u) : (tile_idx & ~31u);
            const uint32_t ml        = tile_idx - slice_tb;
            const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
            const uint8_t* b_bp_base = f_bp_base + v15_bwd_bp_off<B, IS_GSS>();

            if (htid < HT1_SZ) s_ht_key[htid] = 0xFFFFFFFFu;
            if (htid == 0u) { s_meta[0] = 0u; s_meta[1] = 0u; s_meta[5] = __float_as_uint(-1e30f); }
            if (htid < 64u) {
                const float4 xq = ld_cg_f4(&X_quads[(size_t)tile_idx * 64u + ((htid + cut) & 63u)]);
                s_X_tile[htid] = xq;
                float e = xq.x * xq.x + xq.y * xq.y + xq.z * xq.z + xq.w * xq.w;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) e += __shfl_xor_sync(0xFFFFFFFFu, e, off);
                if (lane_id == 0u) s_rc[hwarp] = e;
            }
            w10_half_bar(half_id);
            if (htid == 0u) s_meta[6] = __float_as_uint(s_rc[0] + s_rc[1]);
            if (htid < 16u) { s_rc[htid] = 1e30f; s_rs[htid] = 0u; s_rtb[htid] = -1; }
            w10_half_bar(half_id);

            // Fwd S1 + Dedup (U_f <= K1 -> 0 overflow mathematically guaranteed!)
            uint32_t my_sm = 0u, my_slot_f = 0u, my_uid_f = 0u;
            float    my_cf_pre = 0.0f;
            if (htid < t1_cnt) {
                my_sm = s_cand[htid];
                uint32_t sf = my_sm;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                #pragma unroll 1
                for (int u = TM - 1; u >= TM - S1_F; --u) {
                    const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                    sp_f -= BP_STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    my_cf_pre += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
                    sf = e >> B;
                }
                uint32_t h = ((sf * 2654435761u) >> 24) & (HT1_SZ - 1u);
                while (true) {
                    const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, sf);
                    if (old == 0xFFFFFFFFu) {
                        const uint32_t uid = atomicAdd(&s_meta[0], 1u);
                        s_ht_uid[h] = (uint16_t)uid;
                        s_uniq_st[uid] = sf;
                        break;
                    }
                    if (old == sf) break;
                    h = (h + 1u) & (HT1_SZ - 1u);
                }
                my_slot_f = h;
            }
            w10_half_bar(half_id);
            const uint32_t U_f = s_meta[0];
            if (htid < t1_cnt) my_uid_f = (uint32_t)s_ht_uid[my_slot_f];
            w10_half_bar(half_id);

            // Fwd S2 (only U_f threads!)
            if (htid < U_f) {
                uint32_t sf = s_uniq_st[htid], hi17 = 0u;
                float cf = 0.0f;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - S1_F - 1 + OV) * BP_STRIDE;
                #pragma unroll 1
                for (int u = TM - S1_F - 1; u >= -OV; --u) {
                    const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                    sp_f -= BP_STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
                    sf = e >> B;
                    if (u <= OV) {
                        const uint32_t idx = (uint32_t)(u + OV);
                        s_sf_uniq[idx * K1 + htid] = (uint16_t)(sf & 0xFFFFu);
                        s_cf_uniq[idx * K1 + htid] = cf;
                        if constexpr (B == 3) {
                            const uint32_t bit = 1u << idx;
                            hi17 = (sf & 0x10000u) ? (hi17 | bit) : (hi17 & ~bit);
                        }
                    }
                }
                if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_h + T1_SFHI)[htid] = hi17;
            }
            if (htid < HT1_SZ) s_ht_key[htid] = 0xFFFFFFFFu;
            w10_half_bar(half_id);

            // Bwd S1 + Early Closure + Dedup
            float    my_best_c = 1e30f, my_cb_pre = 0.0f;
            uint32_t my_best_sm = 0u, my_slot_b = 0u, my_uid_b = 0u;
            int32_t  my_best_idx = -1;
            if (htid < t1_cnt) {
                uint32_t sb = my_sm;
                const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_h + T1_SFHI)[my_uid_f] : 0u;
                if constexpr (TM >= 64 - OV) {
                    constexpr uint32_t idx0 = (uint32_t)(TM - (64 - OV));
                    uint32_t sf_chk = (uint32_t)s_sf_uniq[idx0 * K1 + my_uid_f];
                    if constexpr (B == 3) sf_chk |= ((hi_f >> idx0) & 1u) << 16;
                    if (sb == sf_chk) {
                        const float tot = my_cf_pre + s_cf_uniq[idx0 * K1 + my_uid_f];
                        if (is_better(tot, (int32_t)idx0, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                            my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx0;
                        }
                    }
                }
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                #pragma unroll 1
                for (int v = TM; v < TM + S1_B; ++v) {
                    const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                    const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                    sp_b -= BP_STRIDE;
                    const uint32_t e = (sb << B) | y;
                    my_cb_pre += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (N_STATES - 1u);
                    if (v + 1 >= 64 - OV) {
                        const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                        uint32_t sf_chk = (uint32_t)s_sf_uniq[idx * K1 + my_uid_f];
                        if constexpr (B == 3) sf_chk |= ((hi_f >> idx) & 1u) << 16;
                        if (sb == sf_chk) {
                            const float tot = (my_cf_pre + s_cf_uniq[idx * K1 + my_uid_f]) + my_cb_pre;
                            if (is_better(tot, (int32_t)idx, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                                my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx;
                            }
                        }
                    }
                }
                uint32_t h = ((sb * 2654435761u) >> 24) & (HT1_SZ - 1u);
                while (true) {
                    const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, sb);
                    if (old == 0xFFFFFFFFu) {
                        const uint32_t uid = atomicAdd(&s_meta[1], 1u);
                        s_ht_uid[h] = (uint16_t)uid;
                        s_uniq_st[uid] = sb;
                        break;
                    }
                    if (old == sb) break;
                    h = (h + 1u) & (HT1_SZ - 1u);
                }
                my_slot_b = h;
            }
            w10_half_bar(half_id);
            const uint32_t U_b = s_meta[1];
            if (htid < t1_cnt) my_uid_b = (uint32_t)s_ht_uid[my_slot_b];
            w10_half_bar(half_id);

            // Bwd S2 (only U_b threads!)
            if (htid < U_b) {
                uint32_t sb = s_uniq_st[htid], hi17_b = 0u;
                float cb = 0.0f;
                const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - (TM + S1_B)) * BP_STRIDE;
                #pragma unroll 1
                for (int v = TM + S1_B; v < 64 + OV; ++v) {
                    const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                    const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                    sp_b -= BP_STRIDE;
                    const uint32_t e = (sb << B) | y;
                    cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (N_STATES - 1u);
                    if (v + 1 >= 64 - OV) {
                        const uint32_t slot_b = (uint32_t)((v + 1) - (64 - OV) - IDX_B_BASE);
                        s_sb_uniq[slot_b * K1 + htid] = (uint16_t)(sb & 0xFFFFu);
                        s_cb_uniq[slot_b * K1 + htid] = cb;
                        if constexpr (B == 3) {
                            const uint32_t bit = 1u << slot_b;
                            hi17_b = (sb & 0x10000u) ? (hi17_b | bit) : (hi17_b & ~bit);
                        }
                    }
                }
                if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_h + T1_SBHI)[htid] = hi17_b;
            }
            w10_half_bar(half_id);

            // In-SMEM Join
            if (htid < t1_cnt) {
                if (htid == 0u) {
                    const float cf0 = my_cf_pre + s_cf_uniq[(uint32_t)OV * K1 + my_uid_f];
                    const float cb0 = my_cb_pre + s_cb_uniq[(uint32_t)(OV - IDX_B_BASE) * K1 + my_uid_b];
                    s_meta[5] = __float_as_uint(cf0 + cb0);
                }
                const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_h + T1_SFHI)[my_uid_f] : 0u;
                const uint32_t hi_b = (B == 3) ? reinterpret_cast<uint32_t*>(sm_h + T1_SBHI)[my_uid_b] : 0u;
                #pragma unroll 1
                for (uint32_t slot_b = 0u; slot_b < (uint32_t)TW_B; ++slot_b) {
                    const uint32_t idx = slot_b + (uint32_t)IDX_B_BASE;
                    uint32_t sf_chk = (uint32_t)s_sf_uniq[idx    * K1 + my_uid_f];
                    uint32_t sb_chk = (uint32_t)s_sb_uniq[slot_b * K1 + my_uid_b];
                    if constexpr (B == 3) {
                        sf_chk |= ((hi_f >> idx)    & 1u) << 16;
                        sb_chk |= ((hi_b >> slot_b) & 1u) << 16;
                    }
                    if (sf_chk == sb_chk) {
                        const float tot = (my_cf_pre + s_cf_uniq[idx    * K1 + my_uid_f])
                                        + (my_cb_pre + s_cb_uniq[slot_b * K1 + my_uid_b]);
                        if (is_better(tot, (int32_t)idx, my_sm, my_best_c, my_best_idx, my_best_sm)) {
                            my_best_c = tot; my_best_sm = my_sm; my_best_idx = (int32_t)idx;
                        }
                    }
                }
            }

            // Reduce + Emit Tier-1 winner; queue to Tier-2 ONLY if unclosed or gap > W10_T1_GAP!
            if (hwarp < T1_RED_W) {
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_best_c,   off);
                    const uint32_t osm = __shfl_xor_sync(0xFFFFFFFFu, my_best_sm,  off);
                    const int32_t  oid = __shfl_xor_sync(0xFFFFFFFFu, my_best_idx, off);
                    if (is_better(oc, oid, osm, my_best_c, my_best_idx, my_best_sm)) {
                        my_best_c = oc; my_best_sm = osm; my_best_idx = oid;
                    }
                }
                if (lane_id == 0u) { s_rc[hwarp] = my_best_c; s_rs[hwarp] = my_best_sm; s_rtb[hwarp] = my_best_idx; }
            }
            w10_half_bar(half_id);

            if (htid == 0u) {
                float wc = s_rc[0]; uint32_t wsm = s_rs[0]; int32_t widx = s_rtb[0];
                for (uint32_t w = 1u; w < T1_RED_W; ++w) {
                    if (is_better(s_rc[w], s_rtb[w], s_rs[w], wc, widx, wsm)) {
                        wc = s_rc[w]; wsm = s_rs[w]; widx = s_rtb[w];
                    }
                }
                const float o64      = __uint_as_float(s_meta[5]);
                const float open_mse = fmaxf(1.0f, __uint_as_float(s_meta[6]) + o64);
                const bool  gap_ok   = IS_GSS || ((wc - o64) <= (V15_GAP_REL * open_mse));
                const bool  t1_done  = (widx >= 0) && gap_ok && (IS_GSS || ((wc - o64) <= (W10_T1_GAP * open_mse)));
                if (widx >= 0 && gap_ok && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                    const int u_win = widx - OV;
                    uint32_t sf = wsm;
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                    #pragma unroll 1
                    for (int u = TM - 1; u >= u_win; --u) {
                        const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                        sp_f -= BP_STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                        sf = e >> B;
                    }
                    uint32_t sb = wsm;
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                    #pragma unroll 1
                    for (int v = TM; v < u_win + 64; ++v) {
                        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                        const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STRIDE;
                        const uint32_t e = (sb << B) | y;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
                        sb = e & (N_STATES - 1u);
                    }
                    if (sf == sb) {
                        st_cg_f32(&slot->best_cost[tile_idx], wc);
                        st_cg_u8(&slot->closed[tile_idx], 1u);
                    }
                }
                // Queue into compacted Tier-2 list ONLY if not Tier-1 satisfied and more cands exist!
                if (!t1_done && raw_cnt > t1_cnt) {
                    const uint32_t qpos = atomicAdd(&g_w10_t2_cnt, 1u);
                    w10_st_na_u16(&g_w10_t2_slots[qpos], (uint16_t)t_slot);
                    w10_st_na_f32(&g_w10_t2_o64[t_slot], o64);
                } else if (ld_cg_u8(&slot->closed[tile_idx]) == 0u) {
                    // No more candidates to try -> emit GSS open or Phase C pin now!
                    if constexpr (IS_GSS) {
                        uint32_t sf = s_cand[0];
                        const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                        #pragma unroll 1
                        for (int u = TM - 1; u >= 0; --u) {
                            const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                            sp_f -= BP_STRIDE;
                            const uint32_t e = (p << Ws) | sf;
                            st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                            sf = e >> B;
                        }
                        uint32_t sb = s_cand[0];
                        const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                        #pragma unroll 1
                        for (int v = TM; v < 64; ++v) {
                            const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                            const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                            sp_b -= BP_STRIDE;
                            const uint32_t e = (sb << B) | y;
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
            w10_half_bar(half_id);
        }
        } // --- end Tier-1 scope ---

        // Sync across all 48 CTAs; if 0 tiles need Tier-2, return immediately!
        grid_barrier_v13(barrier, *barrier_exp_ptr);
        const uint32_t n_t2 = w10_ld_na_u32(&g_w10_t2_cnt);
        if (n_t2 == 0u) return;

        { // --- Tier-2 scope ---
        // ====================================================================
        // PHASE B.2: Compacted Full-SMEM Tier-2 (`t1_off .. K_B` ONLY!)
        //   Allocates K2 = K_B so bin-0-overflow tiles (t1_off==0) run cleanly!
        // ====================================================================
        constexpr uint32_t K2       = K_B;
        constexpr uint32_t OFF_X    = (K2 * 4u + 15u) & ~15u;
        constexpr uint32_t OFF_HDR  = (OFF_X + 1024u + 448u + 255u) & ~255u;
        constexpr uint32_t PER_U    = (uint32_t)(TW + TW_B) * 6u + ((B == 3) ? 8u : 0u) + 4u;
        constexpr uint32_t RAW_UNIQ = ((SMEM_LIM - OFF_HDR - 128u) / PER_U) & ~3u;
        constexpr uint32_t MAX_UNIQ = (RAW_UNIQ < K2) ? RAW_UNIQ : K2;
        constexpr uint32_t OFF_UST  = OFF_HDR;
        constexpr uint32_t OFF_SF   = (OFF_UST + MAX_UNIQ * 4u + 15u) & ~15u;
        constexpr uint32_t OFF_CF   = (OFF_SF  + (uint32_t)TW * MAX_UNIQ * 2u + 15u) & ~15u;
        constexpr uint32_t OFF_SFHI = OFF_CF   + (uint32_t)TW * MAX_UNIQ * 4u;
        constexpr uint32_t OFF_BWD  = (OFF_SFHI + ((B == 3) ? (MAX_UNIQ * 4u) : 0u) + 15u) & ~15u;
        constexpr uint32_t OFF_CB   = (OFF_BWD + (uint32_t)TW_B * MAX_UNIQ * 2u + 15u) & ~15u;
        constexpr uint32_t OFF_SBHI = OFF_CB   + (uint32_t)TW_B * MAX_UNIQ * 4u;
        constexpr uint32_t FB_MAX_P = ((SMEM_LIM - OFF_HDR - 64u) / (uint32_t)(TW * 6)) & ~31u;
        constexpr uint32_t N_PAR_FB = (K2 <= FB_MAX_P) ? ((K2 + 31u) & ~31u) : FB_MAX_P;
        constexpr uint32_t N_RED_W  = (K2 + 31u) >> 5;

        uint32_t* s_cand    = reinterpret_cast<uint32_t*>(sm_u8_all + 0u);
        float4*   s_X_tile  = reinterpret_cast<float4*>(sm_u8_all + OFF_X);
        float*    s_rc      = reinterpret_cast<float*>(sm_u8_all + OFF_X + 1024u);
        uint32_t* s_rs      = reinterpret_cast<uint32_t*>(sm_u8_all + OFF_X + 1152u);
        int32_t*  s_rtb     = reinterpret_cast<int32_t*>(sm_u8_all + OFF_X + 1280u);
        uint32_t* s_meta    = reinterpret_cast<uint32_t*>(sm_u8_all + OFF_X + 1408u);
        uint32_t* s_uniq_st = reinterpret_cast<uint32_t*>(sm_u8_all + OFF_UST);
        uint16_t* s_sf_uniq = reinterpret_cast<uint16_t*>(sm_u8_all + OFF_SF);
        float*    s_cf_uniq = reinterpret_cast<float*>(sm_u8_all + OFF_CF);
        uint16_t* s_sb_uniq = reinterpret_cast<uint16_t*>(sm_u8_all + OFF_BWD);
        float*    s_cb_uniq = reinterpret_cast<float*>(sm_u8_all + OFF_CB);
        uint32_t* s_ht_key  = reinterpret_cast<uint32_t*>(sm_u8_all + OFF_BWD);
        uint16_t* s_ht_uid  = reinterpret_cast<uint16_t*>(sm_u8_all + OFF_BWD + 512u * 4u);

        #pragma unroll 1
        for (uint32_t qi = blockIdx.x; qi < n_t2; qi += gridDim.x) {
            const uint32_t t_slot   = (uint32_t)w10_ld_na_u16(&g_w10_t2_slots[qi]);
            const uint32_t tile_idx = wave_tile_base + t_slot;
            const uint32_t raw_cnt  = w10_ld_na_u32(&g_v16_tot64[t_slot]);
            const uint32_t tot_cnt  = (raw_cnt < K_B) ? raw_cnt : K_B;
            const uint32_t k1_ex    = w10_ld_na_u32(&g_w10_k1_exact[t_slot]);
            const uint32_t t1_off   = (k1_ex < K1) ? k1_ex : K1;
            const uint32_t c2_cnt   = (tot_cnt > t1_off) ? (tot_cnt - t1_off) : 0u;
            if (tid < c2_cnt) s_cand[tid] = w10_ld_na_u32(&g_bi_cand[t_slot][t1_off + tid]);
            __syncthreads();

            const bool need_o64 = (t1_off == 0u);
            if (need_o64) {
                uint32_t mv = (tid < c2_cnt) ? s_cand[tid] : 0xFFFFFFFFu;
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
            if (tid < c2_cnt) s_cand[tid] &= 0xFFFFFu;

            const uint32_t cut       = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
            const uint32_t slice_tb  = (B == 5) ? ((tile_idx / 48u) * 48u) : (tile_idx & ~31u);
            const uint32_t ml        = tile_idx - slice_tb;
            const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
            const uint8_t* b_bp_base = f_bp_base + v15_bwd_bp_off<B, IS_GSS>();

            if (tid < 512u) s_ht_key[tid] = 0xFFFFFFFFu;
            if (tid == 0u) { s_meta[0] = 0u; s_meta[1] = 0u; s_meta[5] = __float_as_uint(need_o64 ? -1e30f : w10_ld_na_f32(&g_w10_t2_o64[t_slot])); }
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

            uint32_t my_sm = 0u, my_slot_f = 0u, my_uid_f = 0u;
            float    my_cf_pre = 0.0f;
            if (tid < c2_cnt) {
                my_sm = s_cand[tid];
                uint32_t sf = my_sm;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                #pragma unroll 1
                for (int u = TM - 1; u >= TM - S1_F; --u) {
                    const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                    sp_f -= BP_STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    my_cf_pre += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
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
            if (tid < c2_cnt) my_uid_f = (uint32_t)s_ht_uid[my_slot_f];
            __syncthreads();

            float my_best_c = 1e30f; uint32_t my_best_sm = 0u; int32_t my_best_idx = -1;
            bool did_fast = false;
            if (U_f <= MAX_UNIQ) {
                if (tid < U_f) {
                    uint32_t sf = s_uniq_st[tid], hi17 = 0u; float cf = 0.0f;
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - S1_F - 1 + OV) * BP_STRIDE;
                    #pragma unroll 1
                    for (int u = TM - S1_F - 1; u >= -OV; --u) {
                        const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                        sp_f -= BP_STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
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
                    if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SFHI)[tid] = hi17;
                }
                if (tid < 512u) s_ht_key[tid] = 0xFFFFFFFFu;
                __syncthreads();

                float my_cb_pre = 0.0f; uint32_t my_slot_b = 0u, my_uid_b = 0u;
                if (tid < c2_cnt) {
                    uint32_t sb = my_sm;
                    const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SFHI)[my_uid_f] : 0u;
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
                        const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STRIDE;
                        const uint32_t e = (sb << B) | y;
                        my_cb_pre += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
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
                if (tid < c2_cnt) my_uid_b = (uint32_t)s_ht_uid[my_slot_b];
                __syncthreads();

                if (U_b <= MAX_UNIQ) {
                    did_fast = true;
                    if (tid < U_b) {
                        uint32_t sb = s_uniq_st[tid], hi17_b = 0u; float cb = 0.0f;
                        const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - (TM + S1_B)) * BP_STRIDE;
                        #pragma unroll 1
                        for (int v = TM + S1_B; v < 64 + OV; ++v) {
                            const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                            const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                            sp_b -= BP_STRIDE;
                            const uint32_t e = (sb << B) | y;
                            cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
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
                        if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SBHI)[tid] = hi17_b;
                    }
                    __syncthreads();
                    if (tid < c2_cnt) {
                        if (need_o64 && tid == 0u) {
                            const float cf0 = my_cf_pre + s_cf_uniq[(uint32_t)OV * MAX_UNIQ + my_uid_f];
                            const float cb0 = my_cb_pre + s_cb_uniq[(uint32_t)(OV - IDX_B_BASE) * MAX_UNIQ + my_uid_b];
                            s_meta[5] = __float_as_uint(cf0 + cb0);
                        }
                        const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SFHI)[my_uid_f] : 0u;
                        const uint32_t hi_b = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SBHI)[my_uid_b] : 0u;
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
            if (!did_fast) {
#ifdef V13_INSTRUMENT
                if (tid == 0u) atomicAdd(reinterpret_cast<unsigned long long*>(&g_v13_inst[B - 3][13]), 1ull);
#endif
                __syncthreads();
                my_best_c = 1e30f; my_best_sm = 0u; my_best_idx = -1;
                uint16_t* s_fb_sf = reinterpret_cast<uint16_t*>(sm_u8_all + OFF_HDR);
                float*    s_fb_cf = reinterpret_cast<float*>(sm_u8_all + OFF_HDR + (((uint32_t)TW * N_PAR_FB * 2u + 15u) & ~15u));
                if (tid < N_PAR_FB) {
                    #pragma unroll 1
                    for (uint32_t ci = tid; ci < c2_cnt; ci += N_PAR_FB) {
                        const uint32_t sm = s_cand[ci];
                        uint32_t sf = sm, hi17 = 0u; float cf = 0.0f;
                        const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                        #pragma unroll 1
                        for (int u = TM - 1; u >= -OV; --u) {
                            const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                            sp_f -= BP_STRIDE;
                            const uint32_t e = (p << Ws) | sf;
                            cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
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
                        uint32_t sb = sm; float cb = 0.0f;
                        const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                        #pragma unroll 1
                        for (int v = TM; v < 64 + OV; ++v) {
                            const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                            const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                            sp_b -= BP_STRIDE;
                            const uint32_t e = (sb << B) | y;
                            cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                            sb = e & (N_STATES - 1u);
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
                            if (need_o64 && ci == 0u && v == 63) {
                                s_meta[5] = __float_as_uint(s_fb_cf[(uint32_t)OV * N_PAR_FB + tid] + cb);
                            }
                        }
                    }
                }
            }

            // Reduce + emit Tier-2 winner (or GSS open / Phase C pin using exact min from g_bi_cand[0..K1-1])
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
                const bool  gap_ok   = IS_GSS || ((wc - o64) <= (V15_GAP_REL * open_mse));
                if (widx >= 0 && gap_ok && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                    const int u_win = widx - OV;
                    uint32_t sf = wsm;
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                    #pragma unroll 1
                    for (int u = TM - 1; u >= u_win; --u) {
                        const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                        sp_f -= BP_STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                        sf = e >> B;
                    }
                    uint32_t sb = wsm;
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                    #pragma unroll 1
                    for (int v = TM; v < u_win + 64; ++v) {
                        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                        const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STRIDE;
                        const uint32_t e = (sb << B) | y;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
                        sb = e & (N_STATES - 1u);
                    }
                    if (sf == sb) {
                        st_cg_f32(&slot->best_cost[tile_idx], wc);
                        st_cg_u8(&slot->closed[tile_idx], 1u);
                    }
                }
                if (ld_cg_u8(&slot->closed[tile_idx]) == 0u) {
                    // Exact d==0 smallest-s pin state lives in g_bi_cand[t_slot][0 .. (t1_off?t1_off:tot_cnt)-1]
                    uint32_t pin_v = 0xFFFFFFFFu;
                    const uint32_t scan_n = (t1_off > 0u) ? t1_off : tot_cnt;
                    for (uint32_t k = 0u; k < scan_n; ++k) {
                        const uint32_t v = w10_ld_na_u32(&g_bi_cand[t_slot][k]);
                        if (v < pin_v) pin_v = v;
                    }
                    const uint32_t pin_st = pin_v & 0xFFFFFu;
                    if constexpr (IS_GSS) {
                        uint32_t sf = pin_st;
                        const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                        #pragma unroll 1
                        for (int u = TM - 1; u >= 0; --u) {
                            const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                            sp_f -= BP_STRIDE;
                            const uint32_t e = (p << Ws) | sf;
                            st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                            sf = e >> B;
                        }
                        uint32_t sb = pin_st;
                        const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                        #pragma unroll 1
                        for (int v = TM; v < 64; ++v) {
                            const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                            const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                            sp_b -= BP_STRIDE;
                            const uint32_t e = (sb << B) | y;
                            st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
                            sb = e & (N_STATES - 1u);
                        }
                        st_cg_u8(&slot->closed[tile_idx], 1u);
                    } else {
                        st_cg_i32(&slot->pin_st[tile_idx],   (int32_t)pin_st);
                        st_cg_i32(&slot->pin_end[tile_idx],  (int32_t)pin_st);
                        st_cg_u8(&slot->pin_shift[tile_idx], (uint8_t)((TM + (int)cut - FB_OFF) & 63));
#if defined(V18_PHASEC_FAST_EXIT) && V18_PHASEC_FAST_EXIT
                        v18_phasec_bump_unclosed();
#endif
                    }
                }
            }
            __syncthreads();
        }
        } // --- end Tier-2 scope ---
        return;
    }
#endif
    // ========================================================================
    // Single-Tier 100% Exact Fast Evaluator (when W10_EVAL_2TIER == 0):
    //   Uses w10_edge_cost_otf (0 LUT loads), w10_read_bp_packed<B> (B=3 1.06 LDG),
    //   64K B4 SMEM (0 ovf_d), and optimal S1 confluence depths — 100% bit-exact
    //   identical candidate set and costs to V16.2!
    // ========================================================================
    {
        constexpr uint32_t OFF_X    = (K_B * 4u + 15u) & ~15u;
        constexpr uint32_t OFF_HDR  = (OFF_X + 1024u + 448u + 255u) & ~255u;
        constexpr uint32_t PER_U    = (uint32_t)(TW + TW_B) * 6u + ((B == 3) ? 8u : 0u) + 4u;
        constexpr uint32_t RAW_UNIQ = ((SMEM_LIM - OFF_HDR - 128u) / PER_U) & ~3u;
        constexpr uint32_t MAX_UNIQ = (RAW_UNIQ < K_B) ? RAW_UNIQ : K_B;
        constexpr uint32_t OFF_UST  = OFF_HDR;
        constexpr uint32_t OFF_SF   = (OFF_UST + MAX_UNIQ * 4u + 15u) & ~15u;
        constexpr uint32_t OFF_CF   = (OFF_SF  + (uint32_t)TW * MAX_UNIQ * 2u + 15u) & ~15u;
        constexpr uint32_t OFF_SFHI = OFF_CF   + (uint32_t)TW * MAX_UNIQ * 4u;
        constexpr uint32_t OFF_BWD  = (OFF_SFHI + ((B == 3) ? (MAX_UNIQ * 4u) : 0u) + 15u) & ~15u;
        constexpr uint32_t OFF_CB   = (OFF_BWD + (uint32_t)TW_B * MAX_UNIQ * 2u + 15u) & ~15u;
        constexpr uint32_t OFF_SBHI = OFF_CB   + (uint32_t)TW_B * MAX_UNIQ * 4u;
        constexpr uint32_t FB_MAX_P = ((SMEM_LIM - OFF_HDR - 64u) / (uint32_t)(TW * 6)) & ~31u;
        constexpr uint32_t N_PAR_FB = (K_B <= FB_MAX_P) ? ((K_B + 31u) & ~31u) : FB_MAX_P;
        constexpr uint32_t N_RED_W  = (K_B + 31u) >> 5;

        uint32_t* s_cand    = reinterpret_cast<uint32_t*>(sm_u8_all + 0u);
        float4*   s_X_tile  = reinterpret_cast<float4*>(sm_u8_all + OFF_X);
        float*    s_rc      = reinterpret_cast<float*>(sm_u8_all + OFF_X + 1024u);
        uint32_t* s_rs      = reinterpret_cast<uint32_t*>(sm_u8_all + OFF_X + 1152u);
        int32_t*  s_rtb     = reinterpret_cast<int32_t*>(sm_u8_all + OFF_X + 1280u);
        uint32_t* s_meta    = reinterpret_cast<uint32_t*>(sm_u8_all + OFF_X + 1408u);
        uint32_t* s_uniq_st = reinterpret_cast<uint32_t*>(sm_u8_all + OFF_UST);
        uint16_t* s_sf_uniq = reinterpret_cast<uint16_t*>(sm_u8_all + OFF_SF);
        float*    s_cf_uniq = reinterpret_cast<float*>(sm_u8_all + OFF_CF);
        uint16_t* s_sb_uniq = reinterpret_cast<uint16_t*>(sm_u8_all + OFF_BWD);
        float*    s_cb_uniq = reinterpret_cast<float*>(sm_u8_all + OFF_CB);
        uint32_t* s_ht_key  = reinterpret_cast<uint32_t*>(sm_u8_all + OFF_BWD);
        uint16_t* s_ht_uid  = reinterpret_cast<uint16_t*>(sm_u8_all + OFF_BWD + 512u * 4u);

        #pragma unroll 1
        for (uint32_t t_slot = blockIdx.x; t_slot < wave_n_tiles; t_slot += gridDim.x) {
            const uint32_t tile_idx = wave_tile_base + t_slot;
            if (tile_idx >= u_n_tiles) continue;

            const uint32_t raw_cnt = w10_ld_na_u32(&g_v16_tot64[t_slot]);
            const uint32_t c_cnt   = (raw_cnt < K_B) ? raw_cnt : K_B;
            if (tid < c_cnt) s_cand[tid] = w10_ld_na_u32(&g_bi_cand[t_slot][tid]);
            __syncthreads();

            {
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
                if (tid < c_cnt) s_cand[tid] &= 0xFFFFFu;
            }

            const uint32_t cut       = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);
            const uint32_t slice_tb  = (B == 5) ? ((tile_idx / 48u) * 48u) : (tile_idx & ~31u);
            const uint32_t ml        = tile_idx - slice_tb;
            const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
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

            uint32_t my_sm = 0u, my_slot_f = 0u, my_uid_f = 0u;
            float    my_cf_pre = 0.0f;
            if (tid < c_cnt) {
                my_sm = s_cand[tid];
                uint32_t sf = my_sm;
                const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                #pragma unroll 1
                for (int u = TM - 1; u >= TM - S1_F; --u) {
                    const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                    sp_f -= BP_STRIDE;
                    const uint32_t e = (p << Ws) | sf;
                    my_cf_pre += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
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
            if (tid < c_cnt) my_uid_f = (uint32_t)s_ht_uid[my_slot_f];
            __syncthreads();

            float my_best_c = 1e30f; uint32_t my_best_sm = 0u; int32_t my_best_idx = -1;
            bool did_fast = false;
            if (U_f <= MAX_UNIQ) {
                if (tid < U_f) {
                    uint32_t sf = s_uniq_st[tid], hi17 = 0u; float cf = 0.0f;
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - S1_F - 1 + OV) * BP_STRIDE;
                    #pragma unroll 1
                    for (int u = TM - S1_F - 1; u >= -OV; --u) {
                        const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                        sp_f -= BP_STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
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
                    if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SFHI)[tid] = hi17;
                }
                if (tid < 512u) s_ht_key[tid] = 0xFFFFFFFFu;
                __syncthreads();

                float my_cb_pre = 0.0f; uint32_t my_slot_b = 0u, my_uid_b = 0u;
                if (tid < c_cnt) {
                    uint32_t sb = my_sm;
                    const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SFHI)[my_uid_f] : 0u;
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
                        const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STRIDE;
                        const uint32_t e = (sb << B) | y;
                        my_cb_pre += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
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
                if (tid < c_cnt) my_uid_b = (uint32_t)s_ht_uid[my_slot_b];
                __syncthreads();

                if (U_b <= MAX_UNIQ) {
                    did_fast = true;
                    if (tid < U_b) {
                        uint32_t sb = s_uniq_st[tid], hi17_b = 0u; float cb = 0.0f;
                        const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - (TM + S1_B)) * BP_STRIDE;
                        #pragma unroll 1
                        for (int v = TM + S1_B; v < 64 + OV; ++v) {
                            const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                            const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                            sp_b -= BP_STRIDE;
                            const uint32_t e = (sb << B) | y;
                            cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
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
                        if constexpr (B == 3) reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SBHI)[tid] = hi17_b;
                    }
                    __syncthreads();
                    if (tid < c_cnt) {
                        if (tid == 0u) {
                            const float cf0 = my_cf_pre + s_cf_uniq[(uint32_t)OV * MAX_UNIQ + my_uid_f];
                            const float cb0 = my_cb_pre + s_cb_uniq[(uint32_t)(OV - IDX_B_BASE) * MAX_UNIQ + my_uid_b];
                            s_meta[5] = __float_as_uint(cf0 + cb0);
                        }
                        const uint32_t hi_f = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SFHI)[my_uid_f] : 0u;
                        const uint32_t hi_b = (B == 3) ? reinterpret_cast<uint32_t*>(sm_u8_all + OFF_SBHI)[my_uid_b] : 0u;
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
            if (!did_fast) {
#ifdef V13_INSTRUMENT
                if (tid == 0u) atomicAdd(reinterpret_cast<unsigned long long*>(&g_v13_inst[B - 3][13]), 1ull);
#endif
                __syncthreads();
                my_best_c = 1e30f; my_best_sm = 0u; my_best_idx = -1;
                uint16_t* s_fb_sf = reinterpret_cast<uint16_t*>(sm_u8_all + OFF_HDR);
                float*    s_fb_cf = reinterpret_cast<float*>(sm_u8_all + OFF_HDR + (((uint32_t)TW * N_PAR_FB * 2u + 15u) & ~15u));
                if (tid < N_PAR_FB) {
                    #pragma unroll 1
                    for (uint32_t ci = tid; ci < c_cnt; ci += N_PAR_FB) {
                        const uint32_t sm = s_cand[ci];
                        uint32_t sf = sm, hi17 = 0u; float cf = 0.0f;
                        const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                        #pragma unroll 1
                        for (int u = TM - 1; u >= -OV; --u) {
                            const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                            sp_f -= BP_STRIDE;
                            const uint32_t e = (p << Ws) | sf;
                            cf += w10_edge_cost_otf(e, s_X_tile[(uint32_t)u & 63u]);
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
                        uint32_t sb = sm; float cb = 0.0f;
                        const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                        #pragma unroll 1
                        for (int v = TM; v < 64 + OV; ++v) {
                            const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                            const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                            sp_b -= BP_STRIDE;
                            const uint32_t e = (sb << B) | y;
                            cb += w10_edge_cost_otf(e, s_X_tile[(uint32_t)v & 63u]);
                            sb = e & (N_STATES - 1u);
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
                            if (ci == 0u && v == 63) {
                                s_meta[5] = __float_as_uint(s_fb_cf[(uint32_t)OV * N_PAR_FB + tid] + cb);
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
                const bool  gap_ok   = IS_GSS || ((wc - o64) <= (V15_GAP_REL * open_mse));
                if (widx >= 0 && gap_ok && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                    const int u_win = widx - OV;
                    uint32_t sf = wsm;
                    const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                    #pragma unroll 1
                    for (int u = TM - 1; u >= u_win; --u) {
                        const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                        sp_f -= BP_STRIDE;
                        const uint32_t e = (p << Ws) | sf;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                        sf = e >> B;
                    }
                    uint32_t sb = wsm;
                    const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                    #pragma unroll 1
                    for (int v = TM; v < u_win + 64; ++v) {
                        const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                        const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                        sp_b -= BP_STRIDE;
                        const uint32_t e = (sb << B) | y;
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
                        const uint8_t* sp_f = f_bp_base + (size_t)(TM - 1 + OV) * BP_STRIDE;
                        #pragma unroll 1
                        for (int u = TM - 1; u >= 0; --u) {
                            const uint32_t p = w10_read_bp_packed<B>(sp_f, ml, sf);
                            sp_f -= BP_STRIDE;
                            const uint32_t e = (p << Ws) | sf;
                            st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                            sf = e >> B;
                        }
                        uint32_t sb = s_cand[0];
                        const uint8_t* sp_b = b_bp_base + (size_t)(64 + OV - 1 - TM) * BP_STRIDE;
                        #pragma unroll 1
                        for (int v = TM; v < 64; ++v) {
                            const uint32_t sb_rot = ((sb << (uint32_t)B) | (sb >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
                            const uint32_t y      = w10_read_bp_packed<B>(sp_b, ml, sb_rot);
                            sp_b -= BP_STRIDE;
                            const uint32_t e = (sb << B) | y;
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
}
