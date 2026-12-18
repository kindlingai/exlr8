// ============================================================================
// w13_back_launch.cuh — Wave 13 Vector 4: k_pair_back & Launch-Path Overhaul
// ============================================================================
//
// Zero-loss, 100% bit-exact optimizations targeting the 0.97s inside-search
// overhead (k_pair_back, Fast Path 2 cache checks, and safe Pass-1 elision):
//   1. W13_FP2_OFFSET_ONLY (default 1):
//        - Restricts k_pair_fwd_g_w Fast Path 2 cache lookup to `args.offset != 0`
//          (Refine passes 3/4/5). Pass 2 (`offset == 0`) NEVER hits the cache
//          because Pass 1 invalidated it, so checking 8 slots + 8x CCTL.IVALL +
//          Fix-#4 grid_barrier_v13 on every Pass 2 (~6,100x/expert) was pure waste.
//        - ALSO guarantees 100% safety for Shim v11 Mode 2 (`SPARK_WAVA_SKIP_REDUNDANT=2`)
//          Pass-1 elision even if two consecutive steps ever had identical tile data X!
//   2. W13_BACK_OPT (default 1):
//        - Eliminates the 8x `CCTL.IVALL` (SM L1 flush) storm in `k_pair_back`
//          and `k_pair_fwd_g_w` Fast Path 2 by issuing ONE `ld_acquire_gpu_u32`
//          on `g_wava_active_slot` (checking the active hint slot first -> 1st-probe
//          hit on 100% of B=3/B=4 and final B=5 sub-batches!) followed by L1-cached
//          non-invalidating reads after the single CTA acquire + __syncthreads().
//        - Upgrades `v13_tile_x_hash_warp` from 8x 32-bit `LDG.E.STRONG.GPU` to
//          2x coalesced 128-bit `uint4` `LDG.E.128` (4x fewer load insns, full
//          256-word FNV-1a coverage, L1-warms X for v15_tile_peak_cut_warp!).
//        - Vectorizes `k_pair_back` warp-parallel emit to coalesced dual-quad
//          32-bit edge loads/stores at `(lane, lane + 32)` (0 `LDG.E.STRONG.GPU`,
//          safe for 4-byte-aligned `sl->edges` at +0x101C) with dual-quad ILP
//          codebook decode and 2x 128-bit `float4` (`STG.E.128`) writes to `out_q`.
//
// Rollback: compile with `-DW13_BACK_OPT=0 -DW13_FP2_OFFSET_ONLY=0` -> exact V21.0!
// ============================================================================

#pragma once

#ifndef W13_BACK_OPT
#define W13_BACK_OPT 1
#endif

#ifndef W13_FP2_OFFSET_ONLY
#define W13_FP2_OFFSET_ONLY 1
#endif

// Vectorized 128-bit coalesced full-256-word FNV-1a tile hash (2x LDG.E.128/lane!)
// Every 16x16 tile is 256 floats = 64 uint4 (1024 B); X is 16-byte aligned (same
// guarantee already relied on by v15_tile_peak_cut_warp's float4 loads).
__device__ __forceinline__ uint32_t w13_tile_x_hash_warp_u4(
    const float* __restrict__ X,
    uint32_t tile,
    uint32_t lane)
{
    const uint4* __restrict__ tile_u4 =
        reinterpret_cast<const uint4*>(X) + (size_t)tile * 64u;
    const uint4 v0 = tile_u4[lane];
    const uint4 v1 = tile_u4[lane + 32u];

    uint32_t h = 2166136261u ^ (lane * 0x9E3779B9u);
    h ^= v0.x; h *= 16777619u;
    h ^= v0.y; h *= 16777619u;
    h ^= v0.z; h *= 16777619u;
    h ^= v0.w; h *= 16777619u;
    h ^= v1.x; h *= 16777619u;
    h ^= v1.y; h *= 16777619u;
    h ^= v1.z; h *= 16777619u;
    h ^= v1.w; h *= 16777619u;

    h ^= (h >> 16);
    h *= 0x7FEB352Du;
    h ^= (h >> 15);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h ^= __shfl_xor_sync(0xFFFFFFFFu, h, off);
    }
    return h;
}

// Single-acquire hint-first WAVA cache slot lookup (threadIdx.x == 0 ONLY!).
// Issues EXACTLY ONE `ld_acquire_gpu_u32` (1x CCTL.IVALL) on `g_wava_active_slot`,
// checks the hint slot first, and falls back across the remaining 7 slots with
// 0 additional L1 invalidations.
template <int B, bool ACCEPT_GSS_STATE>
__device__ __forceinline__ int32_t w13_find_wava_slot_fast(
    const float*   X,
    const uint8_t* bp,
    int32_t        n_tiles)
{
    const uint32_t act  = ld_acquire_gpu_u32(&g_wava_active_slot);
    const int      hint = (int)(act & (uint32_t)(WAVA_CACHE_SLOTS - 1));
    const uint64_t kx   = (uint64_t)(uintptr_t)X;
    const uint64_t kbp  = (uint64_t)(uintptr_t)bp;

    auto slot_matches = [&](int si) -> bool {
        const WavaCacheSlot* sl = &g_wava_cache[si];
        const uint32_t st = sl->state;
        const bool st_ok = ACCEPT_GSS_STATE ? (st == 2u || st == 3u) : (st == 2u);
        if (!st_ok) return false;
        if (sl->key_n_tiles != n_tiles || sl->key_B != B) return false;
        if (X != nullptr) {
            return (uint64_t)sl->key_X == kx;
        }
        return (uint64_t)sl->key_bp == kbp;
    };

    if (slot_matches(hint)) {
        return hint;
    }
    #pragma unroll
    for (int si = 0; si < WAVA_CACHE_SLOTS; ++si) {
        if (si != hint && slot_matches(si)) {
            return si;
        }
    }
    return -1;
}

// Fast vectorized warp-parallel WAVA cache emit for `k_pair_back<B, true>`!
// Caller MUST have executed `w13_find_wava_slot_fast` + `__syncthreads()`, so SM L1
// is already freshly invalidated once and 100% coherent with L2/global memory.
// Returns true if tile was emitted from WAVA cache (caller immediately returns),
// or false if lane 0 must run stateless backtrack fallback.
template <int B>
__device__ __forceinline__ bool w13_k_pair_back_emit_warp(
    const WavaCacheSlot* __restrict__ sl,
    const float*         __restrict__ X,
    int32_t                           offset,
    const int32_t*       __restrict__ end_state,
    int32_t*             __restrict__ out_edges,
    float*               __restrict__ out_q,
    int                               tile,
    int                               lane)
{
    uint32_t tile_ok = (sl->closed[tile] != 0u) ? 1u : 0u;
    if (X != nullptr) {
        const uint32_t h = w13_tile_x_hash_warp_u4(X, (uint32_t)tile, (uint32_t)lane);
        if (h != sl->x_hash[tile]) tile_ok = 0u;
    }
    if (offset != 0 && end_state != nullptr) {
        const int32_t exp_st = (int32_t)((uint32_t)sl->edges[tile][offset & 63] >> B);
        if (end_state[tile] != exp_st) tile_ok = 0u;
    }
    if (tile_ok == 0u) {
        return false;
    }

    // Fully coalesced dual-quad ILP edge copy + decode (32 lanes x 2 = all 64 quads!).
    // Note: sl->edges sits at +0x101C (4-byte aligned, NOT 8-byte aligned), so using
    // 32-bit coalesced loads/stores at (lane, lane+32) yields 100% coalesced 128-byte
    // warp transactions with ZERO alignment hazard and ZERO LDG.STRONG.GPU!
    const int32_t* __restrict__ ep = &sl->edges[tile][0];
    const int32_t e0 = ep[lane];
    const int32_t e1 = ep[lane + 32];

    int32_t* __restrict__ e_dst = out_edges + (size_t)tile * 64u;
    e_dst[lane]      = e0;
    e_dst[lane + 32] = e1;

    // Dual-quad ILP codebook decode (exact bit-identical popc formula)
    const uint32_t x0  = (uint32_t)e0 << 12;
    const uint32_t x1  = (uint32_t)e1 << 12;
    const uint32_t u0a = __umulhi(x0, 0x13755EC1u);
    const uint32_t u0b = __umulhi(x0, 0xF8D9B559u);
    const uint32_t u1a = __umulhi(x1, 0x13755EC1u);
    const uint32_t u1b = __umulhi(x1, 0xF8D9B559u);

    const float c00 = (float)((int)__popc( u0a       & 0x3Fu) - 3);
    const float c01 = (float)((int)__popc((u0a >> 8) & 0x3Fu) - 3);
    const float c02 = (float)((int)__popc( u0b       & 0x3Fu) - 3);
    const float c03 = (float)((int)__popc((u0b >> 8) & 0x3Fu) - 3);

    const float c10 = (float)((int)__popc( u1a       & 0x3Fu) - 3);
    const float c11 = (float)((int)__popc((u1a >> 8) & 0x3Fu) - 3);
    const float c12 = (float)((int)__popc( u1b       & 0x3Fu) - 3);
    const float c13 = (float)((int)__popc((u1b >> 8) & 0x3Fu) - 3);

    float4* __restrict__ q4_dst = reinterpret_cast<float4*>(out_q + (size_t)tile * 256u);
    q4_dst[lane]      = make_float4(c00, c01, c02, c03);
    q4_dst[lane + 32] = make_float4(c10, c11, c12, c13);
    return true;
}
