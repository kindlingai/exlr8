// ColdTensor V22.0 q7x search for GB10. See README.md for launch constraints.
#include <cuda_fp16.h>
#include <float.h>
#include <stdint.h>
#ifdef V13_INSTRUMENT
#include <stdio.h>
#endif

#include "fwd_args.h"

#ifndef V13_ENABLE_CONE
#define V13_ENABLE_CONE 1
#endif

#ifndef V13_SHORT_BRIDGE
#define V13_SHORT_BRIDGE 0
#endif

#ifndef V13_USE_E2M6
#define V13_USE_E2M6 1
#endif

#ifndef V13_E2M6_B2_B3
#define V13_E2M6_B2_B3 0
#endif

#ifndef V13_E2M6_B2_B4
#define V13_E2M6_B2_B4 0
#endif

#ifndef V13_E2M6_MODE_B3
#define V13_E2M6_MODE_B3 V13_E2M6_B2_B3
#endif

#ifndef V13_E2M6_MODE_B4
#define V13_E2M6_MODE_B4 V13_E2M6_B2_B4
#endif

#ifndef V13_E2M6_MODE_B5
#define V13_E2M6_MODE_B5 1
#endif

#ifndef V13_SMEM_B4
#define V13_SMEM_B4 32768u
#endif

#ifndef WAVA_T_B3
#define WAVA_T_B3 94
#endif

#ifndef WAVA_T_B4
#define WAVA_T_B4 94
#endif

#ifndef WAVA_T_B5
#define WAVA_T_B5 94
#endif

#ifndef V13_BELLMAN_TRUNK
#define V13_BELLMAN_TRUNK 0
#endif

#ifndef V13_BELLMAN_ONLY
#define V13_BELLMAN_ONLY 0
#endif

#ifndef V13_BT_REL_MARGIN
#define V13_BT_REL_MARGIN 0.015f
#endif

#ifndef V13_BT_TB_MIN
#define V13_BT_TB_MIN 6
#endif

#ifndef V13_BP_SKIP_B3
#define V13_BP_SKIP_B3 0
#endif

#ifndef V13_BP_SKIP_B4
#define V13_BP_SKIP_B4 0
#endif

#ifndef V13_BP_SKIP_B5
#define V13_BP_SKIP_B5 0
#endif

#ifndef V13_B3_OTF
#define V13_B3_OTF 1
#endif

#ifndef V13_B4_OTF
#define V13_B4_OTF 1
#endif

#ifndef V13_GSS_T
#define V13_GSS_T 72
#endif

#ifndef V13_B5_M48
#define V13_B5_M48 1
#endif

#ifndef V14_XPOSE_B3
#define V14_XPOSE_B3 0
#endif

#ifndef V14_XPOSE_B4
#define V14_XPOSE_B4 0
#endif

#ifndef V14_XPOSE_B5
#define V14_XPOSE_B5 0
#endif

#ifndef V14_B4_B2
#define V14_B4_B2 0
#endif

#ifndef V14_B5_B2
#define V14_B5_B2 0
#endif

#ifndef V14_GSS_OPEN
#define V14_GSS_OPEN 0
#endif

#ifndef V14_GSS_E2M6
#define V14_GSS_E2M6 0
#endif

#ifndef V14_GSS_B5
#define V14_GSS_B5 1
#endif

#ifndef V14_PHASEB_DEDUP
#define V14_PHASEB_DEDUP 1
#endif

#ifndef V14_B5_CONE_2S
#define V14_B5_CONE_2S 1
#endif

#ifndef V15_BIWAVA_B3
#define V15_BIWAVA_B3 1
#endif

#ifndef V15_BIWAVA_B4
#define V15_BIWAVA_B4 1
#endif

#ifndef V15_BIWAVA_B5
#define V15_BIWAVA_B5 1
#endif

#ifndef V15_PEAK_CUT
#define V15_PEAK_CUT 1
#endif

#ifndef V15_OV
#define V15_OV 10
#endif

#ifndef V15_TM_B3
#define V15_TM_B3 32
#endif

#ifndef V15_TM_B4
#define V15_TM_B4 48
#endif

#ifndef V15_TM_B5
#define V15_TM_B5 50
#endif

#ifndef V15_BIWAVA_GSS_B5
#define V15_BIWAVA_GSS_B5 0
#endif

#ifndef V15_K_B3
#define V15_K_B3 384u
#endif

#ifndef V15_K_B4
#define V15_K_B4 256u
#endif

#ifndef V15_K_B5
#define V15_K_B5 384u
#endif

#ifndef V15_GAP_REL
#define V15_GAP_REL 99.0f
#endif

#ifndef V15_OV_B3
#define V15_OV_B3 13
#endif

#ifndef V16_B3_3S
#define V16_B3_3S 1
#endif

#ifndef V16_B5_TAILS
#define V16_B5_TAILS 1
#endif

#ifndef V15_OV_B4
#define V15_OV_B4 16
#endif

#ifndef V15_OV_B5
#define V15_OV_B5 14
#endif

#ifndef V16_GSS_BIWAVA
#define V16_GSS_BIWAVA 1
#endif

#ifndef V16_GSS_BIWAVA_B3
#define V16_GSS_BIWAVA_B3 V16_GSS_BIWAVA
#endif

#ifndef V16_GSS_BIWAVA_B4
#define V16_GSS_BIWAVA_B4 0
#endif

#ifndef V16_GSS_BIWAVA_B5
#define V16_GSS_BIWAVA_B5 0
#endif

#ifndef V16_GSS_PHASEC
#define V16_GSS_PHASEC 0
#endif

#ifndef V16_GSS_OV_B3
#define V16_GSS_OV_B3 10
#endif

#ifndef V16_GSS_OV_B4
#define V16_GSS_OV_B4 10
#endif

#ifndef V16_GSS_OV_B5
#define V16_GSS_OV_B5 14
#endif

#ifndef V16_GSS_K
#define V16_GSS_K 256u
#endif

#ifndef V16_GSS_K_B3
#define V16_GSS_K_B3 V16_GSS_K
#endif

#ifndef V16_GSS_K_B4
#define V16_GSS_K_B4 V16_GSS_K
#endif

#ifndef V16_GSS_K_B5
#define V16_GSS_K_B5 V16_GSS_K
#endif

template <int B>
__host__ __device__ constexpr bool v16_gss_biwava_enabled() {
    if constexpr (B == 3) return (V16_GSS_BIWAVA_B3 != 0);
    else if constexpr (B == 4) return (V16_GSS_BIWAVA_B4 != 0);
    else return (V16_GSS_BIWAVA_B5 != 0);
}

template <int B>
__host__ __device__ constexpr uint32_t v16_gss_k() {
    if constexpr (B == 3) return V16_GSS_K_B3;
    else if constexpr (B == 4) return V16_GSS_K_B4;
    else return V16_GSS_K_B5;
}

template <int B>
__host__ __device__ constexpr int v15_ov() {
    if constexpr (B == 3) return V15_OV_B3;
    else if constexpr (B == 4) return V15_OV_B4;
    else return V15_OV_B5;
}

template <int B>
__host__ __device__ constexpr int v16_gss_ov() {
    if constexpr (B == 3) return V16_GSS_OV_B3;
    else if constexpr (B == 4) return V16_GSS_OV_B4;
    else return V16_GSS_OV_B5;
}

template <int B, bool IS_GSS = false>
__host__ __device__ constexpr int v15_tm_sel() {
    if constexpr (IS_GSS) return 32;
    else if constexpr (B == 3) return V15_TM_B3;
    else if constexpr (B == 4) return V15_TM_B4;
    else return V15_TM_B5;
}

template <int B, bool IS_GSS = false>
__host__ __device__ constexpr size_t v15_bwd_bp_off() {
    if constexpr (B == 3) return ((size_t)80u << 20);
    else if constexpr (B == 4) return ((size_t)64u << 20);
    else if constexpr (IS_GSS) return ((size_t)48u << 20);
    else return ((V15_TM_B5 + V15_OV_B5) <= 50) ? ((size_t)48u << 20) : ((size_t)64u << 20);
}

template <int B>
__host__ __device__ constexpr int v15_tm() {
    if constexpr (B == 3) return V15_TM_B3;
    else if constexpr (B == 4) return V15_TM_B4;
    else return V15_TM_B5;
}
template <int B> __host__ __device__ constexpr int v15_tf() { return v15_tm<B>() + v15_ov<B>(); }
template <int B> __host__ __device__ constexpr int v15_tb() { return (64 - v15_tm<B>()) + v15_ov<B>(); }
template <int B> __host__ __device__ constexpr bool v15_biwava_enabled() {
    if constexpr (B == 3) return (V15_BIWAVA_B3 != 0);
    else if constexpr (B == 4) return (V15_BIWAVA_B4 != 0);
    else return (V15_BIWAVA_B5 != 0);
}

#ifndef V13_K_B3
#define V13_K_B3 1024u
#endif

#ifndef V13_K_B4
#define V13_K_B4 1024u
#endif

#ifndef V13_K_B5
#define V13_K_B5 1024u
#endif

#ifndef V13_BRIDGE_B3
#define V13_BRIDGE_B3 18
#endif

#ifndef V13_BRIDGE_B4
#define V13_BRIDGE_B4 14
#endif

#ifndef V13_BRIDGE_B5
#define V13_BRIDGE_B5 10
#endif

static_assert(WAVA_T_B3 >= 72 && WAVA_T_B3 <= 94 && (WAVA_T_B3 % 2) == 0, "WAVA_T_B3 must be even in [72,94]");
static_assert(WAVA_T_B4 >= 72 && WAVA_T_B4 <= 94 && (WAVA_T_B4 % 2) == 0, "WAVA_T_B4 must be even in [72,94]");
static_assert(WAVA_T_B5 >= 72 && WAVA_T_B5 <= 94 && (WAVA_T_B5 % 2) == 0, "WAVA_T_B5 must be even in [72,94]");
static_assert(V13_BRIDGE_B3 >= 12 && V13_BRIDGE_B3 <= 64 && ((V13_BRIDGE_B3 - 12) % 3) == 0, "V13_BRIDGE_B3 invalid");
static_assert(V13_BRIDGE_B4 >= 8  && V13_BRIDGE_B4 <= 64 && ((V13_BRIDGE_B4 - 8)  % 2) == 0, "V13_BRIDGE_B4 invalid");
static_assert(V13_BRIDGE_B5 >= 6  && V13_BRIDGE_B5 <= 64, "V13_BRIDGE_B5 invalid");

template <int B>
__host__ __device__ constexpr int v13_wava_steps() {
    if constexpr (B == 3) return WAVA_T_B3;
    else if constexpr (B == 4) return WAVA_T_B4;
    else return WAVA_T_B5;
}

template <int B>
__host__ __device__ constexpr int v13_wava_bp_t0() {
    if constexpr (B == 3) return V13_BP_SKIP_B3;
    else if constexpr (B == 4) return V13_BP_SKIP_B4;
    else return V13_BP_SKIP_B5;
}

template <int B>
__host__ __device__ constexpr int v13_bridge_len() {
#if V13_SHORT_BRIDGE
    if constexpr (B == 3) return V13_BRIDGE_B3;
    else if constexpr (B == 4) return V13_BRIDGE_B4;
    else return V13_BRIDGE_B5;
#else
    return 64;
#endif
}

template <int B>
__host__ __device__ constexpr int v13_kept_len() {
    return 64 - v13_bridge_len<B>();
}

template <int B>
__host__ __device__ constexpr int v13_trunk_t_lo() {
    return (v13_wava_steps<B>() - v13_kept_len<B>()) / 2;
}

template <int B>
__host__ __device__ constexpr int v13_trunk_t_hi() {
    return v13_trunk_t_lo<B>() + v13_kept_len<B>();
}

template <int B>
__host__ __device__ constexpr int v13_wava_fb_offset() {
#if V13_SHORT_BRIDGE
    return v13_trunk_t_hi<B>() & 63;
#else
    return v13_wava_steps<B>() / 2;
#endif
}

// Minimum bt32 to use PACK24/32/40 without OOB on a 32-tile slice (`bt32 * 64 * N_STATES` B).
// PACK step size = 4*B*N_STATES -> T * 4*B <= bt32 * 64 -> bt32 >= ceil(T * B / 16).
// For B==3, floor at 17 so bt32 <= 16 ALWAYS uses M=16 + PLANAR!
template <int B>
__host__ __device__ constexpr uint32_t v13_min_pack32(int T) {
    const uint32_t raw = ((uint32_t)T * (uint32_t)B + 15u) / 16u;
    if constexpr (B == 3) return (raw < 17u) ? 17u : raw;
    else return raw;
}

// Minimum bt16 to use PACK16 on B=4 M=16 (`bt16 * 64 * N_STATES` B, PACK16 = 8*N_STATES/step).
__host__ __device__ constexpr uint32_t v13_min_pack16_b4(int T) {
    return ((uint32_t)T * 8u + 63u) / 64u;
}

// Minimum bt16 to use PACK20 on B=5 M=16 (`bt16 * 64 * N_STATES` B, PACK20 = 10*N_STATES/step).
__host__ __device__ constexpr uint32_t v13_min_pack16_b5(int T) {
    return ((uint32_t)T * 10u + 63u) / 64u;
}

// Optimal B=4 M=16 predicate (silicon-verified in Wave 7 Follow-Up B):
//   1..16 -> W=1 M=16 (0.81 ms), 17..32 -> W=1 M=32 (1.36 ms), 33..48 -> W=3 M=16 (2.29 ms), >48 -> M=32/64!
__host__ __device__ constexpr bool v13_use_b4_m16(uint32_t n) {
    return (n <= 16u) || (n >= 33u && n <= 48u);
}

template <int B>
__host__ __device__ constexpr uint32_t v13_phaseb_k() {
    if constexpr (B == 3) return V13_K_B3;
    else if constexpr (B == 4) return V13_K_B4;
    else return V13_K_B5;
}

template <int B>
__host__ __device__ constexpr uint32_t v13_phaseb_hdr_bytes() {
    // s_cand[K_B]*4 + s_X_tile(1024) + s_hist(256) + s_rc/rs/rtb/meta(512) -> 256B aligned!
    return v13_phaseb_k<B>() * 4u + 1792u;
}

// Phase B active thread count (B=3 capped at 512 to avoid 48KiB L1 BP thrashing!):
template <int B>
__host__ __device__ constexpr uint32_t v13_phaseb_par() {
    constexpr uint32_t rows = (uint32_t)(v13_wava_steps<B>() - 64 + 1);
    constexpr uint32_t hdr  = v13_phaseb_hdr_bytes<B>();
    constexpr uint32_t lim  = (B == 3) ? 81920u : ((B == 4) ? (uint32_t)V13_SMEM_B4 : 65536u);
    if constexpr (B == 3) {
        return (hdr + rows * 512u * 2u <= lim) ? 512u : 256u;
    } else {
        if (hdr + rows * 1024u * 2u <= lim) return 1024u;
        return (hdr + rows * 512u * 2u <= lim) ? 512u : 256u;
    }
}

static constexpr int      WAVA_CACHE_SLOTS = 8;
static constexpr int      WAVA_MAX_TILES   = 256;

// ============================================================================
// Device-Global NOBITS Buffers (~23.1 MiB total; 0 B on disk in cubin!)
//   Hot DP working set <= 18.0 MiB (9 MiB/bank for B=5 W=3 M=48) + 4.0 MiB LUT
//   = 22.0 MiB <= 24 MiB L2 (and only 16.0 MiB for B=3 OTF Zero-LUT!).
// ============================================================================

static constexpr size_t V15_BANK_U2 = (9u * 1024u * 1024u) / 8u; // 9.0 MiB/bank!
static constexpr size_t V13_DP_U2   = 3u * V15_BANK_U2;          // 27.0 MiB NOBITS (3 banks: Fwd {0,1}, Bwd {b0,2}!)

struct WavaCacheSlot {
    uintptr_t key_X;
    uintptr_t key_bp;
    int32_t   key_n_tiles;
    int32_t   key_B;
    uint32_t  state;                         // 0 = invalid/building, 2 = DONE
    uint32_t  x_hash[WAVA_MAX_TILES];        // Full 256-word FNV-1a hash per tile
    float     best_cost[WAVA_MAX_TILES];     // Best closed-cycle FP32 cost in Phase B
    int32_t   pin_st[WAVA_MAX_TILES];        // Start state for Phase C (T/2 or Short-Bridge s_start)
    int32_t   pin_end[WAVA_MAX_TILES];       // End state for Phase C Short-Bridge (s_end)
    int32_t   edges[WAVA_MAX_TILES][64];     // Winning 20-bit De Bruijn edges [tile][q_idx]
    uint8_t   closed[WAVA_MAX_TILES];        // 1 iff closed cycle stored in edges[tile]
    uint8_t   tile_cut[WAVA_MAX_TILES];      // V15 Peak-Energy cut alignment [0..63] (0 B SMEM!)
    uint8_t   pin_shift[WAVA_MAX_TILES];     // V15.4 Exact TM Phase-C rotation shift [0..63]
};

__device__ __align__(16) uint2  g_dp_buf[V13_DP_U2];
__device__ __align__(16) uint2  g_a_b5[64][576]; // Per-CTA B=5 A-frags (frees 4 KiB static SMEM -> 96 KiB s_mid!)
__device__ uint32_t             g_bi_mn[WAVA_MAX_TILES];
__device__ uint64_t             g_bi_mn64[WAVA_MAX_TILES];
__device__ uint32_t             g_bi_min_s[WAVA_MAX_TILES];
__device__ uint16_t             g_bi_cta_hist[WAVA_MAX_TILES][64][48];
__device__ uint16_t             g_bi_cta_off[WAVA_MAX_TILES][48];
__device__ uint16_t             g_bi_cta_lim[WAVA_MAX_TILES][48];
__device__ uint32_t             g_bi_hist[WAVA_MAX_TILES][64];
__device__ uint32_t             g_bi_bcut[WAVA_MAX_TILES];
__device__ uint32_t             g_bi_cnt[WAVA_MAX_TILES][2];
__device__ uint32_t             g_bi_cand[WAVA_MAX_TILES][512];
__device__ uint32_t             g_q7x_lut_pre4[1 << 20];
__device__ uint32_t             g_q7x_lut_e4[1 << 20];   // 4 MiB NOBITS V14 3-slice E4M3 LUT (B=3,4)!
__device__ uint32_t             g_q7x_lut_e4n2[1 << 21]; // 8 MiB NOBITS V14 interleaved E4M3+n2 LUT (B=5: 9+8=17 MiB < 24 MiB L2)!
__device__ uint32_t             g_q7x_lut_ready;
__device__ WavaCacheSlot        g_wava_cache[WAVA_CACHE_SLOTS];
__device__ uint32_t             g_wava_rr_cursor;
__device__ uint32_t             g_wava_active_slot;
__device__ uint32_t             g_wava_unclosed_cnt;
__device__ uint16_t             g_wava_unclosed_idx[WAVA_MAX_TILES];
__device__ __align__(16) float4 g_wava_X_compact[WAVA_MAX_TILES * 64];
__device__ int32_t              g_wava_pin_compact[WAVA_MAX_TILES];
__device__ int32_t              g_wava_pin_end_compact[WAVA_MAX_TILES];
__device__ uint32_t             g_e2m6_mq[3][144]; // 3-slot ring buffer for race-free E2M6 min_q (up to 144 tiles/wave!)
#ifdef V13_INSTRUMENT
// [B-3]: 0=wava_calls, 1=norm_calls, 2=fp2_hits, 3=tot_tiles, 4=tot_unc, 5=ns_A, 6=ns_B, 7=ns_C, 8=ns_norm, 9=cnt_e2m6, 10=cnt_unc_gt32, 11=last_nt
__device__ uint64_t             g_v13_inst[3][16];
__device__ __forceinline__ uint64_t v13_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
#endif

// ============================================================================
// Low-Level PTX Memory Ordering, Half2 Packing, HMMA, PRMT Decode & Barrier
// ============================================================================

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ uint8_t ld_cg_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return (uint8_t)v;
}

__device__ __forceinline__ void st_cg_u8(uint8_t* ptr, uint8_t v) {
    uint32_t vv = (uint32_t)v;
    asm volatile("st.global.cg.u8 [%0], %1;" :: "l"(ptr), "r"(vv));
}

__device__ __forceinline__ uint16_t ld_cg_u16(const uint16_t* ptr) {
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_u16(uint16_t* ptr, uint16_t v) {
    asm volatile("st.global.cg.u16 [%0], %1;" :: "l"(ptr), "h"(v));
}

__device__ __forceinline__ int32_t ld_cg_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.cg.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_i32(int32_t* ptr, int32_t v) {
    asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ uint32_t ld_cg_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_f32(float* ptr, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(ptr), "f"(v));
}

__device__ __forceinline__ uint64_t ld_cg_u64_s(const uint64_t* ptr) {
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_u64_s(uint64_t* ptr, uint64_t v) {
    asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(ptr), "l"(v));
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_f4(float4* ptr, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ uint2 ld_cg_u64(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_u64(uint2* ptr, uint2 v) {
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ uint4 ld_cg_u128(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void st_cg_u128(uint4* ptr, uint4 v) {
    asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void st_cs_u8(uint8_t* ptr, uint8_t v) {
    uint32_t vv = (uint32_t)v;
    asm volatile("st.global.cs.u8 [%0], %1;" :: "l"(ptr), "r"(vv));
}

__device__ __forceinline__ void st_cs_u16(uint16_t* ptr, uint16_t v) {
    asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(ptr), "h"(v));
}

__device__ __forceinline__ void st_cs_u32(uint32_t* ptr, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ void st_cs_u64(uint2* ptr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y));
}

// True Blackwell L2 Cache Policy Descriptors (PTX 9.0, sm_121a):
//   - DP reads/writes between grid_barrier_v13: L1::no_allocate + L2::evict_last (drops .STRONG.GPU!)
//   - BP writes: L1::no_allocate + L2::evict_first (prevents 6-8 MiB/sweep BP from evicting 16-22 MiB DP+LUT!)
__device__ __forceinline__ uint64_t v13_l2_policy_evict_last() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint64_t v13_l2_policy_evict_first() {
    uint64_t p;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint2 ld_dp_na_el_u64(const uint2* ptr, uint64_t pol_el) {
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol_el));
    return v;
}

__device__ __forceinline__ void st_dp_na_el_u64(uint2* ptr, uint2 v, uint64_t pol_el) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol_el));
}

__device__ __forceinline__ uint32_t ld_dp_na_el_u32(const uint32_t* ptr, uint64_t pol_el) {
    uint32_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol_el));
    return v;
}

__device__ __forceinline__ void st_dp_na_el_u32(uint32_t* ptr, uint32_t v, uint64_t pol_el) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(ptr), "r"(v), "l"(pol_el));
}

__device__ __forceinline__ void st_bp_na_ef_u32(uint32_t* ptr, uint32_t v, uint64_t pol_ef) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(ptr), "r"(v), "l"(pol_ef));
}

__device__ __forceinline__ void st_bp_na_ef_u16(uint16_t* ptr, uint16_t v, uint64_t pol_ef) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u16 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v), "l"(pol_ef));
}

__device__ __forceinline__ void st_bp_na_ef_u8(uint8_t* ptr, uint8_t v, uint64_t pol_ef) {
    uint32_t vv = (uint32_t)v;
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u8 [%0], %1, %2;"
                 :: "l"(ptr), "r"(vv), "l"(pol_ef));
}

__device__ __forceinline__ void st_bp_na_ef_u64(uint2* ptr, uint2 v, uint64_t pol_ef) {
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol_ef));
}

// ============================================================================
// V14 Xpose 3-Slice 12-bit QMMA.16816 Primitives (GB10 sm_121a)
// ============================================================================
__device__ __forceinline__ void qmma_16816(
    uint32_t& d01, uint32_t& d23, uint32_t a0, uint32_t a1, uint32_t b0, uint32_t c01, uint32_t c23)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3}, {%4}, {%5,%6};\n"
                 : "=r"(d01), "=r"(d23) : "r"(a0), "r"(a1), "r"(b0), "r"(c01), "r"(c23));
}
__device__ __forceinline__ uint32_t v14_cvt_f16x2_e4m3x2(uint32_t h2) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(out) : "r"(h2));
    return (uint32_t)out;
}
__device__ __forceinline__ uint32_t v14_cvt_e4m3x2_f16x2(uint16_t e2) {
    uint32_t out;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(e2));
    return out;
}
__device__ __forceinline__ uint32_t v14_lop3_stamp(uint32_t d, uint32_t k_splat, uint32_t mask_keep) {
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(d), "r"(mask_keep), "r"(k_splat));
    return r;
}
__device__ __forceinline__ void v14_argmin_exact(uint32_t d, uint32_t& best, uint32_t& bk, uint32_t ks) {
    uint32_t m;
    asm("set.lt.u32.f16x2 %0, %1, %2;\n" : "=r"(m) : "r"(d), "r"(best));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(best) : "r"(best), "r"(d));
    asm("lop3.b32 %0, %1, %2, %3, 0xCA;\n" : "=r"(bk) : "r"(m), "r"(ks), "r"(bk));
}
__device__ __forceinline__ uint32_t v14_nz_sub(uint32_t w, uint32_t sub_mul) {
    return w - (((w >> 3) | (w >> 2)) & 0x08080808u) * sub_mul;
}
__device__ __forceinline__ uint32_t v14_decode_a_from_e4(
    uint32_t w, bool is_t2, uint32_t sub_mul, uint32_t s_n2_off)
{
    const uint32_t a_nz = v14_nz_sub(w, sub_mul);
    const uint32_t t    = ((w >> 3) & 0x01010101u) | ((w >> 4) & 0x04040404u);
    const uint32_t b2   = (w >> 2) & 0x01010101u;
    const uint32_t n2   = (uint32_t)__dp4a((int)t, 0x01010101, __dp4a((int)b2, 0x05050505, 0));
    uint32_t a_n2;
    asm("ld.shared.u32 %0, [%1];" : "=r"(a_n2) : "r"(s_n2_off + (n2 << 2)));
    return is_t2 ? a_n2 : a_nz;
}
__device__ __forceinline__ uint32_t v14_swiz8(uint32_t row, uint32_t col) {
    return (row << 3) | (col ^ (row & 7u));
}
template <bool USE_B2>
__device__ __forceinline__ uint32_t v14_h2pair_pos_to_e2m6(uint32_t h0, uint32_t h1) {
    constexpr uint32_t HMAX = USE_B2 ? 0x4FF04FF0u : 0x53F053F0u;
    constexpr uint32_t HMIN = USE_B2 ? 0x40004000u : 0x44004400u;
    constexpr uint32_t HSUB = USE_B2 ? 0x3FF83FF8u : 0x43F843F8u;
    uint32_t a, b;
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(h0), "r"(HMAX));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HMIN));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(h1), "r"(HMAX));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HMIN));
    return __byte_perm((a - HSUB) >> 4, (b - HSUB) >> 4, 0x6420u);
}

__device__ __forceinline__ uint32_t h2_min(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t pack_h2(__half lo, __half hi) {
    return (uint32_t)__half_as_ushort(lo) | ((uint32_t)__half_as_ushort(hi) << 16);
}

__device__ __forceinline__ __half unpack_lo_h(uint32_t u) {
    return __ushort_as_half((uint16_t)(u & 0xFFFFu));
}

__device__ __forceinline__ __half unpack_hi_h(uint32_t u) {
    return __ushort_as_half((uint16_t)(u >> 16));
}

__device__ __forceinline__ uint32_t swiz_col(uint32_t row, uint32_t g) {
    return (row << 3) | (g ^ (row & 7u));
}

__device__ __forceinline__ void mma_m16n8k8_f16_f16(
    uint32_t& d01, uint32_t& d23,
    uint32_t a0, uint32_t a1,
    uint32_t b0,
    uint32_t c01, uint32_t c23)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0, %1}, {%2, %3}, {%4}, {%5, %6};\n"
        : "=r"(d01), "=r"(d23)
        : "r"(a0), "r"(a1), "r"(b0), "r"(c01), "r"(c23));
}

__device__ __forceinline__ void h2_argmin_update(
    uint32_t d_u32, uint32_t& best_u32, uint32_t& bk_u32, uint32_t k_splat)
{
    uint32_t m;
    asm("set.lt.u32.f16x2 %0, %1, %2;\n" : "=r"(m) : "r"(d_u32), "r"(best_u32));
    asm("min.f16x2 %0, %1, %2;\n"        : "=r"(best_u32) : "r"(best_u32), "r"(d_u32));
    bk_u32 = (k_splat & m) | (bk_u32 & ~m);
}

__device__ __forceinline__ uint32_t decode_pre4_b0(
    uint32_t p, bool load_b, uint32_t perm_sel, uint32_t s_b0_off)
{
    if (!load_b) return 0u;
    const uint32_t off = __byte_perm(p, 0u, perm_sel);
    uint32_t out;
    asm("ld.shared.u32 %0, [%1];" : "=r"(out) : "r"(s_b0_off + off));
    return out;
}

__device__ __forceinline__ uint32_t selp_u32(uint32_t a, uint32_t b, uint32_t cond) {
    uint32_t o;
    asm("{\n\t.reg .pred %%p;\n\tsetp.ne.u32 %%p, %3, 0;\n\tselp.b32 %0, %1, %2, %%p;\n\t}\n"
        : "=r"(o) : "r"(a), "r"(b), "r"(cond));
    return o;
}

// Zero-LUT 4-lane 1-POPC incremental OTF decode (V16: SHFL.BFLY 2, 0 shfl_src reg, 0 BSSY/BSYNC!)
// Bit-exact across all 2^20 edges for B=3, B=4, B=5!
__device__ __forceinline__ uint32_t otf_1popc_next(
    uint32_t& lo, uint32_t& hi, uint32_t d_lo, uint32_t d_hi,
    uint32_t mask_bits, uint32_t s_c7_off, uint32_t is_t3,
    uint32_t is_t0, uint32_t is_t1, uint32_t is_t2)
{
    const uint32_t u = hi;
    asm("add.cc.u32 %0, %0, %2;\n\taddc.u32 %1, %1, %3;\n" : "+r"(lo), "+r"(hi) : "r"(d_lo), "r"(d_hi));
    const uint32_t a = (uint32_t)__popc(u & mask_bits);
    uint32_t v;
    asm("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(s_c7_off + (a << 2)));
    const uint32_t v1       = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    const uint32_t h_cc     = __byte_perm(v, v1, 0x5410u);
    const uint32_t h_cc_rev = __byte_perm(v, v1, 0x1054u);
    uint32_t sq_s;
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(sq_s) : "r"(v), "r"(v1));
    const uint32_t tmp  = selp_u32(h_cc_rev, sq_s, is_t3);
    const uint32_t sh   = __shfl_xor_sync(0xFFFFFFFFu, tmp, 2);
    uint32_t n2_h;
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(n2_h) : "r"(sq_s), "r"(sh));
    uint32_t h_one;
    asm("mov.b32 %0, 0x3C003C00;\n" : "=r"(h_one));
    const uint32_t b_t2 = __byte_perm(n2_h, h_one, 0x5432u);
    return selp_u32(h_cc, selp_u32(sh, selp_u32(b_t2, 0u, is_t2), is_t1), is_t0);
}

__device__ __forceinline__ uint32_t ld_lut_el_u32(const uint32_t* ptr, uint64_t pol_el) {
    uint32_t v;
    asm("ld.global.L1::evict_last.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(ptr), "l"(pol_el));
    return v;
}

__device__ __forceinline__ void ensure_q7x_lut_ready() {
    __shared__ uint32_t s_lut_state;
    if (threadIdx.x == 0) {
        uint32_t st = ld_acquire_gpu_u32(&g_q7x_lut_ready);
        if (st == 2u) {
            s_lut_state = 2u;
        } else {
            s_lut_state = atomicCAS(&g_q7x_lut_ready, 0u, 1u);
        }
    }
    __syncthreads();
    if (s_lut_state == 2u) return;

    if (s_lut_state == 0u) {
        for (uint32_t e = threadIdx.x; e < (1u << 20); e += blockDim.x) {
            uint32_t x  = e << 12;
            uint32_t u0 = __umulhi(x, 0x13755EC1u);
            uint32_t u1 = __umulhi(x, 0xF8D9B559u);
            uint32_t a0 = (uint32_t)__popc( u0       & 0x3Fu);
            uint32_t a1 = (uint32_t)__popc((u0 >> 8) & 0x3Fu);
            uint32_t a2 = (uint32_t)__popc( u1       & 0x3Fu);
            uint32_t a3 = (uint32_t)__popc((u1 >> 8) & 0x3Fu);
            int c0 = (int)a0 - 3, c1 = (int)a1 - 3, c2 = (int)a2 - 3, c3 = (int)a3 - 3;
            uint32_t b0 = (a0 | (a1 << 3)) << 2;
            uint32_t b1 = (a2 | (a3 << 3)) << 2;
            uint32_t b2 = (uint32_t)(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3) << 2;
            g_q7x_lut_pre4[e] = b0 | (b1 << 8) | (b2 << 16);
            static constexpr uint8_t C_E4_LUT[7] = { 0xC4, 0xC0, 0xB8, 0x00, 0x38, 0x40, 0x44 };
            const uint32_t e4w = (uint32_t)C_E4_LUT[a0]
                               | ((uint32_t)C_E4_LUT[a1] << 8)
                               | ((uint32_t)C_E4_LUT[a2] << 16)
                               | ((uint32_t)C_E4_LUT[a3] << 24);
            g_q7x_lut_e4[e] = e4w;
            const float fn = (float)(c0 * c0 + c1 * c1 + c2 * c2 + c3 * c3);
            const uint32_t h0 = (uint32_t)__half_as_ushort(__float2half_rn(fn));
            const uint16_t e0 = (uint16_t)v14_cvt_f16x2_e4m3x2(h0);
            const float n2h = __half2float(__ushort_as_half((uint16_t)(v14_cvt_e4m3x2_f16x2(e0) & 0xFFFFu)));
            const float n2l = fn - n2h;
            const uint32_t hl = (uint32_t)__half_as_ushort(__float2half_rn(n2l));
            const uint16_t el = (uint16_t)v14_cvt_f16x2_e4m3x2(hl);
            const uint32_t n2w = (uint32_t)(e0 & 0xFFu) | (((uint32_t)(el & 0xFFu)) << 8) | (0x38u << 16) | (0x20u << 24);
            g_q7x_lut_e4n2[(e << 1) | 0u] = e4w;
            g_q7x_lut_e4n2[(e << 1) | 1u] = n2w;
        }
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            st_release_gpu_u32(&g_q7x_lut_ready, 2u);
        }
    } else {
        if (threadIdx.x == 0) {
            while (ld_relaxed_gpu_u32(&g_q7x_lut_ready) != 2u) {
                __nanosleep(64);
            }
            asm volatile("fence.acquire.gpu;" ::: "memory");
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void grid_barrier_v13(
    uint32_t* __restrict__ barrier_ptr,
    uint32_t& expected)
{
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                     :: "l"(barrier_ptr) : "memory");
        expected += gridDim.x;
        while (ld_relaxed_gpu_u32(barrier_ptr) < expected) {
            __nanosleep(32);
        }
        asm volatile("fence.acquire.gpu;" ::: "memory");
    }
    __syncthreads();
}

#include "w13_back_launch.cuh"

// ============================================================================
// Warp-Cooperative Full 256-Word FNV-1a Tile Hash (100% Coalesced, ~30 ns/tile)
// ============================================================================

__device__ __forceinline__ uint32_t v13_tile_x_hash_warp(
    const float* __restrict__ X,
    uint32_t tile,
    uint32_t lane)
{
#if W13_BACK_OPT
    return w13_tile_x_hash_warp_u4(X, tile, lane);
#else
    const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(X) + (size_t)tile * 256u;
    uint32_t h = 2166136261u ^ (lane * 0x9E3779B9u);
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        h ^= ld_cg_u32(&tile_u32[(k << 5) | lane]);
        h *= 16777619u;
    }
    h ^= (h >> 16);
    h *= 0x7FEB352Du;
    h ^= (h >> 15);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        h ^= __shfl_xor_sync(0xFFFFFFFFu, h, off);
    }
    return h;
#endif
}

// Warp-Cooperative Peak-Energy Cut: argmax_{q=0..63} (||X[q]||^2 + ||X[(q+1)&63]||^2) (~40 ns/tile)
__device__ __forceinline__ uint8_t v15_tile_peak_cut_warp(
    const float* __restrict__ X,
    uint32_t tile,
    uint32_t lane)
{
#if V15_PEAK_CUT
    const float4* tq = reinterpret_cast<const float4*>(X) + (size_t)tile * 64u;
    const float4 a0 = ld_cg_f4(&tq[lane]);
    const float4 a1 = ld_cg_f4(&tq[lane + 32u]);
    const float  e0 = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w;
    const float  e1 = a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
    const float  e0_dn = __shfl_down_sync(0xFFFFFFFFu, e0, 1);
    const float  e1_0  = __shfl_sync(0xFFFFFFFFu, e1, 0);
    const float  e1_dn = __shfl_down_sync(0xFFFFFFFFu, e1, 1);
    const float  e0_0  = __shfl_sync(0xFFFFFFFFu, e0, 0);
    const float  e0_n  = (lane < 31u) ? e0_dn : e1_0;
    const float  e1_n  = (lane < 31u) ? e1_dn : e0_0;
    float    be = e0 + e0_n;
    uint32_t bq = lane;
    const float p1 = e1 + e1_n;
    if (p1 > be) { be = p1; bq = lane + 32u; }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float    oe = __shfl_xor_sync(0xFFFFFFFFu, be, off);
        const uint32_t oq = __shfl_xor_sync(0xFFFFFFFFu, bq, off);
        if (oe > be || (oe == be && oq < bq)) { be = oe; bq = oq; }
    }
    return (uint8_t)bq;
#else
    (void)X; (void)tile; (void)lane;
    return 0u;
#endif
}

// ============================================================================
// Unified A-Fragment Builders (dp_mode: 0 = u2 M32, 1 = u1 M16, 2 = u4 M64)
//   All DP & X loads are L2-coherent (ld_cg_*) -> 100% safe across barriers!
// ============================================================================

template <int B, int DP_MODE>
__device__ __forceinline__ uint2 make_v13_h2_a_frag_lane(
    const float4* __restrict__ X_quads,
    const void* __restrict__ dp_in_w,
    const int32_t* __restrict__ s_init_p_w,
    uint32_t tile_base16,
    uint32_t sub_m,
    uint32_t n_tiles,
    uint32_t q_idx,
    int t_rel,
    int mode,
    uint32_t lane_id,
    bool is_step0)
{
    constexpr uint32_t N_STATES = 1u << (20 - B);
    const uint32_t g    = lane_id >> 2;
    const uint32_t t_in = lane_id & 3u;

    float4 q0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tile_base16 + g < n_tiles) {
        q0 = ld_cg_f4(&X_quads[(size_t)(tile_base16 + g) * 64u + q_idx]);
    }
    float4 q1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tile_base16 + g + 8u < n_tiles) {
        q1 = ld_cg_f4(&X_quads[(size_t)(tile_base16 + g + 8u) * 64u + q_idx]);
    }

    uint2 out;
    if (t_in == 0u) {
        out.x = pack_h2(__float2half_rn(-2.0f * q0.x), __float2half_rn(-2.0f * q0.y));
        out.y = pack_h2(__float2half_rn(-2.0f * q1.x), __float2half_rn(-2.0f * q1.y));
    } else if (t_in == 1u) {
        out.x = pack_h2(__float2half_rn(-2.0f * q0.z), __float2half_rn(-2.0f * q0.w));
        out.y = pack_h2(__float2half_rn(-2.0f * q1.z), __float2half_rn(-2.0f * q1.w));
    } else if (t_in == 2u) {
        float base0 = 0.0f, base1 = 0.0f;
        if (is_step0 && t_rel > 0) {
            auto load_sv = [&](uint32_t st) -> uint32_t {
                if constexpr (DP_MODE == 1) {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(dp_in_w);
                    return ld_cg_u32(&p[(size_t)st * 8u + g]);
                } else if constexpr (DP_MODE == 2) {
                    const uint4* p = reinterpret_cast<const uint4*>(dp_in_w);
                    const uint4 u = ld_cg_u128(&p[(size_t)st * 8u + g]);
                    return (sub_m == 0u) ? u.x : ((sub_m == 1u) ? u.y : ((sub_m == 2u) ? u.z : u.w));
                } else {
                    const uint2* p = reinterpret_cast<const uint2*>(dp_in_w);
                    const uint2 u = ld_cg_u64(&p[(size_t)st * 8u + g]);
                    return sub_m ? u.y : u.x;
                }
            };
            float b0 = 1e30f, b1 = 1e30f;
            auto sample_both = [&](uint32_t st) {
                const uint32_t sv = load_sv(st);
                const float v0 = __half2float(unpack_lo_h(sv));
                const float v1 = __half2float(unpack_hi_h(sv));
                if (v0 < 10000.0f) b0 = fminf(b0, v0);
                if (v1 < 10000.0f) b1 = fminf(b1, v1);
            };
            sample_both(0u);
            sample_both(N_STATES >> 2);
            sample_both(N_STATES >> 1);
            sample_both(3u * (N_STATES >> 2));

            if (mode == 2 && t_rel < 6 && s_init_p_w != nullptr) {
                const int32_t ip0 = s_init_p_w[(sub_m << 4) | g];
                const int32_t ip1 = s_init_p_w[(sub_m << 4) | (g + 8u)];
                if (ip0 >= 0) {
                    const uint32_t sr0 = ((uint32_t)ip0 << (uint32_t)(t_rel * B)) & (N_STATES - 1u);
                    const float v0 = __half2float(unpack_lo_h(load_sv(sr0)));
                    if (v0 < 10000.0f) b0 = fminf(b0, v0);
                }
                if (ip1 >= 0) {
                    const uint32_t sr1 = ((uint32_t)ip1 << (uint32_t)(t_rel * B)) & (N_STATES - 1u);
                    const float v1 = __half2float(unpack_hi_h(load_sv(sr1)));
                    if (v1 < 10000.0f) b1 = fminf(b1, v1);
                }
            }
            base0 = (b0 < 1e20f) ? b0 : 0.0f;
            base1 = (b1 < 1e20f) ? b1 : 0.0f;
        }
        const float n2_0 = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w;
        const float n2_1 = q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        const float sh0  = fmaxf(-16000.0f, fminf(16000.0f, base0 - 0.65f * n2_0));
        const float sh1  = fmaxf(-16000.0f, fminf(16000.0f, base1 - 0.65f * n2_1));
        out.x = pack_h2(__float2half_rn(1.0f), __hneg(__float2half_rn(sh0)));
        out.y = pack_h2(__float2half_rn(1.0f), __hneg(__float2half_rn(sh1)));
    } else {
        out.x = 0u;
        out.y = 0u;
    }
    return out;
}

// ============================================================================
// Shifted-Bias E2M6 Helpers (Per-Width Compile-Time Bias: 0=+4.0, 1=+2.0, 2=+1.0)
// ============================================================================
template <int B>
__device__ __forceinline__ constexpr int v13_e2m6_mode() {
    if constexpr (B == 3) return V13_E2M6_MODE_B3;
    else if constexpr (B == 4) return V13_E2M6_MODE_B4;
    else return V13_E2M6_MODE_B5;
}
template <int B> __device__ __forceinline__ constexpr uint32_t v13_e2m6_bias_u16() { return (v13_e2m6_mode<B>() == 2) ? 0x3C00u     : ((v13_e2m6_mode<B>() == 1) ? 0x4000u     : 0x4400u); }
template <int B> __device__ __forceinline__ constexpr uint32_t v13_e2m6_bias_h2()  { return (v13_e2m6_mode<B>() == 2) ? 0x3C003C00u : ((v13_e2m6_mode<B>() == 1) ? 0x40004000u : 0x44004400u); }
template <int B> __device__ __forceinline__ constexpr uint32_t v13_e2m6_hmax_h2()  { return (v13_e2m6_mode<B>() == 2) ? 0x4B704B70u : ((v13_e2m6_mode<B>() == 1) ? 0x4F704F70u : 0x53705370u); }
template <int B> __device__ __forceinline__ constexpr uint32_t v13_e2m6_sub_h2()   { return (v13_e2m6_mode<B>() == 2) ? 0x3BF83BF8u : ((v13_e2m6_mode<B>() == 1) ? 0x3FF83FF8u : 0x43F843F8u); }
template <int B> __device__ __forceinline__ constexpr float    v13_e2m6_bias_f()   { return (v13_e2m6_mode<B>() == 2) ? 1.0f        : ((v13_e2m6_mode<B>() == 1) ? 2.0f        : 4.0f); }

__device__ __forceinline__ float v13_quad_lb(float4 q) {
    auto d1 = [](float v) -> float {
        const float d = v - fmaxf(-3.0f, fminf(3.0f, rintf(v)));
        return d * d;
    };
    return d1(q.x) + d1(q.y) + d1(q.z) + d1(q.w);
}

template <int B>
__device__ __forceinline__ uint32_t h2pair_to_e2m6(uint32_t h0, uint32_t h1) {
    constexpr uint32_t HMAX2  = v13_e2m6_hmax_h2<B>();
    constexpr uint32_t HBIAS2 = v13_e2m6_bias_h2<B>();
    constexpr uint32_t SUB2   = v13_e2m6_sub_h2<B>();
    uint32_t a, b;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(h0), "r"(0u));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HMAX2));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HBIAS2));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(h1), "r"(0u));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HMAX2));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HBIAS2));
    return __byte_perm((a - SUB2) >> 4, (b - SUB2) >> 4, 0x6420u); // bytes 1,3 ignored by PRMT 0x6420!
}

template <int B>
__device__ __forceinline__ uint2 h2u4_to_e2m6(uint4 h) {
    return make_uint2(h2pair_to_e2m6<B>(h.x, h.y), h2pair_to_e2m6<B>(h.z, h.w));
}

template <int B>
__device__ __forceinline__ uint2 make_v13_a_e2m6(
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tile_base16,
    uint32_t mq_base16,
    uint32_t n_tiles,
    uint32_t q_idx,
    int t_rel,
    uint32_t l_id,
    bool is_step0,
    bool sub_bias = false,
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
        if (is_step0 && t_rel > 0) {
            const uint32_t m0 = ld_cg_u32(&mq_in[mq_base16 + g]);
            const uint32_t m1 = ld_cg_u32(&mq_in[mq_base16 + g + 8u]);
            pm0 = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (m0 << 4)))) - BIAS_F;
            pm1 = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (m1 << 4)))) - BIAS_F;
        }
        const float n2_0 = q0.x * q0.x + q0.y * q0.y + q0.z * q0.z + q0.w * q0.w;
        const float n2_1 = q1.x * q1.x + q1.y * q1.y + q1.z * q1.z + q1.w * q1.w;
        const float b0_s = is_step0 ? (BIAS_F + pm0) : (sub_bias ? BIAS_F : 0.0f);
        const float b1_s = is_step0 ? (BIAS_F + pm1) : (sub_bias ? BIAS_F : 0.0f);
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
// V14 3-Slice 12-bit E4M3 B-Fragment Builder (8 tiles per tg, guaranteed d >= +BIAS!)
// ============================================================================
template <bool USE_B2>
__device__ __forceinline__ uint32_t make_v14_b_frag(
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tile_base8,
    uint32_t slot_base8,
    uint32_t n_tiles,
    uint32_t q_idx,
    int t_rel,
    uint32_t lane_id,
    bool is_step0,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr float    BIAS_F   = USE_B2 ? 2.0f : 4.0f;
    constexpr uint32_t BIAS_U16 = USE_B2 ? 0x4000u : 0x4400u;
    const uint32_t g    = lane_id >> 2;
    const uint32_t t_in = lane_id & 3u;
    const uint32_t m    = tile_base8 + g;
    const uint32_t q_e  = (tile_cuts != nullptr && m < n_tiles) ? ((q_idx + (uint32_t)ld_cg_u8(&tile_cuts[m])) & 63u) : q_idx;
    const float4   q    = (m < n_tiles) ? ld_cg_f4(&X_quads[(size_t)m * 64u + q_e]) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    auto pack_e4 = [](float v0, float v1, float v2, float v3) -> uint32_t {
        const uint32_t h01 = (uint32_t)__half_as_ushort(__float2half_rn(v0))
                           | ((uint32_t)__half_as_ushort(__float2half_rn(v1)) << 16);
        const uint32_t h23 = (uint32_t)__half_as_ushort(__float2half_rn(v2))
                           | ((uint32_t)__half_as_ushort(__float2half_rn(v3)) << 16);
        return v14_cvt_f16x2_e4m3x2(h01) | (v14_cvt_f16x2_e4m3x2(h23) << 16);
    };
    auto e4_round = [](float v) -> float {
        const uint32_t h = (uint32_t)__half_as_ushort(__float2half_rn(v));
        const uint16_t e = (uint16_t)v14_cvt_f16x2_e4m3x2(h);
        return __half2float(__ushort_as_half((uint16_t)(v14_cvt_e4m3x2_f16x2(e) & 0xFFFFu)));
    };
    auto split3 = [&](float v, float& s0, float& s1, float& s2) {
        s0 = e4_round(v);
        const float r1 = v - s0;
        s1 = e4_round(r1 * 8.0f);
        const float r2 = r1 - s1 * 0.125f;
        s2 = e4_round(r2 * 64.0f);
    };

    if (t_in == 2u) {
        float base = 0.0f;
        if (is_step0 && t_rel > 0 && m < n_tiles) {
            const uint32_t mq = ld_cg_u32(&mq_in[slot_base8 + g]);
            if (mq < 255u) {
                base = __half2float(__ushort_as_half((uint16_t)(BIAS_U16 + (mq << 4)))) - BIAS_F;
            }
        }
        const float n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        const float lb = v13_quad_lb(q) - n2;
        const float sh = fmaxf(-380.0f, fminf(380.0f, base + lb - 0.0625f));
        float sh0, sh1, sh2;
        split3(-sh, sh0, sh1, sh2);
        return pack_e4(1.0f, 1.0f, sh0, sh1);
    }

    float x0[4], x1[4], x2[4];
    split3(-2.0f * q.x, x0[0], x1[0], x2[0]);
    split3(-2.0f * q.y, x0[1], x1[1], x2[1]);
    split3(-2.0f * q.z, x0[2], x1[2], x2[2]);
    split3(-2.0f * q.w, x0[3], x1[3], x2[3]);
    if (t_in == 0u) return pack_e4(x0[0], x0[1], x0[2], x0[3]);
    if (t_in == 1u) return pack_e4(x1[0], x1[1], x1[2], x1[3]);
    return pack_e4(x2[0], x2[1], x2[2], x2[3]);
}

// ============================================================================
// V14 Zero-SHFL Coalesced Xpose BP Flushers & Unified Xpose BP Reader
// ============================================================================
__device__ __forceinline__ void flush_bp_v14_xpose_b3(
    uint8_t* __restrict__ step_ptr, uint32_t state, const uint32_t b[8], uint32_t t_in, bool half_only, uint64_t pol_ef)
{
    const uint32_t t0 = b[0] & 7u, t1 = (b[0] >> 16) & 7u, t2 = b[1] & 7u, t3 = (b[1] >> 16) & 7u;
    const uint32_t t4 = b[2] & 7u, t5 = (b[2] >> 16) & 7u, t6 = b[3] & 7u, t7 = (b[3] >> 16) & 7u;
    const size_t idx = ((size_t)state << 2) | (size_t)t_in;
    if (half_only) {
        const uint32_t w32 = t0 | (t1 << 3) | (t2 << 6) | (t3 << 9) | (t4 << 12) | (t5 << 15) | (t6 << 18) | (t7 << 21);
        st_bp_na_ef_u32(&reinterpret_cast<uint32_t*>(step_ptr)[idx], w32, pol_ef);
    } else {
        const uint32_t t8 = b[4] & 7u, t9 = (b[4] >> 16) & 7u;
        const uint32_t ta = b[5] & 7u, tb = (b[5] >> 16) & 7u, tc = b[6] & 7u, td = (b[6] >> 16) & 7u;
        const uint32_t te = b[7] & 7u, tf = (b[7] >> 16) & 7u;
        const uint32_t w32 = t0 | (t1 << 3) | (t2 << 6) | (t3 << 9) | (t4 << 12) | (t5 << 15)
                           | (t6 << 18) | (t7 << 21) | (t8 << 24) | (t9 << 27) | ((tf & 3u) << 30);
        const uint16_t w16 = (uint16_t)(ta | (tb << 3) | (tc << 6) | (td << 9) | (te << 12) | ((tf >> 2) << 15));
        st_bp_na_ef_u32(&reinterpret_cast<uint32_t*>(step_ptr)[idx], w32, pol_ef);
        st_bp_na_ef_u16(&reinterpret_cast<uint16_t*>(step_ptr + (131072u * 16u))[idx], w16, pol_ef);
    }
}

__device__ __forceinline__ void flush_bp_v14_xpose_b4(
    uint8_t* __restrict__ step_ptr, uint32_t state, const uint32_t b[8], uint32_t t_in, bool half_only, uint64_t pol_ef)
{
    const uint32_t lo = (b[0] & 0xFu) | (((b[0] >> 16) & 0xFu) << 4)
                      | ((b[1] & 0xFu) << 8)  | (((b[1] >> 16) & 0xFu) << 12)
                      | ((b[2] & 0xFu) << 16) | (((b[2] >> 16) & 0xFu) << 20)
                      | ((b[3] & 0xFu) << 24) | (((b[3] >> 16) & 0xFu) << 28);
    const size_t idx = ((size_t)state << 2) | (size_t)t_in;
    if (half_only) {
        st_bp_na_ef_u32(&reinterpret_cast<uint32_t*>(step_ptr)[idx], lo, pol_ef);
    } else {
        const uint32_t hi = (b[4] & 0xFu) | (((b[4] >> 16) & 0xFu) << 4)
                          | ((b[5] & 0xFu) << 8)  | (((b[5] >> 16) & 0xFu) << 12)
                          | ((b[6] & 0xFu) << 16) | (((b[6] >> 16) & 0xFu) << 20)
                          | ((b[7] & 0xFu) << 24) | (((b[7] >> 16) & 0xFu) << 28);
        st_bp_na_ef_u64(&reinterpret_cast<uint2*>(step_ptr)[idx], make_uint2(lo, hi), pol_ef);
    }
}

__device__ __forceinline__ void flush_bp_v14_xpose_b5(
    uint8_t* __restrict__ step_ptr, uint32_t state,
    uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3, uint32_t k4, uint32_t k5,
    uint32_t t_in, uint64_t pol_ef)
{
    const uint32_t lo = (k0 & 31u) | (((k0 >> 16) & 31u) << 5)
                      | ((k1 & 31u) << 10) | (((k1 >> 16) & 31u) << 15)
                      | ((k2 & 31u) << 20) | (((k2 >> 16) & 31u) << 25);
    const uint32_t hi = (k3 & 31u) | (((k3 >> 16) & 31u) << 5)
                      | ((k4 & 31u) << 10) | (((k4 >> 16) & 31u) << 15)
                      | ((k5 & 31u) << 20) | (((k5 >> 16) & 31u) << 25);
    st_bp_na_ef_u64(&reinterpret_cast<uint2*>(step_ptr)[((size_t)state << 2) | (size_t)t_in], make_uint2(lo, hi), pol_ef);
}

template <int B, bool USE_CG>
__device__ __forceinline__ uint32_t v14_read_bp_xpose(
    const uint8_t* __restrict__ step_u8, uint32_t slice_bt, uint32_t ml, uint32_t u_state)
{
    auto rd_u16 = [&](const uint16_t* p) -> uint16_t { if constexpr (USE_CG) return ld_cg_u16(p); else return *p; };
    auto rd_u32 = [&](const uint32_t* p) -> uint32_t { if constexpr (USE_CG) return ld_cg_u32(p); else return *p; };
    auto rd_u64 = [&](const uint2* p) -> uint2       { if constexpr (USE_CG) return ld_cg_u64(p); else return *p; };
    const uint32_t tg   = ml >> 3;
    const uint32_t t_in = (ml >> 1) & 3u;
    const uint32_t sub  = ml & 1u;
    const uint32_t slot = (tg << 1) | sub;
    const size_t   idx  = ((size_t)u_state << 2) | (size_t)t_in;
    if constexpr (B == 3) {
        if (slot < 10u) {
            return (rd_u32(&reinterpret_cast<const uint32_t*>(step_u8)[idx]) >> (slot * 3u)) & 7u;
        } else if (slot < 15u) {
            return ((uint32_t)rd_u16(&reinterpret_cast<const uint16_t*>(step_u8 + (131072u * 16u))[idx]) >> ((slot - 10u) * 3u)) & 7u;
        } else {
            const uint32_t lo2 = (rd_u32(&reinterpret_cast<const uint32_t*>(step_u8)[idx]) >> 30) & 3u;
            const uint32_t hi1 = ((uint32_t)rd_u16(&reinterpret_cast<const uint16_t*>(step_u8 + (131072u * 16u))[idx]) >> 15) & 1u;
            return lo2 | (hi1 << 2);
        }
    } else if constexpr (B == 4) {
        if (slice_bt <= 32u) {
            return (rd_u32(&reinterpret_cast<const uint32_t*>(step_u8)[idx]) >> (slot << 2)) & 0xFu;
        } else {
            const uint2 w = rd_u64(&reinterpret_cast<const uint2*>(step_u8)[idx]);
            return (((slot < 8u) ? w.x : w.y) >> ((slot & 7u) << 2)) & 0xFu;
        }
    } else {
        const uint2 w = rd_u64(&reinterpret_cast<const uint2*>(step_u8)[idx]);
        return (((slot < 6u) ? w.x : w.y) >> ((slot < 6u ? slot : (slot - 6u)) * 5u)) & 31u;
    }
}

// ============================================================================
// Unified Per-Batch Disjoint BP Addressing & Tight Vector/Planar Flushers
//   Formats (100% Zero-OOB for ALL n_tiles >= 1):
//     - M=32 slices (B=3,4,5):
//         bt32 >= min_pack_bt -> step_stride = 4*B*N_STATES (PACK24 / PACK32 / PACK40_N8)
//         bt32 <  min_pack_bt -> step_stride = (N_STATES/8)*B*bt32 (PLANAR)
//     - M=16 slices (B=4 when cur_nt <= 48):
//         bt16 >= min_pack16  -> step_stride = 8*N_STATES (PACK16)
//         bt16 <  min_pack16  -> step_stride = (N_STATES/8)*4*bt16 (PLANAR)
// ============================================================================

template <int B>
__device__ __forceinline__ size_t v13_batch_step_stride(
    uint32_t bt, uint32_t min_pack_bt, bool is_m16_pack = false, bool is_b5_m48 = false)
{
    constexpr size_t N_STATES = (size_t)1u << (20 - B);
    if constexpr (B == 5) {
        if (is_b5_m48) return 30u * N_STATES; // 20 (PACK40) + 10 (PACK20) = 30*N_STATES (983,040 B)
    }
    if (bt >= min_pack_bt) {
        if constexpr (B == 4) {
            if (is_m16_pack) return 8u * N_STATES;
        }
        if constexpr (B == 5) {
            if (is_m16_pack) return 10u * N_STATES; // PACK20 (16 tiles x 5 bits = 10 B/state)
        }
        return (size_t)(4 * B) * N_STATES;
    }
    return (N_STATES >> 3) * (size_t)B * (size_t)bt;
}

template <int B>
__device__ __forceinline__ uint8_t* v13_batch_step_ptr(
    uint8_t* __restrict__ bp,
    uint32_t tile_base,
    uint32_t bt,
    uint32_t alloc_steps,
    uint32_t min_pack_bt,
    uint32_t step_rel,
    bool is_m16_pack = false,
    bool is_b5_m48 = false)
{
    constexpr size_t N_STATES = (size_t)1u << (20 - B);
    uint8_t* batch_base = bp + (size_t)tile_base * (size_t)alloc_steps * N_STATES;
    return batch_base + (size_t)step_rel * v13_batch_step_stride<B>(bt, min_pack_bt, is_m16_pack, is_b5_m48);
}

template <int B>
__device__ __forceinline__ const uint8_t* v13_batch_step_ptr_const(
    const uint8_t* __restrict__ bp,
    uint32_t tile_base,
    uint32_t bt,
    uint32_t alloc_steps,
    uint32_t min_pack_bt,
    uint32_t step_rel,
    bool is_m16_pack = false,
    bool is_b5_m48 = false)
{
    constexpr size_t N_STATES = (size_t)1u << (20 - B);
    const uint8_t* batch_base = bp + (size_t)tile_base * (size_t)alloc_steps * N_STATES;
    return batch_base + (size_t)step_rel * v13_batch_step_stride<B>(bt, min_pack_bt, is_m16_pack, is_b5_m48);
}

__device__ __forceinline__ void st_bp_na_ef_u32_pred(uint32_t* ptr, uint32_t val, uint64_t pol_ef, uint32_t pred) {
    asm volatile("{\n\t.reg .pred %%p;\n\tsetp.ne.u32 %%p, %3, 0;\n\t@%%p st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;\n\t}\n"
        :: "l"(ptr), "r"(val), "l"(pol_ef), "r"(pred) : "memory");
}

__device__ __forceinline__ void st_bp_na_ef_u16_pred(uint16_t* ptr, uint16_t val, uint64_t pol_ef, uint32_t pred) {
    asm volatile("{\n\t.reg .pred %%p;\n\tsetp.ne.u32 %%p, %3, 0;\n\t@%%p st.global.L1::no_allocate.L2::cache_hint.u16 [%0], %1, %2;\n\t}\n"
        :: "l"(ptr), "h"(val), "l"(pol_ef), "r"(pred) : "memory");
}

// Hoisted 32-bit PACK24 flusher for B=3 M=32 (0 IMAD.WIDE, 0 BRA.DIV, 0 WARPSYNC.ALL, L2::evict_first!)
__device__ __forceinline__ void flush_bp_v13_pack24_fast(
    uint32_t* __restrict__ bp_lane_step,
    uint32_t g8,
    uint32_t bk01_0, uint32_t bk23_0, uint32_t bk01_1, uint32_t bk23_1,
    uint32_t t_in,
    uint64_t pol_ef)
{
    const uint32_t p0  = (bk01_0 & 7u) | ((bk01_0 >> 13) & 0x38u);
    const uint32_t p1  = (bk23_0 & 7u) | ((bk23_0 >> 13) & 0x38u);
    const uint32_t p2  = (bk01_1 & 7u) | ((bk01_1 >> 13) & 0x38u);
    const uint32_t p3  = (bk23_1 & 7u) | ((bk23_1 >> 13) & 0x38u);
    const uint32_t w24 = p0 | (p1 << 6) | (p2 << 12) | (p3 << 18);
    const uint32_t w_nxt = __shfl_down_sync(0xFFFFFFFFu, w24, 1);
    const uint32_t sh_r  = t_in << 3;
    const uint32_t word  = (w24 >> sh_r) | (w_nxt << (24u - sh_r));
    st_bp_na_ef_u32_pred(bp_lane_step + (size_t)g8 * 24u, word, pol_ef, (uint32_t)(t_in < 3u));
}

__device__ __forceinline__ uint32_t pack32_b4_lane(
    uint32_t bk01_0, uint32_t bk23_0, uint32_t bk01_1, uint32_t bk23_1)
{
    const uint32_t p0 = (bk01_0 & 0xFu) | ((bk01_0 >> 12) & 0xF0u);
    const uint32_t p1 = (bk23_0 & 0xFu) | ((bk23_0 >> 12) & 0xF0u);
    const uint32_t p2 = (bk01_1 & 0xFu) | ((bk01_1 >> 12) & 0xF0u);
    const uint32_t p3 = (bk23_1 & 0xFu) | ((bk23_1 >> 12) & 0xF0u);
    return p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
}

__device__ __forceinline__ void flush_bp_v13_pack32_n8_b4_cs(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t k01_0, uint32_t k23_0, uint32_t k01_1, uint32_t k23_1,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    const uint32_t w = pack32_b4_lane(k01_0, k23_0, k01_1, k23_1);
    uint32_t* bp_u32 = reinterpret_cast<uint32_t*>(step_ptr);
    st_bp_na_ef_u32(&bp_u32[((size_t)g8 << 5) | (size_t)lane_id], w, pol_ef);
}

__device__ __forceinline__ void flush_bp_v13_pack32_n16_b4_cs(
    uint8_t* __restrict__ step_ptr,
    uint32_t g16,
    uint32_t k01_0a, uint32_t k23_0a, uint32_t k01_1a, uint32_t k23_1a,
    uint32_t k01_0b, uint32_t k23_0b, uint32_t k01_1b, uint32_t k23_1b,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    const uint32_t wa = pack32_b4_lane(k01_0a, k23_0a, k01_1a, k23_1a);
    const uint32_t wb = pack32_b4_lane(k01_0b, k23_0b, k01_1b, k23_1b);
    uint32_t* bp_u32 = reinterpret_cast<uint32_t*>(step_ptr);
    const size_t g8_a = (size_t)g16 << 1;
    st_bp_na_ef_u32(&bp_u32[(g8_a << 5) | (size_t)lane_id], wa, pol_ef);
    st_bp_na_ef_u32(&bp_u32[((g8_a | 1u) << 5) | (size_t)lane_id], wb, pol_ef);
}

// B=4 M=16 tight PACK16 (0.5 B/state/tile = 8*N_STATES/step, 100% coalesced 128B STG.NA.EF.32!)
__device__ __forceinline__ void flush_bp_v13_pack16_m16_n16_b4_cs(
    uint8_t* __restrict__ step_ptr,
    uint32_t g16,
    uint32_t k01_a, uint32_t k23_a, uint32_t k01_b, uint32_t k23_b,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    const uint32_t wa = (k01_a & 0xFu) | ((k01_a >> 12) & 0xF0u)
                      | ((k23_a & 0xFu) << 8) | (((k23_a >> 16) & 0xFu) << 12);
    const uint32_t wb = (k01_b & 0xFu) | ((k01_b >> 12) & 0xF0u)
                      | ((k23_b & 0xFu) << 8) | (((k23_b >> 16) & 0xFu) << 12);
    uint32_t* bp_u32 = reinterpret_cast<uint32_t*>(step_ptr);
    st_bp_na_ef_u32(&bp_u32[((size_t)g16 << 5) | (size_t)lane_id], wa | (wb << 16), pol_ef);
}

// B=5 Universal Coalesced PACK40_N8 (20*N_STATES = 655,360 B/step, L2::evict_first!)
//   step_ptr[0 .. 524288)      : uint32_t lo32[(g8 << 5) | lane_id] (128B coalesced)
//   step_ptr[524288 .. 655360) : uint8_t  hi8 [(g8 << 5) | lane_id] ( 32B coalesced)
__device__ __forceinline__ void flush_bp_v13_pack40_n8_b5_cs(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t bk01_0, uint32_t bk23_0, uint32_t bk01_1, uint32_t bk23_1,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    const uint32_t k0 = bk01_0 & 31u, k1 = (bk01_0 >> 16) & 31u;
    const uint32_t k2 = bk23_0 & 31u, k3 = (bk23_0 >> 16) & 31u;
    const uint32_t k4 = bk01_1 & 31u, k5 = (bk01_1 >> 16) & 31u;
    const uint32_t k6 = bk23_1 & 31u, k7 = (bk23_1 >> 16) & 31u;
    const uint32_t lo32 = k0 | (k1 << 5) | (k2 << 10) | (k3 << 15)
                        | (k4 << 20) | (k5 << 25) | ((k6 & 3u) << 30);
    const uint8_t  hi8  = (uint8_t)((k6 >> 2) | (k7 << 3));
    const size_t   idx  = ((size_t)g8 << 5) | (size_t)lane_id;
    st_bp_na_ef_u32(&reinterpret_cast<uint32_t*>(step_ptr)[idx], lo32, pol_ef);
    st_bp_na_ef_u8(&step_ptr[524288u + idx], hi8, pol_ef);
}

// B=5 Coalesced PACK20_N8 (16 tiles x 5 bits = 10*N_STATES = 327,680 B/step, L2::evict_first!)
//   step_ptr[0 .. 262144)      : uint16_t lo16[(g8 << 5) | lane_id] (64B coalesced, 0 shfl!)
//   step_ptr[262144 .. 327680) : uint16_t hi16[(g8 << 3) | g]       (16B coalesced across g=0..7!)
__device__ __forceinline__ void flush_bp_v13_pack20_n8_b5_ef(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t bk01, uint32_t bk23,
    uint32_t g, uint32_t t_in, uint32_t lane_id,
    uint64_t pol_ef)
{
    const uint32_t k0 = bk01 & 31u, k1 = (bk01 >> 16) & 31u;
    const uint32_t k2 = bk23 & 31u, k3 = (bk23 >> 16) & 31u;
    const uint32_t w20 = k0 | (k1 << 5) | (k2 << 10) | (k3 << 15);
    const size_t   idx = ((size_t)g8 << 5) | (size_t)lane_id;
    st_bp_na_ef_u16(&reinterpret_cast<uint16_t*>(step_ptr)[idx], (uint16_t)(w20 & 0xFFFFu), pol_ef);
    uint32_t hi4  = (w20 >> 16) & 0xFu;
    uint32_t hi8  = hi4 | (__shfl_xor_sync(0xFFFFFFFFu, hi4, 1) << 4);
    uint32_t hi16 = hi8 | (__shfl_xor_sync(0xFFFFFFFFu, hi8, 2) << 8);
    uint16_t* p_hi = reinterpret_cast<uint16_t*>(step_ptr + 262144u);
    st_bp_na_ef_u16_pred(&p_hi[((size_t)g8 << 3) | (size_t)g], (uint16_t)(hi16 & 0xFFFFu), pol_ef, (uint32_t)(t_in == 0u));
}

// Bit-planar PLANAR tail flusher (M=32, stride `bt`, L2::evict_first!)
template <int B>
__device__ __forceinline__ void flush_bp_v13_planar_tail_n8(
    uint8_t* __restrict__ step_ptr,
    uint32_t bt,
    uint32_t g8,
    uint32_t bk01_0, uint32_t bk23_0, uint32_t bk01_1, uint32_t bk23_1,
    uint32_t g, uint32_t t_in,
    uint64_t pol_ef)
{
    const uint32_t n0 = t_in << 1, n1 = n0 + 1u;
    const uint32_t ml = (t_in << 3) | g;
    const size_t base = ((size_t)g8 * (size_t)B) * (size_t)bt;
    #pragma unroll 1
    for (uint32_t bit = 0u; bit < (uint32_t)B; ++bit) {
        uint32_t v0 = (((bk01_0 >> bit) & 1u) << n0) | (((bk01_0 >> (16u + bit)) & 1u) << n1);
        v0 |= __shfl_xor_sync(0xFFFFFFFFu, v0, 1); v0 |= __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
        uint32_t v1 = (((bk23_0 >> bit) & 1u) << n0) | (((bk23_0 >> (16u + bit)) & 1u) << n1);
        v1 |= __shfl_xor_sync(0xFFFFFFFFu, v1, 1); v1 |= __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
        uint32_t v2 = (((bk01_1 >> bit) & 1u) << n0) | (((bk01_1 >> (16u + bit)) & 1u) << n1);
        v2 |= __shfl_xor_sync(0xFFFFFFFFu, v2, 1); v2 |= __shfl_xor_sync(0xFFFFFFFFu, v2, 2);
        uint32_t v3 = (((bk23_1 >> bit) & 1u) << n0) | (((bk23_1 >> (16u + bit)) & 1u) << n1);
        v3 |= __shfl_xor_sync(0xFFFFFFFFu, v3, 1); v3 |= __shfl_xor_sync(0xFFFFFFFFu, v3, 2);
        const uint8_t my_b = (t_in == 0u) ? (uint8_t)v0
                           : ((t_in == 1u) ? (uint8_t)v1
                           : ((t_in == 2u) ? (uint8_t)v2 : (uint8_t)v3));
        if (ml < bt) {
            st_bp_na_ef_u8(&step_ptr[base + (size_t)bit * (size_t)bt + (size_t)ml], my_b, pol_ef);
        }
    }
}

// Bit-planar PLANAR tail flusher (M=16, stride `bt <= 16`, L2::evict_first!)
template <int B>
__device__ __forceinline__ void flush_bp_v13_planar_m16_n8(
    uint8_t* __restrict__ step_ptr,
    uint32_t bt,
    uint32_t g8,
    uint32_t bk01_0, uint32_t bk23_0,
    uint32_t g, uint32_t t_in,
    uint64_t pol_ef)
{
    const uint32_t n0 = t_in << 1, n1 = n0 + 1u;
    const uint32_t ml = (t_in << 3) | g;
    const size_t base = ((size_t)g8 * (size_t)B) * (size_t)bt;
    #pragma unroll 1
    for (uint32_t bit = 0u; bit < (uint32_t)B; ++bit) {
        uint32_t v0 = (((bk01_0 >> bit) & 1u) << n0) | (((bk01_0 >> (16u + bit)) & 1u) << n1);
        v0 |= __shfl_xor_sync(0xFFFFFFFFu, v0, 1); v0 |= __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
        uint32_t v1 = (((bk23_0 >> bit) & 1u) << n0) | (((bk23_0 >> (16u + bit)) & 1u) << n1);
        v1 |= __shfl_xor_sync(0xFFFFFFFFu, v1, 1); v1 |= __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
        if (ml < bt) {
            st_bp_na_ef_u8(&step_ptr[base + (size_t)bit * (size_t)bt + (size_t)ml],
                           (t_in == 0u) ? (uint8_t)v0 : (uint8_t)v1, pol_ef);
        }
    }
}

// ============================================================================
// Unified BP Reader (USE_CG=false for Phase B L1-cached! USE_CG=true for Phase C & k_pair_back!)
// ============================================================================

template <int B, bool USE_CG>
__device__ __forceinline__ uint32_t v13_read_bp_step(
    const uint8_t* __restrict__ step_u8,
    uint32_t bt,
    bool use_planar,
    bool is_m16_pack,
    uint32_t ml,
    uint32_t u_state,
    bool is_b5_m48 = false)
{
    auto rd_u8 = [&](const uint8_t* p) -> uint8_t {
        if constexpr (USE_CG) return ld_cg_u8(p);
        else return *p;
    };
    auto rd_u16 = [&](const uint16_t* p) -> uint16_t {
        if constexpr (USE_CG) return ld_cg_u16(p);
        else return *p;
    };
    auto rd_u32 = [&](const uint32_t* p) -> uint32_t {
        if constexpr (USE_CG) return ld_cg_u32(p);
        else return *p;
    };

    if (use_planar) {
        const uint32_t g8   = u_state >> 3;
        const uint32_t r    = u_state & 7u;
        const size_t   base = ((size_t)g8 * (size_t)B) * (size_t)bt + (size_t)ml;
        uint32_t pred = 0u;
        #pragma unroll
        for (int b = 0; b < B; ++b) {
            const uint32_t w = (uint32_t)rd_u8(&step_u8[base + (size_t)b * (size_t)bt]);
            pred |= ((w >> r) & 1u) << b;
        }
        return pred;
    }
    const uint32_t g      = ml & 7u;
    const uint32_t quad_m = ml >> 3;
    if constexpr (B == 3) {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(step_u8);
        const uint32_t g8 = u_state >> 3, r = u_state & 7u, t_in = r >> 1, is_n1 = r & 1u;
        const size_t base = (size_t)g8 * 24u;
        uint32_t w24;
        if (t_in == 0u) {
            w24 = rd_u32(&p[base + g]) & 0xFFFFFFu;
        } else if (t_in == 1u) {
            w24 = (rd_u32(&p[base + g]) >> 24) | ((rd_u32(&p[base + 8u + g]) & 0xFFFFu) << 8);
        } else if (t_in == 2u) {
            w24 = (rd_u32(&p[base + 8u + g]) >> 16) | ((rd_u32(&p[base + 16u + g]) & 0xFFu) << 16);
        } else {
            w24 = (rd_u32(&p[base + 16u + g]) >> 8) & 0xFFFFFFu;
        }
        return (w24 >> ((quad_m * 2u + is_n1) * 3u)) & 7u;
    } else if constexpr (B == 4) {
        const uint32_t r = u_state & 7u, t_in = r >> 1, is_n1 = r & 1u;
        if (is_m16_pack) {
            const uint32_t g16 = u_state >> 4, is_b = (u_state >> 3) & 1u;
            const size_t idx = ((size_t)g16 << 5) | ((size_t)g << 2) | (size_t)t_in;
            const uint32_t* p   = reinterpret_cast<const uint32_t*>(step_u8);
            const uint32_t  u   = rd_u32(&p[idx]);
            const uint32_t  w16 = is_b ? (u >> 16) : (u & 0xFFFFu);
            return (w16 >> ((quad_m * 2u + is_n1) * 4u)) & 0xFu;
        } else {
            const uint32_t g8 = u_state >> 3;
            const uint32_t* p = reinterpret_cast<const uint32_t*>(step_u8);
            const uint32_t  w = rd_u32(&p[((size_t)g8 << 5) | ((size_t)g << 2) | (size_t)t_in]);
            return (w >> ((quad_m * 2u + is_n1) * 4u)) & 0xFu;
        }
    } else {
        const uint32_t g8 = u_state >> 3, r = u_state & 7u, t_in = r >> 1, is_n1 = r & 1u;
        if (is_m16_pack || (is_b5_m48 && ml >= 32u)) {
            const uint8_t*  p20   = (is_b5_m48 && ml >= 32u) ? (step_u8 + 655360u) : step_u8;
            const uint32_t  ml16  = ml & 15u;
            const uint32_t  g16   = ml16 & 7u;
            const uint32_t  qm16  = ml16 >> 3;
            const uint16_t* p_lo  = reinterpret_cast<const uint16_t*>(p20);
            const uint16_t* p_hi  = reinterpret_cast<const uint16_t*>(p20 + 262144u);
            const uint32_t  lo16  = (uint32_t)rd_u16(&p_lo[((size_t)g8 << 5) | ((size_t)g16 << 2) | (size_t)t_in]);
            const uint32_t  hi16  = (uint32_t)rd_u16(&p_hi[((size_t)g8 << 3) | (size_t)g16]);
            const uint32_t  w20   = lo16 | (((hi16 >> (t_in << 2)) & 0xFu) << 16);
            return (w20 >> ((qm16 * 2u + is_n1) * 5u)) & 31u;
        }
        const uint32_t* p_lo = reinterpret_cast<const uint32_t*>(step_u8);
        const uint8_t*  p_hi = step_u8 + 524288u;
        const size_t    idx  = ((size_t)g8 << 5) | ((size_t)g << 2) | (size_t)t_in;
        const uint32_t  lo32 = rd_u32(&p_lo[idx]);
        const uint32_t  hi8  = (uint32_t)rd_u8(&p_hi[idx]);
        const uint64_t  w40  = (uint64_t)lo32 | ((uint64_t)hi8 << 32);
        return (uint32_t)((w40 >> ((quad_m * 2u + is_n1) * 5u)) & 31u);
    }
}

// ============================================================================
// Zero-Scatter Cone BP Reader (shared by Phase C Backtrack & k_pair_back!)
//   - Deterministic tree steps (t <= T_TREE_LAST): 2-insn recovery from s0!
//   - B=3 t=5: coalesced 1-bit u32 ballot + deterministic top 2 bits of s0!
//   - Backward cone steps (t >= T_CONE_END): coalesced cone-index u8!
// ============================================================================

template <int B>
__device__ __forceinline__ uint32_t v13_read_cone_bp_step(
    const uint8_t* __restrict__ step_u8,
    uint32_t bt,
    uint32_t ml,
    int t_step,
    uint32_t s0,
    uint32_t u_state)
{
    constexpr uint32_t Ws          = 20u - (uint32_t)B;
    constexpr uint32_t P           = 1u << B;
    constexpr int      T_TREE_LAST = (B == 3) ? 4 : ((B == 4) ? 3 : 2);

    if (t_step <= T_TREE_LAST) {
        return (s0 >> (Ws - (uint32_t)(t_step + 1) * (uint32_t)B)) & (P - 1u);
    }
    if constexpr (B == 3) {
        if (t_step == 5) {
            const uint32_t stride_w = (bt <= 16u) ? bt : 32u;
            const uint32_t q11      = u_state >> 6;
            const uint32_t y4_hi    = (u_state >> 5) & 1u;
            const uint32_t bit_idx  = u_state & 31u;
            const uint32_t w_bp     = ld_cg_u32(
                &reinterpret_cast<const uint32_t*>(step_u8)[(size_t)q11 * (2u * stride_w) + (size_t)y4_hi * stride_w + ml]);
            return ((s0 & 3u) << 1) | ((w_bp >> bit_idx) & 1u);
        }
        if (t_step == 58) {
            const uint32_t s59_hi = u_state >> 3;
            const uint32_t is_1   = (u_state >> 2) & 1u;
            const uint8_t  v      = ld_cg_u8(&step_u8[(size_t)s59_hi * bt + ml]);
            return is_1 ? (((uint32_t)v >> 3) & 7u) : ((uint32_t)v & 7u);
        }
        if (t_step == 59) {
            const uint32_t h    = u_state >> 6;
            const uint32_t is_1 = (u_state >> 5) & 1u;
            const uint8_t  v    = ld_cg_u8(&step_u8[(size_t)h * bt + ml]);
            return is_1 ? (((uint32_t)v >> 3) & 7u) : ((uint32_t)v & 7u);
        }
        if (t_step == 60) return (uint32_t)ld_cg_u8(&step_u8[(size_t)ml * 512u + (u_state >> 8)]);
        if (t_step == 61) return (uint32_t)ld_cg_u8(&step_u8[(size_t)ml * 64u  + (u_state >> 11)]);
        if (t_step == 62) return (uint32_t)ld_cg_u8(&step_u8[(size_t)ml * 8u   + (u_state >> 14)]);
        return (uint32_t)ld_cg_u8(&step_u8[ml]); // t == 63
    } else if constexpr (B == 4) {
        if (t_step == 60) return (uint32_t)ld_cg_u8(&step_u8[(size_t)(u_state >> 4) * bt + ml]);
        if (t_step == 61) return (uint32_t)ld_cg_u8(&step_u8[(size_t)ml * 256u + (u_state >> 8)]);
        if (t_step == 62) return (uint32_t)ld_cg_u8(&step_u8[(size_t)ml * 16u  + (u_state >> 12)]);
        return (uint32_t)ld_cg_u8(&step_u8[ml]); // t == 63
    } else {
        if (t_step == 61) return (uint32_t)ld_cg_u8(&step_u8[(size_t)(u_state >> 5) * bt + ml]);
        if (t_step == 62) return (uint32_t)ld_cg_u8(&step_u8[(size_t)ml * 32u + (u_state >> 10)]);
        return (uint32_t)ld_cg_u8(&step_u8[ml]); // t == 63
    }
}

// ============================================================================
// Exact FP32 Edge Cost from `g_q7x_lut_pre4` (shared by Cones & Phase B WAVA!)
// ============================================================================

__device__ __forceinline__ float v13_edge_cost_from_w(uint32_t w, float4 q) {
    const float c0 = (float)((int)((w >>  2) & 7u) - 3);
    const float c1 = (float)((int)((w >>  5) & 7u) - 3);
    const float c2 = (float)((int)((w >> 10) & 7u) - 3);
    const float c3 = (float)((int)((w >> 13) & 7u) - 3);
    const float n2 = (float)((w >> 18) & 63u);
    return n2 - 2.0f * (q.x * c0 + q.y * c1 + q.z * c2 + q.w * c3);
}

__device__ __forceinline__ float v13_edge_cost(uint32_t e, float4 q) {
    return v13_edge_cost_from_w(__ldg(&g_q7x_lut_pre4[e]), q);
}

#include "v18_cone64_gss.cuh"

// ============================================================================
// Phase B: L1-Cached 512/1024-Thread Parallel Top-1024 Backtrack (~25x faster!)
//   - dp_mode: 0 = u2 M32 (W slices of 32), 1 = u1 M16 (W slices of 16),
//              2 = u4 M64 (1 wave of up to 64 tiles = 2 slices of 32!)
//   - Uses USE_CG=false (L1-cached) on disjoint Phase-A `args.bp` slices
//     written once before grid_barrier_v13! Keeps ld_cg_* on `dp_cur_bank` & `slot`.
// ============================================================================

template <int B>
__device__ __noinline__ void v13_wava_eval_checkpoint(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    const void* __restrict__ dp_cur_bank,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t wave_tile_base,
    uint32_t wave_n_tiles,
    uint32_t u_n_tiles,
    int dp_mode, // 0=u2 M32, 1=u1 M16, 2=u4 M64, 3=u2 E2M6 M64, 4=B5 M48 (u2+u1)
    uint32_t mq_final_slot,
    int bp_t0,
    uint32_t min_pk_in,
    bool is_m16_pack,
    bool is_gss,
    bool allow_short_bridge = true)
{
    constexpr uint32_t Ws        = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES  = 1u << Ws;
    constexpr int      T_CK      = v13_wava_steps<B>();
    constexpr int      LOV       = T_CK - 64;
    constexpr uint32_t K_B       = v13_phaseb_k<B>();
    constexpr uint32_t N_PAR     = v13_phaseb_par<B>();
    constexpr uint32_t N_PAR_W   = N_PAR >> 5;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    uint8_t*  sm_u8    = reinterpret_cast<uint8_t*>(s_dyn_smem);
    constexpr uint32_t OFF_X    = K_B * 4u;
    uint32_t* s_cand   = reinterpret_cast<uint32_t*>(sm_u8 + 0u);
    float4*   s_X_tile = reinterpret_cast<float4*>(sm_u8 + OFF_X);
    uint32_t* s_hist   = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1024u); // 64 bins!
    float*    s_rc     = reinterpret_cast<float*>(sm_u8 + OFF_X + 1280u);
    uint32_t* s_rs     = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1408u);
    int32_t*  s_rtb    = reinterpret_cast<int32_t*>(sm_u8 + OFF_X + 1536u);
    uint32_t* s_meta   = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1664u);
    uint32_t* s_hi_u32 = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1792u);
    uint16_t* s_hi_u16 = reinterpret_cast<uint16_t*>(sm_u8 + OFF_X + 1792u);

    const bool is_b5_m48 = (B == 5) && (dp_mode == 4 || dp_mode == 3);
    const bool is_xpose  = (dp_mode == 5);

    auto read_bp = [&](const uint8_t* sp, uint32_t slice_bt_l, bool use_pl, uint32_t ml_l, uint32_t st_l) -> uint32_t {
        if (is_xpose) return v14_read_bp_xpose<B, false>(sp, slice_bt_l, ml_l, st_l);
        return v13_read_bp_step<B, false>(sp, slice_bt_l, use_pl, is_m16_pack, ml_l, st_l, is_b5_m48);
    };

    #pragma unroll 1
    for (uint32_t t_slot = blockIdx.x; t_slot < wave_n_tiles; t_slot += gridDim.x) {
        const uint32_t tile_idx = wave_tile_base + t_slot;
        if (tile_idx >= u_n_tiles) continue;

        const uint32_t slice_max  = is_xpose ? ((B == 5) ? 48u : 64u)
                                  : (is_b5_m48 ? 48u : (is_m16_pack ? 16u : 32u));
        const uint32_t slice_tb   = (is_xpose && B == 5) ? ((tile_idx / 48u) * 48u)
                                  : (is_xpose ? (tile_idx & ~63u)
                                  : (is_b5_m48 ? ((tile_idx / 48u) * 48u)
                                  : (is_m16_pack ? (tile_idx & ~15u) : (tile_idx & ~31u))));
        const uint32_t slice_bt   = (slice_tb + slice_max <= u_n_tiles) ? slice_max : (u_n_tiles - slice_tb);
        const uint32_t ml         = tile_idx - slice_tb;
        const bool     use_planar = (!is_xpose) && (!is_b5_m48) && (slice_bt < min_pk_in);
        const uint8_t* batch_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
        const size_t   step_stride   = is_xpose
            ? ((B == 3) ? ((slice_bt <= 32u) ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 24u))
                        : ((B == 4 && slice_bt <= 32u) ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 32u)))
            : v13_batch_step_stride<B>(slice_bt, min_pk_in, is_m16_pack, is_b5_m48);

        const uint32_t m_in_w = (is_b5_m48 || (is_xpose && B == 5)) ? (t_slot % 48u) : t_slot;
        const uint32_t g_m    = m_in_w & 7u;
        const uint32_t is_hi  = (m_in_w >> 3) & 1u;

        // 1. Load tile X quads + zero 64-bin histogram + meta counters
        if (!is_gss && tid < 64u) {
            s_X_tile[tid] = ld_cg_f4(&X_quads[(size_t)tile_idx * 64u + tid]);
            s_hist[tid]   = 0u;
        }
        if (tid < 8u) s_meta[tid] = 0u;
        __syncthreads();

        // 2. 1-Scan Fast-Path (E2M6 / V14 Xpose / GSS) / 3-Scan (FP16) Adaptive Top-K_B Collect!
        if (dp_mode == 3 || dp_mode == 5) {
            const uint32_t mn_q  = is_gss ? 0u : ld_cg_u32(&g_e2m6_mq[mq_final_slot][t_slot]);
            const uint32_t w_l   = (B == 5) ? (t_slot / 48u) : (t_slot >> 6);
            const uint32_t b_idx = (B == 5) ? ((t_slot % 48u) >> 3) : ((t_slot >> 3) & 7u);
            const uint32_t b_sh  = (b_idx & 3u) << 3;
            const uint32_t xp_m  = (B == 5) ? (t_slot % 48u) : (t_slot & 63u);
            const uint32_t xp_tg = xp_m >> 3;
            const uint32_t xp_ti = (xp_m >> 1) & 3u;
            const uint32_t xp_sh = (((xp_tg & 1u) << 1) | (xp_m & 1u)) << 3;
            const uint2* dp_u2   = reinterpret_cast<const uint2*>(dp_cur_bank)
                                 + (size_t)w_l * (size_t)N_STATES * ((is_xpose && B == 5) ? 6u : 8u);

            auto load_q8 = [&](uint32_t s) -> uint32_t {
                if (is_xpose) {
                    if constexpr (B == 5) {
                        if (xp_tg < 4u) {
                            const uint2 u2 = ld_cg_u64(&dp_u2[(size_t)s * 6u + xp_ti]);
                            return (((xp_tg >= 2u) ? u2.y : u2.x) >> xp_sh) & 0xFFu;
                        } else {
                            const uint32_t u32 = ld_cg_u32(&reinterpret_cast<const uint32_t*>(dp_u2 + (size_t)s * 6u + 4u)[xp_ti]);
                            return (u32 >> xp_sh) & 0xFFu;
                        }
                    } else {
                        const uint2 u2 = ld_cg_u64(&dp_u2[(size_t)s * 8u + ((xp_tg & 4u) | xp_ti)]);
                        return ((((xp_tg >> 1) & 1u) ? u2.y : u2.x) >> xp_sh) & 0xFFu;
                    }
                } else {
                    const uint2 u2 = ld_cg_u64(&dp_u2[(size_t)s * 8u + g_m]);
                    return (((b_idx >= 4u) ? u2.y : u2.x) >> b_sh) & 0xFFu;
                }
            };

            uint32_t bq = 256u, bs = 0u;
            #pragma unroll 1
            for (uint32_t s = tid; s < N_STATES; s += 1024u) {
                const uint32_t q8 = load_q8(s);
                if (q8 < bq || (q8 == bq && s < bs)) { bq = q8; bs = s; }
#if !V13_BELLMAN_ONLY
                if (!is_gss) {
                    const uint32_t dq = (q8 >= mn_q) ? (q8 - mn_q) : 0u;
                    const uint32_t bin = (dq < 63u) ? dq : 63u;
                    if (dq == 0u) {
                        if (s_meta[6] < K_B) {
                            const uint32_t p0 = atomicAdd(&s_meta[6], 1u);
                            if (p0 < K_B) s_cand[p0] = s;
                        }
                    } else if (dq == 1u) {
                        if (s_meta[7] < K_B) {
                            const uint32_t p1 = atomicAdd(&s_meta[7], 1u);
                            if (p1 < K_B) s_hi_u32[p1] = s;
                        }
                    }
                    const uint32_t m_eq = __match_any_sync(0xFFFFFFFFu, bin);
                    if (lane_id == (uint32_t)(__ffs(m_eq) - 1)) atomicAdd(&s_hist[bin], (uint32_t)__popc(m_eq));
                }
#endif
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const uint32_t oq = __shfl_xor_sync(0xFFFFFFFFu, bq, off);
                const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (oq < bq || (oq == bq && os < bs)) { bq = oq; bs = os; }
            }
            if (lane_id == 0u) { s_rc[warp_id] = (float)bq; s_rs[warp_id] = bs; }
            __syncthreads();
            if (tid == 0u) {
                float fc = s_rc[0]; uint32_t fs = s_rs[0];
                #pragma unroll 1
                for (int w = 1; w < 32; ++w) {
                    if (s_rc[w] < fc || (s_rc[w] == fc && s_rs[w] < fs)) { fc = s_rc[w]; fs = s_rs[w]; }
                }
                s_meta[1] = fs;
#if !V13_BELLMAN_ONLY
                if (is_gss) {
                    s_cand[0] = fs;
                    s_meta[4] = 1u;
                } else {
                    const uint32_t c0 = (s_meta[6] < K_B) ? s_meta[6] : K_B;
                    const uint32_t c1 = (s_meta[7] < K_B) ? s_meta[7] : K_B;
                    if (c0 + c1 >= K_B) {
                        s_meta[2] = 99u;
                        s_meta[3] = c0;
                        s_meta[4] = K_B;
                        if (c0 > 0u) s_cand[0] = fs;
                    } else {
                        s_cand[0] = fs;
                        uint32_t cum = 0u, bcut = 63u;
                        for (uint32_t b = 0u; b < 64u; ++b) {
                            if (cum + s_hist[b] >= K_B) { bcut = b; break; }
                            cum += s_hist[b];
                        }
                        const uint32_t n_below = (bcut > 0u && cum > 0u) ? (cum - 1u) : 0u;
                        s_meta[2] = bcut;
                        s_meta[3] = 1u;
                        s_meta[4] = 1u + n_below;
                    }
                }
#else
                s_cand[0] = fs;
                s_meta[4] = 1u;
#endif
            }
            __syncthreads();

#if !V13_BELLMAN_ONLY
            if (!is_gss) {
                if (s_meta[2] == 99u) {
                    const uint32_t c0 = s_meta[3];
                    if (tid >= c0 && tid < K_B) s_cand[tid] = s_hi_u32[tid - c0];
                } else {
                    const uint32_t ms   = s_meta[1];
                    const uint32_t bcut = s_meta[2];
                    #pragma unroll 1
                    for (uint32_t s = tid; s < N_STATES; s += 1024u) {
                        if (s == ms) continue;
                        const uint32_t q8 = load_q8(s);
                        const uint32_t dq = (q8 >= mn_q) ? (q8 - mn_q) : 0u;
                        const uint32_t bin = (dq < 63u) ? dq : 63u;
                        if (bin < bcut) {
                            const uint32_t pos = atomicAdd(&s_meta[3], 1u);
                            if (pos < K_B) s_cand[pos] = s;
                        } else if (bin == bcut) {
                            if (s_meta[4] < K_B) {
                                const uint32_t pos = atomicAdd(&s_meta[4], 1u);
                                if (pos < K_B) s_cand[pos] = s;
                            }
                        }
                    }
                }
            }
#endif
        } else {
            auto load_dp_f = [&](uint32_t s) -> float {
                uint32_t v2;
                if (dp_mode == 4) {
                    const uint32_t w_l   = t_slot / 48u;
                    const uint32_t sub_m = m_in_w >> 4;
                    if (sub_m < 2u) {
                        const uint2* dp_lo = reinterpret_cast<const uint2*>(dp_cur_bank)
                                           + (size_t)w_l * (size_t)N_STATES * 8u;
                        const uint2 u2 = ld_cg_u64(&dp_lo[(size_t)s * 8u + g_m]);
                        v2 = sub_m ? u2.y : u2.x;
                    } else {
                        const uint32_t* dp_hi = reinterpret_cast<const uint32_t*>(
                                                    reinterpret_cast<const uint8_t*>(dp_cur_bank) + 6u * 1024u * 1024u)
                                              + (size_t)w_l * (size_t)N_STATES * 8u;
                        v2 = ld_cg_u32(&dp_hi[(size_t)s * 8u + g_m]);
                    }
                } else if (dp_mode == 1) {
                    const uint32_t w_l = t_slot >> 4;
                    const uint32_t* dp_u1 = reinterpret_cast<const uint32_t*>(dp_cur_bank)
                                          + (size_t)w_l * (size_t)N_STATES * 8u;
                    v2 = ld_cg_u32(&dp_u1[(size_t)s * 8u + g_m]);
                } else if (dp_mode == 2) {
                    const uint32_t w_l   = t_slot >> 6;
                    const uint32_t sub_m = (t_slot >> 4) & 3u;
                    const uint4* dp_u4 = reinterpret_cast<const uint4*>(dp_cur_bank)
                                       + (size_t)w_l * (size_t)N_STATES * 8u;
                    const uint4 u4 = ld_cg_u128(&dp_u4[(size_t)s * 8u + g_m]);
                    v2 = (sub_m == 0u) ? u4.x : ((sub_m == 1u) ? u4.y : ((sub_m == 2u) ? u4.z : u4.w));
                } else {
                    const uint32_t w_l   = t_slot >> 5;
                    const uint32_t sub_m = (t_slot >> 4) & 1u;
                    const uint2* dp_u2 = reinterpret_cast<const uint2*>(dp_cur_bank)
                                       + (size_t)w_l * (size_t)N_STATES * 8u;
                    const uint2 u2 = ld_cg_u64(&dp_u2[(size_t)s * 8u + g_m]);
                    v2 = sub_m ? u2.y : u2.x;
                }
                return __half2float(is_hi ? unpack_hi_h(v2) : unpack_lo_h(v2));
            };

            float bc = FLT_MAX; uint32_t bs = 0u;
            #pragma unroll 1
            for (uint32_t s = tid; s < N_STATES; s += 1024u) {
                const float v = load_dp_f(s);
                if (v < bc || (v == bc && s < bs)) { bc = v; bs = s; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    oc = __shfl_xor_sync(0xFFFFFFFFu, bc, off);
                const uint32_t os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
                if (oc < bc || (oc == bc && os < bs)) { bc = oc; bs = os; }
            }
            if (lane_id == 0u) { s_rc[warp_id] = bc; s_rs[warp_id] = bs; }
            __syncthreads();
            if (tid == 0u) {
                float fc = s_rc[0]; uint32_t fs = s_rs[0];
                #pragma unroll 1
                for (int w = 1; w < 32; ++w) {
                    if (s_rc[w] < fc || (s_rc[w] == fc && s_rs[w] < fs)) { fc = s_rc[w]; fs = s_rs[w]; }
                }
                s_meta[0] = __float_as_uint(fc);
                s_meta[1] = fs;
                s_cand[0] = fs;
                s_meta[4] = 1u;
            }
            __syncthreads();

#if !V13_BELLMAN_ONLY
            if (!is_gss) {
                const float    mn = __uint_as_float(s_meta[0]);
                const uint32_t ms = s_meta[1];
                #pragma unroll 1
                for (uint32_t s = tid; s < N_STATES; s += 1024u) {
                    const float v = load_dp_f(s);
                    int b = (v < 60000.0f) ? (int)((v - mn) * 8.0f) : 63;
                    b = (b < 0) ? 0 : ((b > 63) ? 63 : b);
                    const uint32_t m_eq = __match_any_sync(0xFFFFFFFFu, (uint32_t)b);
                    if (lane_id == (uint32_t)(__ffs(m_eq) - 1)) atomicAdd(&s_hist[b], (uint32_t)__popc(m_eq));
                }
                __syncthreads();
                if (tid == 0u) {
                    uint32_t cum = 0u, bcut = 63u;
                    for (uint32_t b = 0u; b < 64u; ++b) {
                        if (cum + s_hist[b] >= K_B) { bcut = b; break; }
                        cum += s_hist[b];
                    }
                    const uint32_t n_below = (bcut > 0u && cum > 0u) ? (cum - 1u) : 0u;
                    s_meta[2] = bcut;
                    s_meta[3] = 1u;
                    s_meta[4] = 1u + n_below;
                }
                __syncthreads();

                const int bcut = (int)s_meta[2];
                // V16 deterministic boundary-bin scatter (warp-ballot + 32-warp prefix in s_rc!)
                uint32_t* s_wcnt = reinterpret_cast<uint32_t*>(s_rc);
                #pragma unroll 1
                for (uint32_t s_base = 0u; s_base < N_STATES; s_base += 1024u) {
                    const uint32_t s = s_base + tid;
                    uint32_t is_bcut = 0u;
                    if (s != ms) {
                        const float v = load_dp_f(s);
                        int b = (v < 60000.0f) ? (int)((v - mn) * 8.0f) : 63;
                        b = (b < 0) ? 0 : ((b > 63) ? 63 : b);
                        if (b < bcut) {
                            const uint32_t pos = atomicAdd(&s_meta[3], 1u);
                            if (pos < K_B) s_cand[pos] = s;
                        } else if (b == bcut) {
                            is_bcut = 1u;
                        }
                    }
                    const uint32_t bm = __ballot_sync(0xFFFFFFFFu, is_bcut);
                    const uint32_t rk = (uint32_t)__popc(bm & ((1u << lane_id) - 1u));
                    if (lane_id == 0u) s_wcnt[warp_id] = (uint32_t)__popc(bm);
                    __syncthreads();
                    if (tid == 0u) {
                        uint32_t acc = 0u;
                        for (uint32_t w = 0u; w < 32u; ++w) {
                            const uint32_t c = s_wcnt[w];
                            s_wcnt[w] = acc;
                            acc += c;
                        }
                        s_meta[5] = acc;
                    }
                    __syncthreads();
                    if (is_bcut != 0u) {
                        const uint32_t pos = s_meta[4] + s_wcnt[warp_id] + rk;
                        if (pos < K_B) s_cand[pos] = s;
                    }
                    __syncthreads();
                    if (tid == 0u) s_meta[4] += s_meta[5];
                    __syncthreads();
                }
            }
#endif
        }
        __syncthreads();

        // GSS 64-step open-Viterbi fast emit: 1 direct backtrack straight into slot->edges, 0 Phase C!
        if (is_gss) {
            if (tid == 0u) {
                uint32_t st = s_meta[1];
                #pragma unroll 1
                for (int t_b = V13_GSS_T - 1; t_b >= V13_GSS_T - 64; --t_b) {
                    const uint8_t* sp = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                    const uint32_t p  = read_bp(sp, slice_bt, use_planar, ml, st);
                    const uint32_t e  = (p << Ws) | st;
                    st_cg_i32(&slot->edges[tile_idx][(uint32_t)(t_b & 63)], (int32_t)e);
                    st = e >> B;
                }
                st_cg_u8(&slot->closed[tile_idx], 1u);
            }
            __syncthreads();
            continue;
        }

        const uint32_t cand_cnt = (s_meta[4] < K_B) ? s_meta[4] : K_B;

        // 3. Parallel Top-K_B Backtrack (when !V13_BELLMAN_ONLY)
        float    my_best_c  = 1e30f;
        uint32_t my_best_st = 0u;
        int32_t  my_best_tb = -1;

#if !V13_BELLMAN_ONLY
#if V14_PHASEB_DEDUP
        // 3. Stage 1-4 Bit-Exact t=64 SMEM Hash-Dedup + Unique Cycle Scorer (9x-23x fewer cold BP reads, 0 global atomics!)
        {
            static_assert(LOV < 32, "hi17_mask requires LOV < 32");
            constexpr uint32_t U_MAX = 256u;
            uint32_t* s_ht_key  = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 1792u); // 2048 B [512]
            uint32_t* s_u_s64   = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 3840u); // 1024 B [256]
            uint32_t* s_lo_hi17 = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 4864u); // 1024 B [256]
            uint32_t* s_cyc_key = reinterpret_cast<uint32_t*>(sm_u8 + OFF_X + 5888u); //  512 B [128]
            uint16_t* s_ht_uid  = reinterpret_cast<uint16_t*>(sm_u8 + OFF_X + 6400u); // 1024 B [512]
            uint16_t* s_u_of_ci = reinterpret_cast<uint16_t*>(sm_u8 + OFF_X + 7424u); // 2048 B [1024]
            uint16_t* s_lo_u16  = reinterpret_cast<uint16_t*>(sm_u8 + OFF_X + 9472u); // (LOV+1)*512 B

            if (tid < 512u) s_ht_key[tid] = 0xFFFFFFFFu;
            if (tid < 128u) s_cyc_key[tid] = 0xFFFFFFFFu;
            if (tid < N_PAR_W) { s_rc[tid] = 1e30f; s_rs[tid] = 0u; s_rtb[tid] = -1; }
            if (tid == 0u) s_meta[5] = 0u;
            __syncthreads();

            // Stage 1: Trace only the LOV hot steps (T_CK-1 -> 64) and deduplicate unique states at t=64
            if (tid < N_PAR) {
                #pragma unroll 1
                for (uint32_t ci = tid; ci < cand_cnt; ci += N_PAR) {
                    uint32_t st = s_cand[ci];
                    #pragma unroll 1
                    for (int t_b = T_CK - 1; t_b >= 64; --t_b) {
                        const uint8_t* sp = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                        const uint32_t pr = read_bp(sp, slice_bt, use_planar, ml, st);
                        st = ((pr << Ws) | st) >> B;
                    }
                    uint32_t h = (st * 2654435761u) & 511u;
                    uint32_t slot_h = 512u;
                    #pragma unroll 1
                    for (uint32_t probe = 0u; probe < 512u; ++probe) {
                        const uint32_t old = atomicCAS(&s_ht_key[h], 0xFFFFFFFFu, st);
                        if (old == 0xFFFFFFFFu) {
                            const uint32_t nu = atomicAdd(&s_meta[5], 1u);
                            s_ht_uid[h] = (uint16_t)nu;
                            if (nu < U_MAX) s_u_s64[nu] = st;
                            slot_h = h;
                            break;
                        } else if (old == st) {
                            slot_h = h;
                            break;
                        }
                        h = (h + 1u) & 511u;
                    }
                    s_u_of_ci[ci] = (uint16_t)slot_h;
                }
            }
            __syncthreads();

            const uint32_t U_tot = s_meta[5];
            if (U_tot <= U_MAX) {
                // Stage 2: ONLY U_tot (~45..114!) unique states trace the 64 cold steps t=63 -> bp_t0!
                if (tid < U_tot) {
                    uint32_t st = s_u_s64[tid];
                    uint32_t hi17 = 0u;
                    #pragma unroll 1
                    for (int t_b = 63; t_b >= bp_t0; --t_b) {
                        const uint8_t* sp = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                        const uint32_t pr = read_bp(sp, slice_bt, use_planar, ml, st);
                        st = ((pr << Ws) | st) >> B;
                        if (t_b <= LOV) {
                            s_lo_u16[(uint32_t)t_b * U_MAX + tid] = (uint16_t)(st & 0xFFFFu);
                            if constexpr (B == 3) hi17 |= ((st >> 16) & 1u) << (uint32_t)t_b;
                        }
                    }
                    if constexpr (B == 3) s_lo_hi17[tid] = hi17;
                }
                __syncthreads();

                // Stage 3: Match state[64+idx] == state[idx] for idx = LOV..bp_t0 & collect unique (t_b, st)
                if (tid < N_PAR) {
                    #pragma unroll 1
                    for (uint32_t ci = tid; ci < cand_cnt; ci += N_PAR) {
                        const uint32_t sh = (uint32_t)s_u_of_ci[ci];
                        if (sh >= 512u) continue;
                        const uint32_t uid = (uint32_t)s_ht_uid[sh];
                        if (uid >= U_tot) continue;
                        uint32_t st = s_cand[ci];
                        #pragma unroll 1
                        for (int idx = LOV; idx >= bp_t0; --idx) {
                            uint32_t lo_st = (uint32_t)s_lo_u16[(uint32_t)idx * U_MAX + uid];
                            if constexpr (B == 3) lo_st |= ((s_lo_hi17[uid] >> (uint32_t)idx) & 1u) << 16;
                            if (st == lo_st) {
                                const uint32_t key = ((uint32_t)idx << 17) | st;
                                uint32_t ch = (key * 2654435761u) & 127u;
                                #pragma unroll 1
                                for (uint32_t p = 0u; p < 128u; ++p) {
                                    const uint32_t old = atomicCAS(&s_cyc_key[ch], 0xFFFFFFFFu, key);
                                    if (old == 0xFFFFFFFFu || old == key) break;
                                    ch = (ch + 1u) & 127u;
                                }
                                break;
                            }
                            if (idx > bp_t0) {
                                const uint8_t* sp = batch_bp_base + (size_t)(64 + idx - 1 - bp_t0) * step_stride;
                                const uint32_t pr = read_bp(sp, slice_bt, use_planar, ml, st);
                                st = ((pr << Ws) | st) >> B;
                            }
                        }
                    }
                }
                __syncthreads();

                // Stage 4: Score ONLY the ~2..6 unique closed cycles (<= 128 threads = 4 warps!)
                if (tid < 128u) {
                    const uint32_t key = s_cyc_key[tid];
                    if (key != 0xFFFFFFFFu) {
                        const int32_t  t_b = (int32_t)(key >> 17);
                        const uint32_t st  = key & 0x1FFFFu;
                        uint32_t s2 = st;
                        float cc = 0.0f;
                        #pragma unroll 1
                        for (int k = 63; k >= 0; --k) {
                            const uint8_t* sp2 = batch_bp_base + (size_t)(t_b + k - bp_t0) * step_stride;
                            const uint32_t p2  = read_bp(sp2, slice_bt, use_planar, ml, s2);
                            const uint32_t e2  = (p2 << Ws) | s2;
                            cc += v13_edge_cost(e2, s_X_tile[(uint32_t)((t_b + k) & 63)]);
                            s2 = e2 >> B;
                        }
                        if (s2 == st) { my_best_c = cc; my_best_st = st; my_best_tb = t_b; }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_best_c,  off);
                        const uint32_t ost = __shfl_xor_sync(0xFFFFFFFFu, my_best_st, off);
                        const int32_t  otb = __shfl_xor_sync(0xFFFFFFFFu, my_best_tb, off);
                        if (oc < my_best_c || (oc == my_best_c && (otb < my_best_tb || (otb == my_best_tb && ost < my_best_st)))) {
                            my_best_c = oc; my_best_st = ost; my_best_tb = otb;
                        }
                    }
                    if (lane_id == 0u) {
                        s_rc[warp_id]  = my_best_c;
                        s_rs[warp_id]  = my_best_st;
                        s_rtb[warp_id] = my_best_tb;
                    }
                }
            } else {
                // Rare overflow (>256 unique states at t=64): exact bit-identical V13 direct fallback!
                if (tid < N_PAR) {
                    uint32_t hi17_mask = 0u;
                    auto store_hi = [&](int idx, uint32_t val) {
                        s_hi_u16[(uint32_t)idx * N_PAR + tid] = (uint16_t)(val & 0xFFFFu);
                        if constexpr (B == 3) {
                            const uint32_t bit = 1u << (uint32_t)idx;
                            hi17_mask = (val & 0x10000u) ? (hi17_mask | bit) : (hi17_mask & ~bit);
                        }
                    };
                    auto load_hi = [&](int idx) -> uint32_t {
                        uint32_t v = (uint32_t)s_hi_u16[(uint32_t)idx * N_PAR + tid];
                        if constexpr (B == 3) v |= ((hi17_mask >> (uint32_t)idx) & 1u) << 16;
                        return v;
                    };
                    #pragma unroll 1
                    for (uint32_t ci = tid; ci < cand_cnt; ci += N_PAR) {
                        uint32_t st = s_cand[ci];
                        store_hi(LOV, st);
                        #pragma unroll 1
                        for (int t_b = T_CK - 1; t_b >= bp_t0; --t_b) {
                            const uint8_t* sp = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                            const uint32_t pred = read_bp(sp, slice_bt, use_planar, ml, st);
                            st = ((pred << Ws) | st) >> B;
                            if (t_b >= 64) store_hi(t_b - 64, st);
                            if (t_b <= LOV && st == load_hi(t_b)) {
                                uint32_t s2 = st;
                                float cc = 0.0f;
                                #pragma unroll 1
                                for (int k = 63; k >= 0; --k) {
                                    const uint8_t* sp2 = batch_bp_base + (size_t)(t_b + k - bp_t0) * step_stride;
                                    const uint32_t p2  = read_bp(sp2, slice_bt, use_planar, ml, s2);
                                    const uint32_t e2  = (p2 << Ws) | s2;
                                    cc += v13_edge_cost(e2, s_X_tile[(uint32_t)((t_b + k) & 63)]);
                                    s2 = e2 >> B;
                                }
                                if (s2 == st && cc < my_best_c) { my_best_c = cc; my_best_st = st; my_best_tb = t_b; }
                                break;
                            }
                        }
                    }
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_best_c,  off);
                        const uint32_t ost = __shfl_xor_sync(0xFFFFFFFFu, my_best_st, off);
                        const int32_t  otb = __shfl_xor_sync(0xFFFFFFFFu, my_best_tb, off);
                        if (oc < my_best_c || (oc == my_best_c && (otb < my_best_tb || (otb == my_best_tb && ost < my_best_st)))) {
                            my_best_c = oc; my_best_st = ost; my_best_tb = otb;
                        }
                    }
                    if (lane_id == 0u) {
                        s_rc[warp_id]  = my_best_c;
                        s_rs[warp_id]  = my_best_st;
                        s_rtb[warp_id] = my_best_tb;
                    }
                }
            }
        }
        __syncthreads();
#else
        if (tid < N_PAR) {
            static_assert(LOV < 32, "hi17_mask requires LOV < 32");
            uint32_t hi17_mask = 0u;
            auto store_hi = [&](int idx, uint32_t val) {
                s_hi_u16[(uint32_t)idx * N_PAR + tid] = (uint16_t)(val & 0xFFFFu);
                if constexpr (B == 3) {
                    const uint32_t bit = 1u << (uint32_t)idx;
                    hi17_mask = (val & 0x10000u) ? (hi17_mask | bit) : (hi17_mask & ~bit);
                }
            };
            auto load_hi = [&](int idx) -> uint32_t {
                uint32_t v = (uint32_t)s_hi_u16[(uint32_t)idx * N_PAR + tid];
                if constexpr (B == 3) v |= ((hi17_mask >> (uint32_t)idx) & 1u) << 16;
                return v;
            };

            #pragma unroll 1
            for (uint32_t ci = tid; ci < cand_cnt; ci += N_PAR) {
                uint32_t st = s_cand[ci];
                store_hi(LOV, st);
                #pragma unroll 1
                for (int t_b = T_CK - 1; t_b >= bp_t0; --t_b) {
                    const uint8_t* sp = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                    const uint32_t pred = read_bp(sp, slice_bt, use_planar, ml, st);
                    st = ((pred << Ws) | st) >> B;
                    if (t_b >= 64) {
                        store_hi(t_b - 64, st);
                    }
                    if (t_b <= LOV && st == load_hi(t_b)) {
                        uint32_t s2 = st;
                        float cc = 0.0f;
                        #pragma unroll 1
                        for (int k = 63; k >= 0; --k) {
                            const uint8_t* sp2 = batch_bp_base + (size_t)(t_b + k - bp_t0) * step_stride;
                            const uint32_t p2  = read_bp(sp2, slice_bt, use_planar, ml, s2);
                            const uint32_t e2  = (p2 << Ws) | s2;
                            cc += v13_edge_cost(e2, s_X_tile[(uint32_t)((t_b + k) & 63)]);
                            s2 = e2 >> B;
                        }
                        if (s2 == st && cc < my_best_c) {
                            my_best_c  = cc;
                            my_best_st = st;
                            my_best_tb = t_b;
                        }
                        break;
                    }
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_best_c,  off);
                const uint32_t ost = __shfl_xor_sync(0xFFFFFFFFu, my_best_st, off);
                const int32_t  otb = __shfl_xor_sync(0xFFFFFFFFu, my_best_tb, off);
                if (oc < my_best_c) { my_best_c = oc; my_best_st = ost; my_best_tb = otb; }
            }
            if (lane_id == 0u) {
                s_rc[warp_id]  = my_best_c;
                s_rs[warp_id]  = my_best_st;
                s_rtb[warp_id] = my_best_tb;
            }
        }
        __syncthreads();
#endif
#else
        (void)cand_cnt;
        if (tid < 32u) { s_rc[tid] = 1e30f; s_rs[tid] = 0u; s_rtb[tid] = -1; }
        __syncthreads();
#endif

#if V13_BELLMAN_TRUNK
        // 3B. 4-TRUNK RELATIVE-GATED BELLMAN FIXED-POINT CLOSURE (ONLY on unclosed tiles!):
        if (tid == 0u) {
            uint32_t has_nat = 0u;
            for (uint32_t w = 0u; w < N_PAR_W; ++w) {
                if (s_rtb[w] >= 0) { has_nat = 1u; break; }
            }
            s_meta[5] = has_nat;
        }
        __syncthreads();
        if (s_meta[5] == 0u) {
            const uint32_t n_trk = (cand_cnt < 4u) ? cand_cnt : 4u;
            if (tid < n_trk) {
                uint32_t st = s_cand[tid];
                constexpr int TRK_LO = LOV / 2;
                constexpr int TRK_HI = TRK_LO + 64;
                float tc = 0.0f;
                #pragma unroll 1
                for (int t_b = T_CK - 1; t_b >= bp_t0; --t_b) {
                    const uint8_t* sp = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                    const uint32_t p  = read_bp(sp, slice_bt, use_planar, ml, st);
                    const uint32_t e  = (p << Ws) | st;
                    if (t_b >= TRK_LO && t_b < TRK_HI) tc += v13_edge_cost(e, s_X_tile[(uint32_t)(t_b & 63)]);
                    st = e >> B;
                    if (t_b <= LOV) s_hi_u32[(tid << 5) | (uint32_t)t_b] = st;
                }
                s_hist[tid] = __float_as_uint(tc);
            }
            __syncthreads();
            if (tid == 0u) {
                float best_tc = __uint_as_float(s_hist[0]);
                uint32_t best_ci = 0u;
                for (uint32_t c = 1u; c < n_trk; ++c) {
                    const float tc = __uint_as_float(s_hist[c]);
                    if (tc < best_tc) { best_tc = tc; best_ci = c; }
                }
                float q2_sum = 0.0f;
                #pragma unroll 1
                for (int q = 0; q < 64; ++q) {
                    const float4 xq = s_X_tile[q];
                    q2_sum += xq.x * xq.x + xq.y * xq.y + xq.z * xq.z + xq.w * xq.w;
                }
                const float best_mse = fmaxf(best_tc + q2_sum, 0.01f);
                s_cand[0] = s_cand[best_ci]; // best FP32 trunk for Phase C pin too!
                s_meta[6] = __float_as_uint(best_tc + best_mse * (float)V13_BT_REL_MARGIN);
            }
            __syncthreads();
            if (warp_id < n_trk) {
                const float    cost_cap = __uint_as_float(s_meta[6]);
                const uint32_t bt_min   = (bp_t0 > V13_BT_TB_MIN) ? (uint32_t)bp_t0 : (uint32_t)V13_BT_TB_MIN;
                float    bt_c  = 1e30f;
                uint32_t bt_st = 0u;
                int32_t  bt_tb = -1;
                if (lane_id >= bt_min && lane_id <= (uint32_t)LOV) {
                    const int t_b = (int)lane_id;
                    uint32_t r = s_hi_u32[(warp_id << 5) | lane_id];
                    #pragma unroll 1
                    for (int it = 0; it < 2; ++it) {
                        uint32_t s2 = r;
                        float cc = 0.0f;
                        #pragma unroll 1
                        for (int k = 63; k >= 0; --k) {
                            const uint8_t* sp2 = batch_bp_base + (size_t)(t_b + k - bp_t0) * step_stride;
                            const uint32_t p2  = read_bp(sp2, slice_bt, use_planar, ml, s2);
                            const uint32_t e2  = (p2 << Ws) | s2;
                            cc += v13_edge_cost(e2, s_X_tile[(uint32_t)((t_b + k) & 63)]);
                            s2 = e2 >> B;
                        }
                        if (s2 == r) {
                            if (cc <= cost_cap) {
                                bt_c  = cc;
                                bt_st = r;
                                bt_tb = t_b;
                            }
                            break;
                        }
                        r = s2;
                    }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, bt_c,  off);
                    const uint32_t ost = __shfl_xor_sync(0xFFFFFFFFu, bt_st, off);
                    const int32_t  otb = __shfl_xor_sync(0xFFFFFFFFu, bt_tb, off);
                    if (oc < bt_c) { bt_c = oc; bt_st = ost; bt_tb = otb; }
                }
                if (lane_id == 0u && bt_tb >= 0) {
                    s_rc[warp_id]  = bt_c;
                    s_rs[warp_id]  = bt_st;
                    s_rtb[warp_id] = bt_tb;
                }
            }
            __syncthreads();
        }
#endif

        // 4. Thread 0 writes winning closed cycle (or midpoint fallback pin)
        if (tid == 0u) {
            float    wc  = s_rc[0];
            uint32_t wst = s_rs[0];
            int32_t  wtb = s_rtb[0];
            #pragma unroll 1
            for (uint32_t w = 1u; w < N_PAR_W; ++w) {
                if (s_rc[w] < wc || (s_rc[w] == wc && (s_rtb[w] < wtb || (s_rtb[w] == wtb && s_rs[w] < wst)))) {
                    wc = s_rc[w]; wst = s_rs[w]; wtb = s_rtb[w];
                }
            }
            if (wtb >= 0 && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                uint32_t s2 = wst;
                #pragma unroll 1
                for (int k = 63; k >= 0; --k) {
                    const uint8_t* sp2 = batch_bp_base + (size_t)(wtb + k - bp_t0) * step_stride;
                    const uint32_t p2  = read_bp(sp2, slice_bt, use_planar, ml, s2);
                    const uint32_t e2  = (p2 << Ws) | s2;
                    st_cg_i32(&slot->edges[tile_idx][(uint32_t)((wtb + k) & 63)], (int32_t)e2);
                    s2 = e2 >> B;
                }
                st_cg_f32(&slot->best_cost[tile_idx], wc);
                st_cg_u8(&slot->closed[tile_idx], 1u);
            }
            if (ld_cg_u8(&slot->closed[tile_idx]) == 0u) {
                uint32_t st0 = s_cand[0];
#if V13_SHORT_BRIDGE
                if (allow_short_bridge && !is_gss) {
                    constexpr int T_LO = v13_trunk_t_lo<B>();
                    constexpr int T_HI = v13_trunk_t_hi<B>();
                    #pragma unroll 1
                    for (int t_b = T_CK - 1; t_b >= T_HI; --t_b) {
                        const uint8_t* sp0 = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                        const uint32_t p0  = read_bp(sp0, slice_bt, use_planar, ml, st0);
                        st0 = ((p0 << Ws) | st0) >> B;
                    }
                    const uint32_t s_start = st0;
                    #pragma unroll 1
                    for (int t_b = T_HI - 1; t_b >= T_LO; --t_b) {
                        const uint8_t* sp0 = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                        const uint32_t p0  = read_bp(sp0, slice_bt, use_planar, ml, st0);
                        const uint32_t e0  = (p0 << Ws) | st0;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(t_b & 63)], (int32_t)e0);
                        st0 = e0 >> B;
                    }
                    st_cg_i32(&slot->pin_st[tile_idx],  (int32_t)s_start);
                    st_cg_i32(&slot->pin_end[tile_idx], (int32_t)st0);
                } else
#endif
                {
                    constexpr int FB_OFF_FULL = v13_wava_steps<B>() / 2;
                    #pragma unroll 1
                    for (int t_b = T_CK - 1; t_b >= FB_OFF_FULL; --t_b) {
                        const uint8_t* sp0 = batch_bp_base + (size_t)(t_b - bp_t0) * step_stride;
                        const uint32_t p0  = read_bp(sp0, slice_bt, use_planar, ml, st0);
                        st0 = ((p0 << Ws) | st0) >> B;
                    }
                    st_cg_i32(&slot->pin_st[tile_idx],  (int32_t)st0);
                    st_cg_i32(&slot->pin_end[tile_idx], (int32_t)st0);
                }
                v18_phasec_bump_unclosed();
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// V15.4 Coalesced All-Tiles-At-Once BI-WAVA Top-K Collector (33.5x less L2!)
//   Reads DP_f and DP_b with 100% contiguous 128B coalesced uint2 loads across
//   all 48 CTAs simultaneously -> cuts Phase B from ~6.2s down to ~0.4s!
// ============================================================================
template <int B>
__device__ __noinline__ void v15_biwava_collect_cands(
    const void* __restrict__ dp_f_bank,
    const void* __restrict__ dp_b_bank,
    uint2* __restrict__ s_dyn_smem,
    uint32_t* __restrict__ barrier,
    uint32_t& barrier_exp,
    uint32_t wave_n_tiles,
    uint32_t k_use)
{
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr uint32_t T_PER_W  = (B == 5) ? 48u : 64u;
    constexpr uint32_t B_PER_T  = (B == 5) ? 6u : 8u;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;
    const uint32_t g       = lane_id & 7u;
    const uint32_t W_loc   = (wave_n_tiles + T_PER_W - 1u) / T_PER_W;

    // Contiguous per-CTA state partition (multiples of 4 -> 100% coalesced 128B loads, 100% deterministic!)
    const uint32_t q4   = (N_STATES >> 2) / gridDim.x;
    const uint32_t r4   = (N_STATES >> 2) - q4 * gridDim.x;
    const uint32_t s_lo = ((blockIdx.x < r4) ? (blockIdx.x * (q4 + 1u)) : (r4 * (q4 + 1u) + (blockIdx.x - r4) * q4)) << 2;
    const uint32_t s_hi = s_lo + (((blockIdx.x < r4) ? (q4 + 1u) : q4) << 2);

    auto e2m6_to_f = [](uint32_t q) -> float {
        return __half2float(__ushort_as_half((uint16_t)(v13_e2m6_bias_u16<B>() + (q << 4))));
    };

    // Zero global accumulators (block 0 only; < 4 KiB)
    if (blockIdx.x == 0u && tid < wave_n_tiles) {
        st_cg_u64_s(&g_bi_mn64[tid], 0xFFFFFFFFFFFFFFFFull);
    }
    grid_barrier_v13(barrier, barrier_exp);

    // Pass 1: Coalesced deterministic 64-bit argmin (packed ((uint64_t)vu << 20) | s)
    unsigned long long* s_mn64 = reinterpret_cast<unsigned long long*>(s_dyn_smem); // 64*8 = 512 B
    #pragma unroll 1
    for (uint32_t wf = 0u; wf < W_loc; ++wf) {
        const uint2* dpf_w = reinterpret_cast<const uint2*>(dp_f_bank) + (size_t)wf * (size_t)N_STATES * 8u;
        const uint2* dpb_w = reinterpret_cast<const uint2*>(dp_b_bank) + (size_t)wf * (size_t)N_STATES * 8u;
        if (tid < 64u) s_mn64[tid] = 0xFFFFFFFFFFFFFFFFull;
        __syncthreads();

        uint64_t lmin[B_PER_T];
        #pragma unroll
        for (uint32_t bi = 0u; bi < B_PER_T; ++bi) lmin[bi] = 0xFFFFFFFFFFFFFFFFull;

        #pragma unroll 1
        for (uint32_t sb = s_lo; sb < s_hi; sb += 128u) {
            const uint32_t s = sb + (tid >> 3);
            if (s < s_hi) {
                const uint32_t idx = (s << 3) | g;
                const uint2 uf = ld_cg_u64(&dpf_w[idx]);
                const uint2 ub = ld_cg_u64(&dpb_w[idx]);
                #pragma unroll
                for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                    const uint32_t sh = (bi & 3u) << 3;
                    const uint32_t qf = (((bi >= 4u) ? uf.y : uf.x) >> sh) & 0xFFu;
                    const uint32_t qb = (((bi >= 4u) ? ub.y : ub.x) >> sh) & 0xFFu;
                    const uint32_t vu = __float_as_uint(e2m6_to_f(qf) + e2m6_to_f(qb));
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
            if (lane_id < 8u) atomicMin(&s_mn64[(bi << 3) | g], (unsigned long long)v);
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

    // Pass 2: Coalesced per-CTA 64-bin histogram (ZERO global atomics! Skips exact argmin s0!)
    uint32_t* s_hist  = reinterpret_cast<uint32_t*>(s_dyn_smem); // 64*64 = 16 KiB <= 32 KiB
    float*    s_mn_f  = reinterpret_cast<float*>(s_hist + 4096u);
    uint32_t* s_mins2 = reinterpret_cast<uint32_t*>(s_mn_f + 64u);
    #pragma unroll 1
    for (uint32_t wf = 0u; wf < W_loc; ++wf) {
        const uint2* dpf_w = reinterpret_cast<const uint2*>(dp_f_bank) + (size_t)wf * (size_t)N_STATES * 8u;
        const uint2* dpb_w = reinterpret_cast<const uint2*>(dp_b_bank) + (size_t)wf * (size_t)N_STATES * 8u;
        #pragma unroll 1
        for (uint32_t i = tid; i < 4096u; i += 1024u) s_hist[i] = 0u;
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
                const uint32_t idx = (s << 3) | g;
                const uint2 uf = ld_cg_u64(&dpf_w[idx]);
                const uint2 ub = ld_cg_u64(&dpb_w[idx]);
                #pragma unroll
                for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                    const uint32_t tl = (bi << 3) | g;
                    if (s == s_mins2[tl]) continue;
                    const uint32_t sh = (bi & 3u) << 3;
                    const uint32_t qf = (((bi >= 4u) ? uf.y : uf.x) >> sh) & 0xFFu;
                    const uint32_t qb = (((bi >= 4u) ? ub.y : ub.x) >> sh) & 0xFFu;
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

    // Parallel exact prefix sum across all 48 CTAs (<=3 tiles/CTA, <2 us!)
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

    // Pass 3: 100% Deterministic Coalesced Top-K scatter into g_bi_cand[ts][0..k_use-1]
    float*    s_mn3      = reinterpret_cast<float*>(s_dyn_smem);
    uint32_t* s_bc3      = reinterpret_cast<uint32_t*>(s_mn3 + 64u);
    uint32_t* s_mins3    = s_bc3 + 64u;
    uint32_t* s_off3     = s_mins3 + 64u;
    uint32_t* s_lim3     = s_off3 + 64u;
    uint32_t* s_emitted  = s_lim3 + 64u;
    uint32_t* s_straddle = s_emitted + 64u;
    uint32_t* s_wcnt     = s_straddle + 64u; // 32*8 = 256 u32
    uint32_t* s_wtot     = s_wcnt + 256u;    // 8 u32
    uint32_t* s_any_str  = s_wtot + 8u;      // 1 u32
    #pragma unroll 1
    for (uint32_t wf = 0u; wf < W_loc; ++wf) {
        const uint2* dpf_w = reinterpret_cast<const uint2*>(dp_f_bank) + (size_t)wf * (size_t)N_STATES * 8u;
        const uint2* dpb_w = reinterpret_cast<const uint2*>(dp_b_bank) + (size_t)wf * (size_t)N_STATES * 8u;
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
            uint2 uf = make_uint2(0u, 0u), ub = make_uint2(0u, 0u);
            if (valid) {
                const uint32_t idx = (s << 3) | g;
                uf = ld_cg_u64(&dpf_w[idx]);
                ub = ld_cg_u64(&dpb_w[idx]);
            }
            #pragma unroll
            for (uint32_t bi = 0u; bi < B_PER_T; ++bi) {
                const uint32_t tl = (bi << 3) | g;
                const uint32_t ts = wf * T_PER_W + tl;
                uint32_t is_str_hit = 0u;
                if (valid && ts < wave_n_tiles && s != s_mins3[tl]) {
                    const uint32_t sh = (bi & 3u) << 3;
                    const uint32_t qf = (((bi >= 4u) ? uf.y : uf.x) >> sh) & 0xFFu;
                    const uint32_t qb = (((bi >= 4u) ? ub.y : ub.x) >> sh) & 0xFFu;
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
                    const uint32_t m_g = __ballot_sync(0xFFFFFFFFu, is_str_hit) & (0x01010101u << g);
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
// V15.4 BI-WAVA Meet-in-the-Middle Evaluator (ZERO DP Scans! Reads g_bi_cand!)
//   - All 3 widths use uniform V13 packed BP (PACK24 / PACK32 / PACK40+20)!
//   - Unclosed tiles pin exact midpoint s_cand[0] at TM via slot->pin_shift!
// ============================================================================
template <int B, bool IS_GSS = false>
__device__ __noinline__ void v15_biwava_eval(
    const float4* __restrict__ X_quads,
    const uint8_t* __restrict__ bp,
    uint2* __restrict__ s_dyn_smem,
    WavaCacheSlot* __restrict__ slot,
    uint32_t wave_tile_base,
    uint32_t wave_n_tiles,
    uint32_t u_n_tiles,
    uint32_t min_pk_in)
{
    constexpr uint32_t Ws       = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES = 1u << Ws;
    constexpr int      OV       = IS_GSS ? v16_gss_ov<B>() : v15_ov<B>();
    constexpr int      TW       = 2 * OV + 1;
    constexpr int      TM       = v15_tm_sel<B, IS_GSS>();
    constexpr int      FB_OFF   = v13_wava_fb_offset<B>();
    constexpr uint32_t K_B      = IS_GSS ? v16_gss_k<B>() : ((B == 3) ? V15_K_B3 : ((B == 4) ? V15_K_B4 : V15_K_B5));
    constexpr uint32_t MAX_PAR_B4 = ((32768u - 2560u - ((K_B * 4u + 15u) & ~15u)) / (uint32_t)(TW * 6)) & ~31u;
    constexpr uint32_t N_PAR    = (K_B <= 64u) ? 64u
                                : ((K_B <= 128u) ? 128u
                                : ((B == 4) ? ((K_B < MAX_PAR_B4) ? ((K_B + 31u) & ~31u) : MAX_PAR_B4)
                                            : ((K_B <= 256u) ? 256u : ((K_B <= 384u) ? 384u : 512u))));
    constexpr uint32_t N_PAR_W  = N_PAR >> 5;

    auto is_better = [](float c1, int32_t i1, uint32_t s1, float c0, int32_t i0, uint32_t s0) -> bool {
        return (c1 < c0) || (c1 == c0 && (i1 < i0 || (i1 == i0 && s1 < s0)));
    };

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    uint8_t*  sm_u8    = reinterpret_cast<uint8_t*>(s_dyn_smem);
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

        const uint32_t cut = (uint32_t)ld_cg_u8(&slot->tile_cut[tile_idx]);

        // Uniform V13 packed BP addressing (32t for B=3,4; 48t M48 for B=5)
        const uint32_t slice_max = (B == 5) ? 48u : 32u;
        const uint32_t slice_tb  = (B == 5) ? ((tile_idx / 48u) * 48u) : (tile_idx & ~31u);
        const uint32_t slice_bt  = (slice_tb + slice_max <= u_n_tiles) ? slice_max : (u_n_tiles - slice_tb);
        const uint32_t ml        = tile_idx - slice_tb;
        const bool     f_planar  = (B != 5) && (slice_bt < min_pk_in);
        const uint8_t* f_bp_base = bp + (size_t)slice_tb * 64u * (size_t)N_STATES;
        const size_t   f_stride  = (B == 5) ? ((size_t)N_STATES * 30u)
                                            : v13_batch_step_stride<B>(slice_bt, min_pk_in, false, false);
        const uint8_t* b_bp_base = f_bp_base + v15_bwd_bp_off<B, IS_GSS>();
        const size_t   b_stride  = (B == 3) ? ((size_t)N_STATES * 12u)
                                 : ((B == 4) ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 30u));

        auto read_bp_f = [&](int k_f, uint32_t st_l) -> uint32_t {
            const uint8_t* sp = f_bp_base + (size_t)k_f * f_stride;
            return v13_read_bp_step<B, false>(sp, slice_bt, f_planar, false, ml, st_l, (B == 5));
        };
        auto read_bp_b = [&](int k_b, uint32_t st_l) -> uint32_t {
            const uint8_t* sp     = b_bp_base + (size_t)k_b * b_stride;
            const uint32_t st_rot = ((st_l << (uint32_t)B) | (st_l >> (Ws - (uint32_t)B))) & (N_STATES - 1u);
            return v13_read_bp_step<B, false>(sp, slice_max, false, false, ml, st_rot, (B == 5));
        };

        // 1. Load pre-collected Top-K_B candidates + tile X quads + norm2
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

        // 2. Parallel 2-Sided Meet-in-the-Middle Trace (1 single round!)

        if (tid < N_PAR) {
            float    my_best_c   = 1e30f;
            uint32_t my_best_sm  = 0u;
            int32_t  my_best_idx = -1;

            #pragma unroll 1
            for (uint32_t ci = tid; ci < cand_cnt; ci += N_PAR) {
                const uint32_t sm = s_cand[ci];
                uint32_t sf = sm;
                float    cf = 0.0f;
                uint32_t hi17 = 0u;
                // Forward-BP trace backward from logical TM down to -OV
                #pragma unroll 1
                for (int u = TM - 1; u >= -OV; --u) {
                    const uint32_t p = read_bp_f(u + OV, sf);
                    const uint32_t e = (p << Ws) | sf;
                    cf += v13_edge_cost(e, s_X_tile[(uint32_t)u & 63u]);
                    sf = e >> B;
                    if (u <= OV) {
                        const uint32_t idx = (uint32_t)(u + OV);
                        s_sf_u16[idx * N_PAR + tid] = (uint16_t)(sf & 0xFFFFu);
                        s_cf_f32[idx * N_PAR + tid] = cf;
                        if constexpr (B == 3) {
                            const uint32_t bit = 1u << idx;
                            hi17 = (sf & 0x10000u) ? (hi17 | bit) : (hi17 & ~bit);
                        }
                    }
                }
                // Backward-BP trace forward from logical TM up to 64 + OV - 1
                uint32_t sb = sm;
                float    cb = 0.0f;
                if constexpr (TM >= 64 - OV) {
                    const uint32_t idx0 = (uint32_t)(TM - (64 - OV));
                    uint32_t sf_chk = (uint32_t)s_sf_u16[idx0 * N_PAR + tid];
                    if constexpr (B == 3) sf_chk |= ((hi17 >> idx0) & 1u) << 16;
                    if (sb == sf_chk) {
                        const float tot = s_cf_f32[idx0 * N_PAR + tid];
                        if (is_better(tot, (int32_t)idx0, sm, my_best_c, my_best_idx, my_best_sm)) { my_best_c = tot; my_best_sm = sm; my_best_idx = (int32_t)idx0; }
                    }
                }
                #pragma unroll 1
                for (int v = TM; v < 64 + OV; ++v) {
                    const uint32_t y = read_bp_b((64 + OV - 1) - v, sb);
                    const uint32_t e = (sb << B) | y;
                    cb += v13_edge_cost(e, s_X_tile[(uint32_t)v & 63u]);
                    sb = e & (N_STATES - 1u);
                    if (ci == 0u && v == 63) {
                        s_meta[5] = __float_as_uint(s_cf_f32[OV * N_PAR + tid] + cb);
                    }
                    if (v + 1 >= 64 - OV) {
                        const uint32_t idx = (uint32_t)((v + 1) - (64 - OV));
                        uint32_t sf_chk = (uint32_t)s_sf_u16[idx * N_PAR + tid];
                        if constexpr (B == 3) sf_chk |= ((hi17 >> idx) & 1u) << 16;
                        if (sb == sf_chk) {
                            const float tot = s_cf_f32[idx * N_PAR + tid] + cb;
                            if (is_better(tot, (int32_t)idx, sm, my_best_c, my_best_idx, my_best_sm)) { my_best_c = tot; my_best_sm = sm; my_best_idx = (int32_t)idx; }
                        }
                    }
                }
            }

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    oc  = __shfl_xor_sync(0xFFFFFFFFu, my_best_c,   off);
                const uint32_t osm = __shfl_xor_sync(0xFFFFFFFFu, my_best_sm,  off);
                const int32_t  oid = __shfl_xor_sync(0xFFFFFFFFu, my_best_idx, off);
                if (is_better(oc, oid, osm, my_best_c, my_best_idx, my_best_sm)) { my_best_c = oc; my_best_sm = osm; my_best_idx = oid; }
            }
            if (lane_id == 0u) {
                s_rc[warp_id]  = my_best_c;
                s_rs[warp_id]  = my_best_sm;
                s_rtb[warp_id] = my_best_idx;
            }
        }
        __syncthreads();

        // 4. Thread 0 emits exact 64-edge verified closed cycle (or pins physical WAVA_FB_OFF for Phase C!)
        if (tid == 0u) {
            float    wc   = s_rc[0];
            uint32_t wsm  = s_rs[0];
            int32_t  widx = s_rtb[0];
            #pragma unroll 1
            for (uint32_t w = 1u; w < N_PAR_W; ++w) {
                if (is_better(s_rc[w], s_rtb[w], s_rs[w], wc, widx, wsm)) { wc = s_rc[w]; wsm = s_rs[w]; widx = s_rtb[w]; }
            }
            const float o64      = __uint_as_float(s_meta[5]);
            const float open_mse = fmaxf(1.0f, __uint_as_float(s_meta[6]) + o64);
            const bool  gap_ok   = IS_GSS || ((wc - o64) <= (V15_GAP_REL * open_mse));
            if (widx >= 0 && gap_ok && wc < ld_cg_f32(&slot->best_cost[tile_idx])) {
                const int u_win = widx - OV;
                uint32_t sf = wsm;
                #pragma unroll 1
                for (int u = TM - 1; u >= u_win; --u) {
                    const uint32_t p = read_bp_f(u + OV, sf);
                    const uint32_t e = (p << Ws) | sf;
                    st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                    sf = e >> B;
                }
                uint32_t sb = wsm;
                #pragma unroll 1
                for (int v = TM; v < u_win + 64; ++v) {
                    const uint32_t y = read_bp_b((64 + OV - 1) - v, sb);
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
                if constexpr (IS_GSS && (V16_GSS_PHASEC == 0)) {
                    // GSS unclosed tile fallback: emit exact 64-edge midpoint-anchored BI-WAVA path (0 Phase C!)
                    uint32_t sf = s_cand[0];
                    #pragma unroll 1
                    for (int u = TM - 1; u >= 0; --u) {
                        const uint32_t p = read_bp_f(u + OV, sf);
                        const uint32_t e = (p << Ws) | sf;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(u + (int)cut) & 63u], (int32_t)e);
                        sf = e >> B;
                    }
                    uint32_t sb = s_cand[0];
                    #pragma unroll 1
                    for (int v = TM; v < 64; ++v) {
                        const uint32_t y = read_bp_b((64 + OV - 1) - v, sb);
                        const uint32_t e = (sb << B) | y;
                        st_cg_i32(&slot->edges[tile_idx][(uint32_t)(v + (int)cut) & 63u], (int32_t)e);
                        sb = e & (N_STATES - 1u);
                    }
                    st_cg_u8(&slot->closed[tile_idx], 1u);
                } else {
                    // V15.4 Exact Midpoint Pinning: pin s_cand[0] directly at logical TM (full context both sides!)
                    st_cg_i32(&slot->pin_st[tile_idx],    (int32_t)s_cand[0]);
                    st_cg_i32(&slot->pin_end[tile_idx],   (int32_t)s_cand[0]);
                    st_cg_u8(&slot->pin_shift[tile_idx],  (uint8_t)((TM + (int)cut - FB_OFF) & 63));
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
// V13 Zero-Scatter Coalesced Reachability Cones (B=3, 4, 5; supports M=32 & M=16!)
//   - ZERO deterministic tree STG.U8 writes (t=0..T_TREE_LAST recovered in 2 insns!)
//   - Stride-33 SMEM staging transpose (kills 16-way bank conflicts!)
//   - Coalesced 1-bit STG.32 for B=3 t=5 (96x less traffic!)
//   - Coalesced cone-index u8 BP for backward cones (192x less traffic!)
// ============================================================================
#if V13_ENABLE_CONE

template <int B, int MAX_W_INIT>
__device__ __forceinline__ void v13_cone_fwd(
    uint8_t* __restrict__ bp_u8,
    int32_t offset,
    const float4* __restrict__ X_quads,
    const int32_t s_init_p[MAX_W_INIT][32],
    void* __restrict__ dp_buf0,
    uint2* __restrict__ s_dyn_smem,
    uint32_t* __restrict__ s_cone_aux,
    uint32_t* __restrict__ s_bp_stage,
    uint32_t wave_tile_base,
    int W,
    uint32_t u_n_tiles,
    uint32_t alloc_steps,
    uint32_t min_pack_bt,
    bool dp_is_u1,
    bool is_b4_m16)
{
    constexpr uint32_t Ws           = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES     = 1u << Ws;
    constexpr uint32_t Ms           = N_STATES - 1u;
    constexpr uint32_t STAGE_STRIDE = 33u;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane_id = tid & 31u;

    const uint32_t u_W     = (uint32_t)W;
    const bool     split   = (gridDim.x >= u_W);
    const uint32_t n_sub   = split ? (gridDim.x / u_W) : 1u;
    const uint32_t sub_cta = split ? (blockIdx.x % n_sub) : 0u;
    const uint32_t w_start = split ? (blockIdx.x / n_sub) : blockIdx.x;
    const uint32_t w_step  = split ? u_W : gridDim.x;
    if (split && w_start >= u_W) return;

    float* s_f = reinterpret_cast<float*>(s_dyn_smem);
    const uint32_t slice_max = is_b4_m16 ? 16u : 32u;

    #pragma unroll 1
    for (uint32_t w_l = w_start; w_l < u_W; w_l += w_step) {
        const uint32_t tile_base = wave_tile_base + w_l * slice_max;
        const uint32_t bt        = (tile_base + slice_max <= u_n_tiles) ? slice_max : (u_n_tiles - tile_base);
        uint2*    dp_u2_w = reinterpret_cast<uint2*>(dp_buf0)    + (size_t)w_l * (size_t)N_STATES * 8u;
        uint32_t* dp_u1_w = reinterpret_cast<uint32_t*>(dp_buf0) + (size_t)w_l * (size_t)N_STATES * 8u;

        auto load_q = [&](uint32_t m, int t) -> float4 {
            if (m >= bt) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return ld_cg_f4(&X_quads[(size_t)(tile_base + m) * 64u + (uint32_t)((t + offset) & 63)]);
        };

        if constexpr (B == 3) {
            float* s_b3 = s_f;          // [32][512] = 64 KiB
            float* s_b2 = s_f + 16384u; // [16][64]  =  4 KiB

            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t m_off = sub << 4;
                if (m_off >= bt) break;
                float* s_b3_h = s_b3 + (sub << 13);
                float* s_b1_h = s_b3_h;

                if (tid < 128u) {
                    const uint32_t m = m_off | (tid >> 3), y0 = tid & 7u;
                    const uint32_t s0 = (m < bt) ? (uint32_t)s_init_p[w_l][m] : 0u;
                    s_b1_h[tid] = (m < bt) ? v13_edge_cost((s0 << 3) | y0, load_q(m, 0)) : 0.0f;
                }
                __syncthreads();
                {
                    const uint32_t m_loc = tid >> 6, m = m_off | m_loc, r2 = tid & 63u;
                    const uint32_t r1 = r2 >> 3, y1 = r2 & 7u;
                    const uint32_t s0 = (m < bt) ? (uint32_t)s_init_p[w_l][m] : 0u;
                    const uint32_t s1 = ((s0 << 3) & Ms) | r1;
                    s_b2[tid] = (m < bt) ? (s_b1_h[(m_loc << 3) | r1] + v13_edge_cost((s1 << 3) | y1, load_q(m, 1))) : 0.0f;
                }
                __syncthreads();
                #pragma unroll 1
                for (uint32_t idx = tid; idx < 8192u; idx += 1024u) {
                    const uint32_t m_loc = idx >> 9, m = m_off | m_loc, r3 = idx & 511u;
                    const uint32_t r2 = r3 >> 3, y2 = r3 & 7u;
                    const uint32_t s0 = (m < bt) ? (uint32_t)s_init_p[w_l][m] : 0u;
                    const uint32_t s2 = ((s0 << 6) & Ms) | r2;
                    s_b3_h[idx] = (m < bt) ? (s_b2[(m_loc << 6) | r2] + v13_edge_cost((s2 << 3) | y2, load_q(m, 2))) : 0.0f;
                }
                __syncthreads();
            }

            const uint32_t m_w      = warp_id;
            const bool     has_m    = (m_w < bt);
            const uint32_t s0_w     = has_m ? (uint32_t)s_init_p[w_l][m_w] : 0u;
            const float4   x3_w     = load_q(m_w, 3);
            const float4   x4_w     = load_q(m_w, 4);
            const float4   x5_w     = load_q(m_w, 5);
            const uint32_t stride_w = (bt <= 16u) ? bt : 32u;

            float min_b3 = 1e30f;
            if (has_m) {
                const float* my_b3 = s_b3 + (m_w << 9);
                #pragma unroll 1
                for (uint32_t r = lane_id; r < 512u; r += 32u) min_b3 = fminf(min_b3, my_b3[r]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) min_b3 = fminf(min_b3, __shfl_xor_sync(0xFFFFFFFFu, min_b3, off));
            } else {
                min_b3 = 0.0f;
            }
            const float n2_345 = (x3_w.x * x3_w.x + x3_w.y * x3_w.y + x3_w.z * x3_w.z + x3_w.w * x3_w.w)
                               + (x4_w.x * x4_w.x + x4_w.y * x4_w.y + x4_w.z * x4_w.z + x4_w.w * x4_w.w)
                               + (x5_w.x * x5_w.x + x5_w.y * x5_w.y + x5_w.z * x5_w.z + x5_w.w * x5_w.w);
            const float ref_w = min_b3 - 0.65f * n2_345;

            uint16_t* s_stage_h = reinterpret_cast<uint16_t*>(s_f + 16384u); // 64*33*2 = 4224 B!
            uint32_t* sp5_u32   = reinterpret_cast<uint32_t*>(
                v13_batch_step_ptr<3>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, 5u, false));

            #pragma unroll 1
            for (uint32_t q11 = sub_cta; q11 < 2048u; q11 += n_sub) {
                if (has_m) {
                    float c4_lane = 0.0f;
                    if (lane_id < 2u) {
                        const uint32_t r3 = (lane_id << 8) | (q11 >> 3);
                        const uint32_t s3 = ((s0_w << 9) & Ms) | r3;
                        c4_lane = s_b3[(m_w << 9) | r3] + v13_edge_cost((s3 << 3) | (q11 & 7u), x3_w);
                    }
                    const float c4_0 = __shfl_sync(0xFFFFFFFFu, c4_lane, 0);
                    const float c4_1 = __shfl_sync(0xFFFFFFFFu, c4_lane, 1);

                    #pragma unroll
                    for (uint32_t y4_hi = 0u; y4_hi < 2u; ++y4_hi) {
                        const uint32_t y4 = (y4_hi << 2) | (lane_id >> 3);
                        const uint32_t y5 = lane_id & 7u;

                        float c5_0 = 0.0f, c5_1 = 0.0f;
                        if (y5 == 0u) {
                            const uint32_t s4_0 = ((s0_w << 12) & Ms) | q11;
                            const uint32_t s4_1 = ((s0_w << 12) & Ms) | (1u << 11) | q11;
                            c5_0 = c4_0 + v13_edge_cost((s4_0 << 3) | y4, x4_w);
                            c5_1 = c4_1 + v13_edge_cost((s4_1 << 3) | y4, x4_w);
                        }
                        c5_0 = __shfl_sync(0xFFFFFFFFu, c5_0, (int)(lane_id & ~7u));
                        c5_1 = __shfl_sync(0xFFFFFFFFu, c5_1, (int)(lane_id & ~7u));

                        const uint32_t s5_0 = ((s0_w << 15) & Ms) | (q11 << 3) | y4;
                        const uint32_t s5_1 = ((s0_w << 15) & Ms) | (1u << 14) | (q11 << 3) | y4;
                        const float c6_0 = c5_0 + v13_edge_cost((s5_0 << 3) | y5, x5_w);
                        const float c6_1 = c5_1 + v13_edge_cost((s5_1 << 3) | y5, x5_w);
                        const bool  take1  = (c6_1 < c6_0);
                        const uint32_t w_bp = __ballot_sync(0xFFFFFFFFu, take1 ? 1u : 0u);
                        if (lane_id == 0u) {
                            s_bp_stage[y4_hi * stride_w + m_w] = w_bp;
                        }
                        const float bc = fmaxf(-30000.0f, fminf(30000.0f, (take1 ? c6_1 : c6_0) - ref_w));
                        s_stage_h[((y4_hi << 5) | lane_id) * STAGE_STRIDE + m_w] = __half_as_ushort(__float2half_rn(bc));
                    }
                } else {
                    #pragma unroll
                    for (uint32_t y4_hi = 0u; y4_hi < 2u; ++y4_hi) {
                        s_stage_h[((y4_hi << 5) | lane_id) * STAGE_STRIDE + m_w] = 0u;
                        if (lane_id == 0u && m_w < stride_w) s_bp_stage[y4_hi * stride_w + m_w] = 0u;
                    }
                }
                __syncthreads();

                if (tid < 2u * stride_w) {
                    st_cs_u32(&sp5_u32[(size_t)q11 * (2u * stride_w) + tid], s_bp_stage[tid]);
                }
                if (tid < 512u) {
                    const uint32_t s_loc = tid >> 3, g_loc = tid & 7u, row = s_loc * STAGE_STRIDE;
                    const uint32_t r0 = (uint32_t)s_stage_h[row + g_loc]
                                      | ((uint32_t)s_stage_h[row + g_loc + 8u] << 16);
                    if (dp_is_u1) {
                        st_cg_u32(&dp_u1_w[(size_t)((q11 << 6) | s_loc) * 8u + g_loc], r0);
                    } else {
                        const uint32_t r1 = (uint32_t)s_stage_h[row + g_loc + 16u]
                                          | ((uint32_t)s_stage_h[row + g_loc + 24u] << 16);
                        st_cg_u64(&dp_u2_w[(size_t)((q11 << 6) | s_loc) * 8u + g_loc], make_uint2(r0, r1));
                    }
                }
                __syncthreads();
            }
        } else if constexpr (B == 4) {
            float* s_b2 = s_f;
            float* s_b1 = reinterpret_cast<float*>(s_cone_aux);

            if (tid < 512u) {
                const uint32_t m = tid >> 4, y0 = tid & 15u;
                const uint32_t s0 = (m < bt) ? (uint32_t)s_init_p[w_l][m] : 0u;
                s_b1[tid] = (m < bt) ? v13_edge_cost((s0 << 4) | y0, load_q(m, 0)) : 0.0f;
            }
            __syncthreads();
            const uint32_t b2_lim = bt << 8;
            #pragma unroll 1
            for (uint32_t idx = tid; idx < b2_lim; idx += 1024u) {
                const uint32_t m = idx >> 8, r2 = idx & 255u;
                const uint32_t r1 = r2 >> 4, y1 = r2 & 15u;
                const uint32_t s0 = (uint32_t)s_init_p[w_l][m];
                const uint32_t s1 = ((s0 << 4) & Ms) | r1;
                s_b2[idx] = s_b1[(m << 4) | r1] + v13_edge_cost((s1 << 4) | y1, load_q(m, 1));
            }
            __syncthreads();

            const uint32_t m_w   = warp_id;
            const bool     has_m = (m_w < bt);
            const uint32_t s0_w  = has_m ? (uint32_t)s_init_p[w_l][m_w] : 0u;
            const float4   x2_w  = load_q(m_w, 2);
            const float4   x3_w  = load_q(m_w, 3);

            float min_b2 = 1e30f;
            if (has_m) {
                const float* my_b2 = s_b2 + (m_w << 8);
                #pragma unroll 1
                for (uint32_t r = lane_id; r < 256u; r += 32u) min_b2 = fminf(min_b2, my_b2[r]);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) min_b2 = fminf(min_b2, __shfl_xor_sync(0xFFFFFFFFu, min_b2, off));
            } else {
                min_b2 = 0.0f;
            }
            const float n2_23 = (x2_w.x * x2_w.x + x2_w.y * x2_w.y + x2_w.z * x2_w.z + x2_w.w * x2_w.w)
                              + (x3_w.x * x3_w.x + x3_w.y * x3_w.y + x3_w.z * x3_w.z + x3_w.w * x3_w.w);
            const float ref_w = min_b2 - 0.65f * n2_23;

            uint16_t* s_stage_h = reinterpret_cast<uint16_t*>(s_cone_aux); // 64*33*2 = 4224 <= 4352 B!

            #pragma unroll 1
            for (uint32_t chunk = sub_cta; chunk < 1024u; chunk += n_sub) {
                #pragma unroll
                for (uint32_t k = 0u; k < 2u; ++k) {
                    const uint32_t s_loc = (k << 5) | lane_id;
                    if (has_m) {
                        const uint32_t s4 = (chunk << 6) | s_loc;
                        const uint32_t r3 = s4 >> 4, y3 = s4 & 15u;
                        float c3 = 0.0f;
                        if (y3 == 0u) {
                            const uint32_t r2 = r3 >> 4, y2 = r3 & 15u;
                            c3 = s_b2[(m_w << 8) | r2] + v13_edge_cost(((((s0_w << 8) & Ms) | r2) << 4) | y2, x2_w);
                        }
                        c3 = __shfl_sync(0xFFFFFFFFu, c3, (int)(lane_id & ~15u));
                        const float bc = fmaxf(-30000.0f, fminf(30000.0f,
                            c3 + v13_edge_cost(((((s0_w << 12) & Ms) | r3) << 4) | y3, x3_w) - ref_w));
                        s_stage_h[s_loc * STAGE_STRIDE + m_w] = __half_as_ushort(__float2half_rn(bc));
                    } else {
                        s_stage_h[s_loc * STAGE_STRIDE + m_w] = 0u;
                    }
                }
                __syncthreads();

                if (tid < 512u) {
                    const uint32_t s_loc = tid >> 3, g_loc = tid & 7u, row = s_loc * STAGE_STRIDE;
                    const uint32_t r0 = (uint32_t)s_stage_h[row + g_loc]
                                      | ((uint32_t)s_stage_h[row + g_loc + 8u] << 16);
                    if (dp_is_u1) {
                        st_cg_u32(&dp_u1_w[(size_t)((chunk << 6) | s_loc) * 8u + g_loc], r0);
                    } else {
                        const uint32_t r1 = (uint32_t)s_stage_h[row + g_loc + 16u]
                                          | ((uint32_t)s_stage_h[row + g_loc + 24u] << 16);
                        st_cg_u64(&dp_u2_w[(size_t)((chunk << 6) | s_loc) * 8u + g_loc], make_uint2(r0, r1));
                    }
                }
                __syncthreads();
            }
        } else { // B == 5
            float* s_b1 = s_f;
            {
                const uint32_t m = tid >> 5, y0 = tid & 31u;
                const uint32_t s0 = (m < bt) ? (uint32_t)s_init_p[w_l][m] : 0u;
                s_b1[tid] = (m < bt) ? v13_edge_cost((s0 << 5) | y0, load_q(m, 0)) : 0.0f;
            }
            __syncthreads();

            const uint32_t m_w   = warp_id;
            const bool     has_m = (m_w < bt);
            const uint32_t s0_w  = has_m ? (uint32_t)s_init_p[w_l][m_w] : 0u;
            const float4   x1_w  = load_q(m_w, 1);
            const float4   x2_w  = load_q(m_w, 2);

            float min_b1 = has_m ? s_b1[(m_w << 5) | lane_id] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) min_b1 = fminf(min_b1, __shfl_xor_sync(0xFFFFFFFFu, min_b1, off));
            const float n2_12 = (x1_w.x * x1_w.x + x1_w.y * x1_w.y + x1_w.z * x1_w.z + x1_w.w * x1_w.w)
                              + (x2_w.x * x2_w.x + x2_w.y * x2_w.y + x2_w.z * x2_w.z + x2_w.w * x2_w.w);
            const float ref_w = min_b1 - 0.65f * n2_12;

            uint16_t* s_stage_h = reinterpret_cast<uint16_t*>(s_f + 1024u); // 128*33*2 = 8448 B!

            #pragma unroll 1
            for (uint32_t chunk = sub_cta; chunk < 256u; chunk += n_sub) {
                #pragma unroll
                for (uint32_t k = 0u; k < 4u; ++k) {
                    const uint32_t s_loc = (k << 5) | lane_id;
                    if (has_m) {
                        const uint32_t s3 = (chunk << 7) | s_loc;
                        const uint32_t r2 = s3 >> 5, y2 = lane_id;
                        float c2 = 0.0f;
                        if (lane_id == 0u) {
                            const uint32_t r1 = r2 >> 5, y1 = r2 & 31u;
                            c2 = s_b1[(m_w << 5) | r1] + v13_edge_cost(((((s0_w << 5) & Ms) | r1) << 5) | y1, x1_w);
                        }
                        c2 = __shfl_sync(0xFFFFFFFFu, c2, 0);
                        const float bc = fmaxf(-30000.0f, fminf(30000.0f,
                            c2 + v13_edge_cost(((((s0_w << 10) & Ms) | r2) << 5) | y2, x2_w) - ref_w));
                        s_stage_h[s_loc * STAGE_STRIDE + m_w] = __half_as_ushort(__float2half_rn(bc));
                    } else {
                        s_stage_h[s_loc * STAGE_STRIDE + m_w] = 0u;
                    }
                }
                __syncthreads();

                {
                    const uint32_t s_loc = tid >> 3, g_loc = tid & 7u, row = s_loc * STAGE_STRIDE;
                    const uint32_t r0 = (uint32_t)s_stage_h[row + g_loc]
                                      | ((uint32_t)s_stage_h[row + g_loc + 8u] << 16);
                    if (dp_is_u1) {
                        st_cg_u32(&dp_u1_w[(size_t)((chunk << 7) | s_loc) * 8u + g_loc], r0);
                    } else {
                        const uint32_t r1 = (uint32_t)s_stage_h[row + g_loc + 16u]
                                          | ((uint32_t)s_stage_h[row + g_loc + 24u] << 16);
                        st_cg_u64(&dp_u2_w[(size_t)((chunk << 7) | s_loc) * 8u + g_loc], make_uint2(r0, r1));
                    }
                }
                __syncthreads();
            }
        }
    }
}

template <int B, int MAX_W_INIT>
__device__ __forceinline__ void v13_cone_bwd(
    uint8_t* __restrict__ bp_u8,
    uint32_t* __restrict__ barrier_ptr,
    int32_t offset,
    int32_t t_bwd0,
    const float4* __restrict__ X_quads,
    const int32_t s_end_p[MAX_W_INIT][32],
    const void* __restrict__ dp_in,
    uint32_t* __restrict__ dp_out_u32,
    uint2* __restrict__ s_dyn_smem,
    uint32_t& barrier_expected,
    uint32_t wave_tile_base,
    int W,
    uint32_t u_n_tiles,
    uint32_t alloc_steps,
    uint32_t min_pack_bt,
    bool dp_is_u1,
    bool is_b4_m16)
{
    constexpr uint32_t N_STATES = 1u << (20 - B);
    const uint32_t tid         = threadIdx.x;
    const uint32_t warp_id     = tid >> 5;
    const uint32_t lane_id     = tid & 31u;
    const uint32_t global_warp = (blockIdx.x * 32u) + warp_id;
    const uint32_t total_warps = gridDim.x * 32u;
    float* s_f = reinterpret_cast<float*>(s_dyn_smem);

    auto unpack_dp_lane = [](uint2 dp_u2, uint32_t ml) -> float {
        const uint32_t dpx = __shfl_sync(0xFFFFFFFFu, dp_u2.x, (int)(ml & 7u));
        const uint32_t dpy = __shfl_sync(0xFFFFFFFFu, dp_u2.y, (int)(ml & 7u));
        const uint32_t dpv = (ml & 16u) ? dpy : dpx;
        return __half2float((ml & 8u) ? unpack_hi_h(dpv) : unpack_lo_h(dpv));
    };

    if constexpr (B == 3) {
        const uint32_t tile_base = wave_tile_base;
        const uint32_t bt        = (tile_base + 32u <= u_n_tiles) ? 32u : (u_n_tiles - tile_base);
        const uint2*    dp_u2_in = reinterpret_cast<const uint2*>(dp_in);
        const uint32_t* dp_u1_in = reinterpret_cast<const uint32_t*>(dp_in);
        uint8_t* sp58 = v13_batch_step_ptr<3>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 0), false);
        uint8_t* sp59 = v13_batch_step_ptr<3>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 1), false);
        uint8_t* sp60 = v13_batch_step_ptr<3>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 2), false);
        uint8_t* sp61 = v13_batch_step_ptr<3>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 3), false);
        uint8_t* sp62 = v13_batch_step_ptr<3>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 4), false);
        uint8_t* sp63 = v13_batch_step_ptr<3>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 5), false);

        {
            const uint32_t ml     = lane_id;
            const bool     has_m  = (ml < bt);
            const uint32_t s0     = has_m ? (uint32_t)s_end_p[0][ml] : 0u;
            const uint32_t s0_hi2 = s0 >> 15;
            const uint32_t s0_hi5 = s0 >> 12;
            const uint32_t y58_0  = s0_hi2;
            const uint32_t y58_1  = 4u | s0_hi2;
            const float4   x58    = has_m ? ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 0 + offset) & 63)])
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const float4   x59    = has_m ? ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 1 + offset) & 63)])
                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            #pragma unroll 1
            for (uint32_t h = global_warp; h < 2048u; h += total_warps) {
                const uint32_t q60_0 = h << 1;
                const uint32_t q60_1 = q60_0 | 1u;
                const uint32_t s60_0 = (q60_0 << 5) | s0_hi5;
                const uint32_t s60_1 = (q60_1 << 5) | s0_hi5;
                float best60_0 = 1e30f, best60_1 = 1e30f;
                uint32_t bestp59_0 = 0u, bestp59_1 = 0u;

                #pragma unroll 1
                for (uint32_t p59 = 0u; p59 < 8u; ++p59) {
                    const uint32_t s59_hi = (p59 << 11) | h;
                    float bc58_0 = 1e30f, bc58_1 = 1e30f;
                    uint32_t bp58_0 = 0u, bp58_1 = 0u;

                    #pragma unroll
                    for (uint32_t p58 = 0u; p58 < 8u; ++p58) {
                        const uint2 dp_u2 = (lane_id < 8u)
                            ? (dp_is_u1 ? make_uint2(ld_cg_u32(&dp_u1_in[(size_t)((p58 << 14) | s59_hi) * 8u + lane_id]), 0u)
                                        : ld_cg_u64(&dp_u2_in[(size_t)((p58 << 14) | s59_hi) * 8u + lane_id]))
                            : make_uint2(0u, 0u);
                        const uint32_t lut_lane = (lane_id < 8u)
                            ? __ldg(&g_q7x_lut_pre4[(p58 << 17) | (s59_hi << 3) | lane_id]) : 0u;
                        const float dpf = unpack_dp_lane(dp_u2, ml);
                        const float c0  = dpf + v13_edge_cost_from_w(__shfl_sync(0xFFFFFFFFu, lut_lane, (int)y58_0), x58);
                        const float c1  = dpf + v13_edge_cost_from_w(__shfl_sync(0xFFFFFFFFu, lut_lane, (int)y58_1), x58);
                        if (c0 < bc58_0) { bc58_0 = c0; bp58_0 = p58; }
                        if (c1 < bc58_1) { bc58_1 = c1; bp58_1 = p58; }
                    }
                    if (has_m) {
                        st_cs_u8(&sp58[(size_t)s59_hi * bt + ml], (uint8_t)(bp58_0 | (bp58_1 << 3)));
                    }
                    const float c60_0 = bc58_0 + v13_edge_cost((p59 << 17) | s60_0, x59);
                    const float c60_1 = bc58_1 + v13_edge_cost((p59 << 17) | s60_1, x59);
                    if (c60_0 < best60_0) { best60_0 = c60_0; bestp59_0 = p59; }
                    if (c60_1 < best60_1) { best60_1 = c60_1; bestp59_1 = p59; }
                }

                if (has_m) {
                    st_cg_u32(&dp_out_u32[(size_t)q60_0 * 32u + ml], __float_as_uint(best60_0));
                    st_cg_u32(&dp_out_u32[(size_t)q60_1 * 32u + ml], __float_as_uint(best60_1));
                    st_cs_u8(&sp59[(size_t)h * bt + ml], (uint8_t)(bestp59_0 | (bestp59_1 << 3)));
                }
            }
        }
        grid_barrier_v13(barrier_ptr, barrier_expected);

        #pragma unroll 1
        for (uint32_t ml = blockIdx.x; ml < bt; ml += gridDim.x) {
            const uint32_t s0 = (uint32_t)s_end_p[0][ml];
            float* s_cur = s_f;
            float* s_nxt = s_f + 512;

            if (tid < 512u) {
                const float4 x60 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 2 + offset) & 63)]);
                const uint32_t s61 = (tid << 8) | (s0 >> 9);
                float bc = 1e30f; uint32_t bp = 0u;
                #pragma unroll
                for (uint32_t p = 0u; p < 8u; ++p) {
                    float prev = __uint_as_float(ld_cg_u32(&dp_out_u32[(size_t)((p << 9) | tid) * 32u + ml]));
                    float c = prev + v13_edge_cost((p << 17) | s61, x60);
                    if (c < bc) { bc = c; bp = p; }
                }
                s_cur[tid] = bc;
                st_cs_u8(&sp60[(size_t)ml * 512u + tid], (uint8_t)bp);
            }
            __syncthreads();
            if (tid < 64u) {
                const float4 x61 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 3 + offset) & 63)]);
                const uint32_t s62 = (tid << 11) | (s0 >> 6);
                float bc = 1e30f; uint32_t bp = 0u;
                #pragma unroll
                for (uint32_t p = 0u; p < 8u; ++p) {
                    float c = s_cur[(p << 6) | tid] + v13_edge_cost((p << 17) | s62, x61);
                    if (c < bc) { bc = c; bp = p; }
                }
                s_nxt[tid] = bc;
                st_cs_u8(&sp61[(size_t)ml * 64u + tid], (uint8_t)bp);
            }
            __syncthreads();
            if (tid < 8u) {
                const float4 x62 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 4 + offset) & 63)]);
                const uint32_t s63 = (tid << 14) | (s0 >> 3);
                float bc = 1e30f; uint32_t bp = 0u;
                #pragma unroll
                for (uint32_t p = 0u; p < 8u; ++p) {
                    float c = s_nxt[(p << 3) | tid] + v13_edge_cost((p << 17) | s63, x62);
                    if (c < bc) { bc = c; bp = p; }
                }
                s_cur[tid] = bc;
                st_cs_u8(&sp62[(size_t)ml * 8u + tid], (uint8_t)bp);
            }
            __syncthreads();
            if (tid == 0u) {
                const float4 x63 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 5 + offset) & 63)]);
                float bc = 1e30f; uint32_t bp = 0u;
                #pragma unroll
                for (uint32_t p = 0u; p < 8u; ++p) {
                    float c = s_cur[p] + v13_edge_cost((p << 17) | s0, x63);
                    if (c < bc) { bc = c; bp = p; }
                }
                st_cs_u8(&sp63[ml], (uint8_t)bp);
            }
            __syncthreads();
        }
    } else if constexpr (B == 4) {
        const uint32_t slice_max = is_b4_m16 ? 16u : 32u;
        {
            const uint32_t total_wp = (uint32_t)W * 4096u;
            const uint32_t ml       = lane_id;
            #pragma unroll 1
            for (uint32_t wp = global_warp; wp < total_wp; wp += total_warps) {
                const uint32_t w_l       = wp >> 12;
                const uint32_t idx       = wp & 4095u;
                const uint32_t tile_base = wave_tile_base + w_l * slice_max;
                const uint32_t bt        = (tile_base + slice_max <= u_n_tiles) ? slice_max : (u_n_tiles - tile_base);
                const uint2*    dp_u2_w  = reinterpret_cast<const uint2*>(dp_in)    + (size_t)w_l * (size_t)N_STATES * 8u;
                const uint32_t* dp_u1_w  = reinterpret_cast<const uint32_t*>(dp_in) + (size_t)w_l * (size_t)N_STATES * 8u;

                const bool     has_m = (ml < bt);
                const uint32_t s0    = has_m ? (uint32_t)s_end_p[w_l][ml] : 0u;
                const uint32_t s0_hi = s0 >> 12;
                const float4   x60   = has_m ? ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 0 + offset) & 63)])
                                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

                float bc = 1e30f; uint32_t bp = 0u;
                #pragma unroll 1
                for (uint32_t p = 0u; p < 16u; ++p) {
                    const uint2 dp_u2 = (lane_id < 8u)
                        ? (dp_is_u1 ? make_uint2(ld_cg_u32(&dp_u1_w[(size_t)((p << 12) | idx) * 8u + lane_id]), 0u)
                                    : ld_cg_u64(&dp_u2_w[(size_t)((p << 12) | idx) * 8u + lane_id]))
                        : make_uint2(0u, 0u);
                    const uint32_t lut_lane = (lane_id < 16u)
                        ? __ldg(&g_q7x_lut_pre4[(p << 16) | (idx << 4) | lane_id]) : 0u;
                    const float dpf = unpack_dp_lane(dp_u2, ml);
                    const float c   = dpf + v13_edge_cost_from_w(__shfl_sync(0xFFFFFFFFu, lut_lane, (int)s0_hi), x60);
                    if (c < bc) { bc = c; bp = p; }
                }
                if (has_m) {
                    st_cg_u32(&dp_out_u32[(size_t)(w_l * 4096u + idx) * 32u + ml], __float_as_uint(bc));
                    uint8_t* sp60 = v13_batch_step_ptr<4>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 0), is_b4_m16);
                    st_cs_u8(&sp60[(size_t)idx * bt + ml], (uint8_t)bp);
                }
            }
        }
        grid_barrier_v13(barrier_ptr, barrier_expected);

        const uint32_t total_slots = (uint32_t)W * slice_max;
        #pragma unroll 1
        for (uint32_t t_slot = blockIdx.x; t_slot < total_slots; t_slot += gridDim.x) {
            const uint32_t w_l       = is_b4_m16 ? (t_slot >> 4) : (t_slot >> 5);
            const uint32_t ml        = is_b4_m16 ? (t_slot & 15u) : (t_slot & 31u);
            const uint32_t tile_base = wave_tile_base + w_l * slice_max;
            const uint32_t bt        = (tile_base + slice_max <= u_n_tiles) ? slice_max : (u_n_tiles - tile_base);
            if (ml < bt) {
                const uint32_t s0 = (uint32_t)s_end_p[w_l][ml];
                float* s_cur = s_f;
                float* s_nxt = s_f + 256;
                uint8_t* sp61 = v13_batch_step_ptr<4>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 1), is_b4_m16);
                uint8_t* sp62 = v13_batch_step_ptr<4>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 2), is_b4_m16);
                uint8_t* sp63 = v13_batch_step_ptr<4>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 3), is_b4_m16);

                if (tid < 256u) {
                    const float4 x61 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 1 + offset) & 63)]);
                    const uint32_t s62 = (tid << 8) | (s0 >> 8);
                    float bc = 1e30f; uint32_t bp = 0u;
                    #pragma unroll 1
                    for (uint32_t p = 0u; p < 16u; ++p) {
                        float prev = __uint_as_float(ld_cg_u32(&dp_out_u32[(size_t)(w_l * 4096u + ((p << 8) | tid)) * 32u + ml]));
                        float c = prev + v13_edge_cost((p << 16) | s62, x61);
                        if (c < bc) { bc = c; bp = p; }
                    }
                    s_cur[tid] = bc;
                    st_cs_u8(&sp61[(size_t)ml * 256u + tid], (uint8_t)bp);
                }
                __syncthreads();
                if (tid < 16u) {
                    const float4 x62 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 2 + offset) & 63)]);
                    const uint32_t s63 = (tid << 12) | (s0 >> 4);
                    float bc = 1e30f; uint32_t bp = 0u;
                    #pragma unroll 1
                    for (uint32_t p = 0u; p < 16u; ++p) {
                        float c = s_cur[(p << 4) | tid] + v13_edge_cost((p << 16) | s63, x62);
                        if (c < bc) { bc = c; bp = p; }
                    }
                    s_nxt[tid] = bc;
                    st_cs_u8(&sp62[(size_t)ml * 16u + tid], (uint8_t)bp);
                }
                __syncthreads();
                if (tid == 0u) {
                    const float4 x63 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 3 + offset) & 63)]);
                    float bc = 1e30f; uint32_t bp = 0u;
                    #pragma unroll 1
                    for (uint32_t p = 0u; p < 16u; ++p) {
                        float c = s_nxt[p] + v13_edge_cost((p << 16) | s0, x63);
                        if (c < bc) { bc = c; bp = p; }
                    }
                    st_cs_u8(&sp63[ml], (uint8_t)bp);
                }
                __syncthreads();
            }
        }
    } else { // B == 5 (W == 1 in cone mode, M=32 or M=16!)
        const uint32_t  tile_base = wave_tile_base;
        const uint32_t  bt        = (tile_base + 32u <= u_n_tiles) ? 32u : (u_n_tiles - tile_base);
        const uint2*    dp_u2_w   = reinterpret_cast<const uint2*>(dp_in);
        const uint32_t* dp_u1_w   = reinterpret_cast<const uint32_t*>(dp_in);
        uint8_t* sp61 = v13_batch_step_ptr<5>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 0), false);
        uint8_t* sp62 = v13_batch_step_ptr<5>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 1), false);
        uint8_t* sp63 = v13_batch_step_ptr<5>(bp_u8, tile_base, bt, alloc_steps, min_pack_bt, (uint32_t)(t_bwd0 + 2), false);

        {
            const uint32_t ml    = lane_id;
            const bool     has_m = (ml < bt);
            const uint32_t s0    = has_m ? (uint32_t)s_end_p[0][ml] : 0u;
            const uint32_t s0_hi = s0 >> 10;
            const float4   x61   = has_m ? ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 0 + offset) & 63)])
                                         : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

            #pragma unroll 1
            for (uint32_t idx = global_warp; idx < 1024u; idx += total_warps) {
                float bc = 1e30f; uint32_t bp = 0u;
                #pragma unroll 1
                for (uint32_t p = 0u; p < 32u; ++p) {
                    const uint2 dp_u2 = (lane_id < 8u)
                        ? (dp_is_u1 ? make_uint2(ld_cg_u32(&dp_u1_w[(size_t)((p << 10) | idx) * 8u + lane_id]), 0u)
                                    : ld_cg_u64(&dp_u2_w[(size_t)((p << 10) | idx) * 8u + lane_id]))
                        : make_uint2(0u, 0u);
                    const uint32_t lut_lane = __ldg(&g_q7x_lut_pre4[(p << 15) | (idx << 5) | lane_id]);
                    const float dpf = unpack_dp_lane(dp_u2, ml);
                    const float c   = dpf + v13_edge_cost_from_w(__shfl_sync(0xFFFFFFFFu, lut_lane, (int)s0_hi), x61);
                    if (c < bc) { bc = c; bp = p; }
                }
                if (has_m) {
                    st_cg_u32(&dp_out_u32[(size_t)idx * 32u + ml], __float_as_uint(bc));
                    st_cs_u8(&sp61[(size_t)idx * bt + ml], (uint8_t)bp);
                }
            }
        }
        grid_barrier_v13(barrier_ptr, barrier_expected);

        #pragma unroll 1
        for (uint32_t ml = blockIdx.x; ml < bt; ml += gridDim.x) {
            const uint32_t s0 = (uint32_t)s_end_p[0][ml];
            float* s_cur = s_f;

            if (tid < 32u) {
                const float4 x62 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 1 + offset) & 63)]);
                const uint32_t s63 = (tid << 10) | (s0 >> 5);
                float bc2 = 1e30f; uint32_t bp2 = 0u;
                #pragma unroll 1
                for (uint32_t p = 0u; p < 32u; ++p) {
                    float prev = __uint_as_float(ld_cg_u32(&dp_out_u32[(size_t)((p << 5) | tid) * 32u + ml]));
                    float c = prev + v13_edge_cost((p << 15) | s63, x62);
                    if (c < bc2) { bc2 = c; bp2 = p; }
                }
                s_cur[tid] = bc2;
                st_cs_u8(&sp62[(size_t)ml * 32u + tid], (uint8_t)bp2);
            }
            __syncthreads();
            if (tid == 0u) {
                const float4 x63 = ld_cg_f4(&X_quads[(size_t)(tile_base + ml) * 64u + (uint32_t)((t_bwd0 + 2 + offset) & 63)]);
                float bc3 = 1e30f; uint32_t bp3 = 0u;
                #pragma unroll 1
                for (uint32_t p = 0u; p < 32u; ++p) {
                    float c = s_cur[p] + v13_edge_cost((p << 15) | s0, x63);
                    if (c < bc3) { bc3 = c; bp3 = p; }
                }
                st_cs_u8(&sp63[ml], (uint8_t)bp3);
            }
            __syncthreads();
        }
    }
}

#endif // V13_ENABLE_CONE

// ============================================================================
// V14 Isolated __noinline__ 0-Spill 2-Step Xpose-QMMA16 Sweep Kernels
//   - Independent 64-reg allocation (0 spills, bt[] in registers, 0 LDS in ks!)
//   - B=3/4: 4 MiB g_q7x_lut_e4 + inline __dp4a (20 MiB < 24 MiB GB10 L2 cliff)
//   - B=5  : 8 MiB g_q7x_lut_e4n2 + 2-insn nz_sub (17 MiB < 24 MiB GB10 L2!)
//   - Hoisted __vminu4 mq accumulation (16x-42x fewer atomics!)
// ============================================================================
__device__ __noinline__ void v14_b3_sweep_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint32_t* __restrict__ s_b3,
    const uint32_t* __restrict__ s_n2_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* __restrict__ sp0,
    uint8_t* __restrict__ sp1,
    bool half_only,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const bool     is_t2    = (t_in == 2u);
    const uint32_t sub_mul  = (t_in == 1u) ? 3u : ((t_in == 3u) ? 6u : 0u);
    const uint32_t s_n2_off = (uint32_t)__cvta_generic_to_shared(&s_n2_e4[0]);
    const uint32_t sub_cta  = warp_id >> 2;
    const uint32_t w_sub    = warp_id & 3u;
    const uint32_t sub_bar  = sub_cta + 1u;
    const uint32_t sub_id   = sub_cta * gridDim.x + blockIdx.x;
    const uint32_t sub_str  = gridDim.x << 3;
    uint4* const   s_sub    = s_dyn_smem + (size_t)sub_cta * 512u;
    const uint32_t r0_b     = (w_sub << 1), r1_b = r0_b | 1u;
    const uint32_t s_r0_lo  = (uint32_t)__cvta_generic_to_shared(&s_sub[v14_swiz8(r0_b, t_in)]);
    const uint32_t s_r0_hi  = (uint32_t)__cvta_generic_to_shared(&s_sub[v14_swiz8(r0_b, 4u | t_in)]);
    const uint32_t s_r1_lo  = (uint32_t)__cvta_generic_to_shared(&s_sub[v14_swiz8(r1_b, t_in)]);
    const uint32_t s_r1_hi  = (uint32_t)__cvta_generic_to_shared(&s_sub[v14_swiz8(r1_b, 4u | t_in)]);

    uint32_t mq0 = 0xFFFFFFFFu, mq1 = 0xFFFFFFFFu, mq2 = 0xFFFFFFFFu, mq3 = 0xFFFFFFFFu;

    #pragma unroll 1
    for (uint32_t x_lo = sub_id; x_lo < 2048u; x_lo += sub_str) {
        // st == 0
        {
            uint32_t bt[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bt[i] = s_b3[(i << 5) | lane_id];
            const uint32_t d0_b = (r0_b << 14) | (x_lo << 3);
            const uint32_t d1_b = (r1_b << 14) | (x_lo << 3);
            const uint32_t* lp0 = g_q7x_lut_e4 + (d0_b | g);
            const uint32_t* lp1 = g_q7x_lut_e4 + (d1_b | g);
            const uint2* dp0_a  = dp_in + (size_t)((r0_b << 11) | x_lo) * 8u + t_in;
            const uint2* dp1_a  = dp_in + (size_t)((r1_b << 11) | x_lo) * 8u + t_in;

            uint32_t w0 = ld_lut_el_u32(lp0, pol_el); lp0 += (1u << 17);
            uint32_t w1 = ld_lut_el_u32(lp1, pol_el); lp1 += (1u << 17);
            uint2 p0a = ld_dp_na_el_u64(dp0_a, pol_el), p0b = ld_dp_na_el_u64(dp0_a + 4u, pol_el); dp0_a += (1u << 14) * 8u;
            uint2 p1a = ld_dp_na_el_u64(dp1_a, pol_el), p1b = ld_dp_na_el_u64(dp1_a + 4u, pol_el); dp1_a += (1u << 14) * 8u;
            uint32_t b0[8], b1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { b0[i] = 0x7BFF7BFFu; b1[i] = 0x7BFF7BFFu; }

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00080008u; ks += 0x00010001u) {
                const uint32_t a0 = v14_decode_a_from_e4(w0, is_t2, sub_mul, s_n2_off);
                const uint32_t a1 = v14_decode_a_from_e4(w1, is_t2, sub_mul, s_n2_off);
                if (ks < 0x00070007u) { w0 = ld_lut_el_u32(lp0, pol_el); w1 = ld_lut_el_u32(lp1, pol_el); lp0 += (1u << 17); lp1 += (1u << 17); }
                const uint2 c0a = p0a, c0b = p0b, c1a = p1a, c1b = p1b;
                if (ks < 0x00070007u) {
                    p0a = ld_dp_na_el_u64(dp0_a, pol_el); p0b = ld_dp_na_el_u64(dp0_a + 4u, pol_el); dp0_a += (1u << 14) * 8u;
                    p1a = ld_dp_na_el_u64(dp1_a, pol_el); p1b = ld_dp_na_el_u64(dp1_a + 4u, pol_el); dp1_a += (1u << 14) * 8u;
                }
                uint32_t d0, d1, c0, c1;
                #define V14_B3_0(I, S0, S1, PS) do { \
                    c0 = __byte_perm(S0, 0u, PS) * 16u + 0x44004400u; \
                    c1 = __byte_perm(S1, 0u, PS) * 16u + 0x44004400u; \
                    qmma_16816(d0, d1, a0, a1, bt[I], c0, c1); \
                    b0[I] = h2_min(b0[I], v14_lop3_stamp(d0, ks, 0xFFF8FFF8u)); \
                    b1[I] = h2_min(b1[I], v14_lop3_stamp(d1, ks, 0xFFF8FFF8u)); \
                } while (0)
                V14_B3_0(0, c0a.x, c1a.x, 0x4140u); V14_B3_0(1, c0a.x, c1a.x, 0x4342u);
                V14_B3_0(2, c0a.y, c1a.y, 0x4140u); V14_B3_0(3, c0a.y, c1a.y, 0x4342u);
                V14_B3_0(4, c0b.x, c1b.x, 0x4140u); V14_B3_0(5, c0b.x, c1b.x, 0x4342u);
                V14_B3_0(6, c0b.y, c1b.y, 0x4140u); V14_B3_0(7, c0b.y, c1b.y, 0x4342u);
                #undef V14_B3_0
            }
            const uint32_t row0 = (r0_b << 3) | g, row1 = (r1_b << 3) | g;
            s_sub[v14_swiz8(row0, t_in)]      = make_uint4(b0[0]&0xFFF8FFF8u, b0[1]&0xFFF8FFF8u, b0[2]&0xFFF8FFF8u, b0[3]&0xFFF8FFF8u);
            s_sub[v14_swiz8(row0, 4u | t_in)] = make_uint4(b0[4]&0xFFF8FFF8u, b0[5]&0xFFF8FFF8u, b0[6]&0xFFF8FFF8u, b0[7]&0xFFF8FFF8u);
            s_sub[v14_swiz8(row1, t_in)]      = make_uint4(b1[0]&0xFFF8FFF8u, b1[1]&0xFFF8FFF8u, b1[2]&0xFFF8FFF8u, b1[3]&0xFFF8FFF8u);
            s_sub[v14_swiz8(row1, 4u | t_in)] = make_uint4(b1[4]&0xFFF8FFF8u, b1[5]&0xFFF8FFF8u, b1[6]&0xFFF8FFF8u, b1[7]&0xFFF8FFF8u);
            if (sp0 != nullptr) {
                flush_bp_v14_xpose_b3(sp0, d0_b | g, b0, t_in, half_only, pol_ef);
                flush_bp_v14_xpose_b3(sp0, d1_b | g, b1, t_in, half_only, pol_ef);
            }
        }
        asm volatile("bar.sync %0, 128;" :: "r"(sub_bar) : "memory");
        // st == 1
        {
            uint32_t bt[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bt[i] = s_b3[256u | (i << 5) | lane_id];
            const uint32_t d0_b = (x_lo << 6) | (r0_b << 3);
            const uint32_t d1_b = (x_lo << 6) | (r1_b << 3);
            const uint32_t* lp0 = g_q7x_lut_e4 + (d0_b | g);
            const uint32_t* lp1 = g_q7x_lut_e4 + (d1_b | g);
            uint32_t p0l = s_r0_lo, p0h = s_r0_hi, p1l = s_r1_lo, p1h = s_r1_hi;

            uint32_t w0 = ld_lut_el_u32(lp0, pol_el); lp0 += (1u << 17);
            uint32_t w1 = ld_lut_el_u32(lp1, pol_el); lp1 += (1u << 17);
            uint4 q0a, q0b, q1a, q1b;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0a.x),"=r"(q0a.y),"=r"(q0a.z),"=r"(q0a.w) : "r"(p0l)); p0l += 1024u;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1a.x),"=r"(q1a.y),"=r"(q1a.z),"=r"(q1a.w) : "r"(p1l)); p1l += 1024u;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0b.x),"=r"(q0b.y),"=r"(q0b.z),"=r"(q0b.w) : "r"(p0h)); p0h += 1024u;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1b.x),"=r"(q1b.y),"=r"(q1b.z),"=r"(q1b.w) : "r"(p1h)); p1h += 1024u;
            uint32_t b0[8], b1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { b0[i] = 0x7BFF7BFFu; b1[i] = 0x7BFF7BFFu; }

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00080008u; ks += 0x00010001u) {
                const uint32_t a0 = v14_decode_a_from_e4(w0, is_t2, sub_mul, s_n2_off);
                const uint32_t a1 = v14_decode_a_from_e4(w1, is_t2, sub_mul, s_n2_off);
                if (ks < 0x00070007u) { w0 = ld_lut_el_u32(lp0, pol_el); w1 = ld_lut_el_u32(lp1, pol_el); lp0 += (1u << 17); lp1 += (1u << 17); }
                uint32_t d0, d1;
                #define V14_B3_1(I, C0, C1) do { \
                    qmma_16816(d0, d1, a0, a1, bt[I], C0, C1); \
                    b0[I] = h2_min(b0[I], v14_lop3_stamp(d0, ks, 0xFFF8FFF8u)); \
                    b1[I] = h2_min(b1[I], v14_lop3_stamp(d1, ks, 0xFFF8FFF8u)); \
                } while (0)
                V14_B3_1(0, q0a.x, q1a.x); V14_B3_1(1, q0a.y, q1a.y); V14_B3_1(2, q0a.z, q1a.z); V14_B3_1(3, q0a.w, q1a.w);
                if (ks < 0x00070007u) {
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0a.x),"=r"(q0a.y),"=r"(q0a.z),"=r"(q0a.w) : "r"(p0l)); p0l += 1024u;
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1a.x),"=r"(q1a.y),"=r"(q1a.z),"=r"(q1a.w) : "r"(p1l)); p1l += 1024u;
                }
                V14_B3_1(4, q0b.x, q1b.x); V14_B3_1(5, q0b.y, q1b.y); V14_B3_1(6, q0b.z, q1b.z); V14_B3_1(7, q0b.w, q1b.w);
                if (ks < 0x00070007u) {
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0b.x),"=r"(q0b.y),"=r"(q0b.z),"=r"(q0b.w) : "r"(p0h)); p0h += 1024u;
                    asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1b.x),"=r"(q1b.y),"=r"(q1b.z),"=r"(q1b.w) : "r"(p1h)); p1h += 1024u;
                }
                #undef V14_B3_1
            }
            const uint32_t e00 = v14_h2pair_pos_to_e2m6<false>(b0[0], b0[1]);
            const uint32_t e01 = v14_h2pair_pos_to_e2m6<false>(b0[2], b0[3]);
            const uint32_t e02 = v14_h2pair_pos_to_e2m6<false>(b0[4], b0[5]);
            const uint32_t e03 = v14_h2pair_pos_to_e2m6<false>(b0[6], b0[7]);
            const uint32_t e10 = v14_h2pair_pos_to_e2m6<false>(b1[0], b1[1]);
            const uint32_t e11 = v14_h2pair_pos_to_e2m6<false>(b1[2], b1[3]);
            const uint32_t e12 = v14_h2pair_pos_to_e2m6<false>(b1[4], b1[5]);
            const uint32_t e13 = v14_h2pair_pos_to_e2m6<false>(b1[6], b1[7]);
            st_dp_na_el_u64(&dp_out[(size_t)(d0_b | g) * 8u + t_in],      make_uint2(e00, e01), pol_el);
            st_dp_na_el_u64(&dp_out[(size_t)(d0_b | g) * 8u + 4u + t_in], make_uint2(e02, e03), pol_el);
            st_dp_na_el_u64(&dp_out[(size_t)(d1_b | g) * 8u + t_in],      make_uint2(e10, e11), pol_el);
            st_dp_na_el_u64(&dp_out[(size_t)(d1_b | g) * 8u + 4u + t_in], make_uint2(e12, e13), pol_el);
            if (sp1 != nullptr) {
                flush_bp_v14_xpose_b3(sp1, d0_b | g, b0, t_in, half_only, pol_ef);
                flush_bp_v14_xpose_b3(sp1, d1_b | g, b1, t_in, half_only, pol_ef);
            }
            mq0 = __vminu4(mq0, __vminu4(e00, e10));
            mq1 = __vminu4(mq1, __vminu4(e01, e11));
            mq2 = __vminu4(mq2, __vminu4(e02, e12));
            mq3 = __vminu4(mq3, __vminu4(e03, e13));
        }
        asm volatile("bar.sync %0, 128;" :: "r"(sub_bar) : "memory");
    }
    #pragma unroll
    for (int off = 4; off <= 16; off <<= 1) {
        mq0 = __vminu4(mq0, __shfl_xor_sync(0xFFFFFFFFu, mq0, off));
        mq1 = __vminu4(mq1, __shfl_xor_sync(0xFFFFFFFFu, mq1, off));
        mq2 = __vminu4(mq2, __shfl_xor_sync(0xFFFFFFFFu, mq2, off));
        mq3 = __vminu4(mq3, __shfl_xor_sync(0xFFFFFFFFu, mq3, off));
    }
    if (g == 0u) {
        const uint32_t t2 = t_in << 1;
        atomicMin(&s_lm_mq[ 0u | t2],  mq0        & 0xFFu); atomicMin(&s_lm_mq[ 1u | t2], (mq0 >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[ 8u | t2], (mq0 >> 16) & 0xFFu); atomicMin(&s_lm_mq[ 9u | t2], (mq0 >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[16u | t2],  mq1        & 0xFFu); atomicMin(&s_lm_mq[17u | t2], (mq1 >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[24u | t2], (mq1 >> 16) & 0xFFu); atomicMin(&s_lm_mq[25u | t2], (mq1 >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[32u | t2],  mq2        & 0xFFu); atomicMin(&s_lm_mq[33u | t2], (mq2 >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[40u | t2], (mq2 >> 16) & 0xFFu); atomicMin(&s_lm_mq[41u | t2], (mq2 >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[48u | t2],  mq3        & 0xFFu); atomicMin(&s_lm_mq[49u | t2], (mq3 >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[56u | t2], (mq3 >> 16) & 0xFFu); atomicMin(&s_lm_mq[57u | t2], (mq3 >> 24) & 0xFFu);
    }
}

template <bool USE_B2>
__device__ __noinline__ void v14_b4_sweep_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint32_t* __restrict__ s_b4,
    const uint32_t* __restrict__ s_n2_e4,
    uint32_t* __restrict__ s_lm_mq,
    uint8_t* const s_bp_sp[2][4],
    const uint8_t s_bp_pack[4],
    uint32_t W_loc,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    constexpr uint32_t BIAS_H2_4 = USE_B2 ? 0x40004000u : 0x44004400u;
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const bool     is_t2    = (t_in == 2u);
    const uint32_t sub_mul  = (t_in == 1u) ? 3u : ((t_in == 3u) ? 6u : 0u);
    const uint32_t s_n2_off = (uint32_t)__cvta_generic_to_shared(&s_n2_e4[0]);
    const uint32_t sub_cta  = warp_id >> 4;
    const uint32_t w_e      = warp_id & 15u;
    const uint32_t sub_bar  = sub_cta + 1u;
    const uint32_t sub_id   = sub_cta * gridDim.x + blockIdx.x;
    const uint32_t sub_str  = gridDim.x << 1;
    uint4* const   s_sub    = s_dyn_smem + (size_t)sub_cta * 2048u;
    const uint32_t s_st1_lo = (uint32_t)__cvta_generic_to_shared(&s_sub[v14_swiz8(w_e, t_in)]);
    const uint32_t s_st1_hi = (uint32_t)__cvta_generic_to_shared(&s_sub[v14_swiz8(w_e, 4u | t_in)]);

    uint32_t cur_w = 0u;
    uint32_t mq0 = 0xFFFFFFFFu, mq1 = 0xFFFFFFFFu, mq2 = 0xFFFFFFFFu, mq3 = 0xFFFFFFFFu;
    auto flush_mq = [&](uint32_t wl) {
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            mq0 = __vminu4(mq0, __shfl_xor_sync(0xFFFFFFFFu, mq0, off));
            mq1 = __vminu4(mq1, __shfl_xor_sync(0xFFFFFFFFu, mq1, off));
            mq2 = __vminu4(mq2, __shfl_xor_sync(0xFFFFFFFFu, mq2, off));
            mq3 = __vminu4(mq3, __shfl_xor_sync(0xFFFFFFFFu, mq3, off));
        }
        if (g == 0u) {
            const uint32_t wb = (wl << 6) | (t_in << 1);
            atomicMin(&s_lm_mq[wb |  0u],  mq0        & 0xFFu); atomicMin(&s_lm_mq[wb |  1u], (mq0 >>  8) & 0xFFu);
            atomicMin(&s_lm_mq[wb |  8u], (mq0 >> 16) & 0xFFu); atomicMin(&s_lm_mq[wb |  9u], (mq0 >> 24) & 0xFFu);
            atomicMin(&s_lm_mq[wb | 16u],  mq1        & 0xFFu); atomicMin(&s_lm_mq[wb | 17u], (mq1 >>  8) & 0xFFu);
            atomicMin(&s_lm_mq[wb | 24u], (mq1 >> 16) & 0xFFu); atomicMin(&s_lm_mq[wb | 25u], (mq1 >> 24) & 0xFFu);
            atomicMin(&s_lm_mq[wb | 32u],  mq2        & 0xFFu); atomicMin(&s_lm_mq[wb | 33u], (mq2 >>  8) & 0xFFu);
            atomicMin(&s_lm_mq[wb | 40u], (mq2 >> 16) & 0xFFu); atomicMin(&s_lm_mq[wb | 41u], (mq2 >> 24) & 0xFFu);
            atomicMin(&s_lm_mq[wb | 48u],  mq3        & 0xFFu); atomicMin(&s_lm_mq[wb | 49u], (mq3 >>  8) & 0xFFu);
            atomicMin(&s_lm_mq[wb | 56u], (mq3 >> 16) & 0xFFu); atomicMin(&s_lm_mq[wb | 57u], (mq3 >> 24) & 0xFFu);
        }
    };

    const uint32_t total_items = W_loc * 256u;
    #pragma unroll 1
    for (uint32_t item = sub_id; item < total_items; item += sub_str) {
        const uint32_t w_l  = item >> 8;
        const uint32_t x_lo = item & 255u;
        if (w_l != cur_w) {
            flush_mq(cur_w);
            mq0 = 0xFFFFFFFFu; mq1 = 0xFFFFFFFFu; mq2 = 0xFFFFFFFFu; mq3 = 0xFFFFFFFFu;
            cur_w = w_l;
        }
        // st == 0
        {
            uint32_t bt[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bt[i] = s_b4[(w_l << 9) | (i << 5) | lane_id];
            const uint32_t db   = (w_e << 12) | (x_lo << 4);
            const uint32_t* lp  = g_q7x_lut_e4 + (db | g);
            const uint2* dp_p0  = dp_in + (size_t)w_l * 65536u * 8u + (size_t)(((w_e << 8) | x_lo) * 8u + t_in);
            uint32_t w0 = ld_lut_el_u32(lp, pol_el);
            uint32_t w1 = ld_lut_el_u32(lp + 8u, pol_el); lp += 65536u;
            uint2 dpa = ld_dp_na_el_u64(dp_p0, pol_el), dpb = ld_dp_na_el_u64(dp_p0 + 4u, pol_el); dp_p0 += 4096u * 8u;
            uint32_t b0[8], b1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { b0[i] = 0x7BFF7BFFu; b1[i] = 0x7BFF7BFFu; }

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00100010u; ks += 0x00010001u) {
                const uint32_t a0 = v14_decode_a_from_e4(w0, is_t2, sub_mul, s_n2_off);
                const uint32_t a1 = v14_decode_a_from_e4(w1, is_t2, sub_mul, s_n2_off);
                if (ks < 0x000F000Fu) { w0 = ld_lut_el_u32(lp, pol_el); w1 = ld_lut_el_u32(lp + 8u, pol_el); lp += 65536u; }
                const uint32_t ax = dpa.x, ay = dpa.y, bx = dpb.x, by = dpb.y;
                if (ks < 0x000F000Fu) { dpa = ld_dp_na_el_u64(dp_p0, pol_el); dpb = ld_dp_na_el_u64(dp_p0 + 4u, pol_el); dp_p0 += 4096u * 8u; }
                uint32_t d0, d1, c0;
                #define V14_B4_0(I, SRC, PS) do { \
                    c0 = __byte_perm(SRC, 0u, PS) * 16u + BIAS_H2_4; \
                    qmma_16816(d0, d1, a0, a1, bt[I], c0, c0); \
                    b0[I] = h2_min(b0[I], v14_lop3_stamp(d0, ks, 0xFFF0FFF0u)); \
                    b1[I] = h2_min(b1[I], v14_lop3_stamp(d1, ks, 0xFFF0FFF0u)); \
                } while (0)
                V14_B4_0(0, ax, 0x4140u); V14_B4_0(1, ax, 0x4342u); V14_B4_0(2, ay, 0x4140u); V14_B4_0(3, ay, 0x4342u);
                V14_B4_0(4, bx, 0x4140u); V14_B4_0(5, bx, 0x4342u); V14_B4_0(6, by, 0x4140u); V14_B4_0(7, by, 0x4342u);
                #undef V14_B4_0
            }
            const uint32_t r0 = (w_e << 4) | g, r1 = r0 | 8u;
            // Midpoint-centered 4-bit strip (0 bias vs floor &0xFFF0FFF0!)
            s_sub[v14_swiz8(r0, t_in)]      = make_uint4((b0[0]&0xFFF0FFF0u)|0x00080008u, (b0[1]&0xFFF0FFF0u)|0x00080008u, (b0[2]&0xFFF0FFF0u)|0x00080008u, (b0[3]&0xFFF0FFF0u)|0x00080008u);
            s_sub[v14_swiz8(r0, 4u | t_in)] = make_uint4((b0[4]&0xFFF0FFF0u)|0x00080008u, (b0[5]&0xFFF0FFF0u)|0x00080008u, (b0[6]&0xFFF0FFF0u)|0x00080008u, (b0[7]&0xFFF0FFF0u)|0x00080008u);
            s_sub[v14_swiz8(r1, t_in)]      = make_uint4((b1[0]&0xFFF0FFF0u)|0x00080008u, (b1[1]&0xFFF0FFF0u)|0x00080008u, (b1[2]&0xFFF0FFF0u)|0x00080008u, (b1[3]&0xFFF0FFF0u)|0x00080008u);
            s_sub[v14_swiz8(r1, 4u | t_in)] = make_uint4((b1[4]&0xFFF0FFF0u)|0x00080008u, (b1[5]&0xFFF0FFF0u)|0x00080008u, (b1[6]&0xFFF0FFF0u)|0x00080008u, (b1[7]&0xFFF0FFF0u)|0x00080008u);
            uint8_t* const sp0 = s_bp_sp[0][w_l];
            if (sp0 != nullptr) {
                const bool ho = (s_bp_pack[w_l] != 0u);
                flush_bp_v14_xpose_b4(sp0, db | g,      b0, t_in, ho, pol_ef);
                flush_bp_v14_xpose_b4(sp0, db | 8u | g, b1, t_in, ho, pol_ef);
            }
        }
        asm volatile("bar.sync %0, 512;" :: "r"(sub_bar) : "memory");
        // st == 1
        {
            uint32_t bt[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bt[i] = s_b4[(w_l << 9) | 256u | (i << 5) | lane_id];
            const uint32_t db  = (x_lo << 8) | (w_e << 4);
            const uint32_t* lp = g_q7x_lut_e4 + (db | g);
            uint32_t slo = s_st1_lo, shi = s_st1_hi;
            uint32_t w0 = ld_lut_el_u32(lp, pol_el);
            uint32_t w1 = ld_lut_el_u32(lp + 8u, pol_el); lp += 65536u;
            uint4 da, db4;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(da.x),"=r"(da.y),"=r"(da.z),"=r"(da.w) : "r"(slo)); slo += 2048u;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(db4.x),"=r"(db4.y),"=r"(db4.z),"=r"(db4.w) : "r"(shi)); shi += 2048u;
            uint32_t b0[8], b1[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { b0[i] = 0x7BFF7BFFu; b1[i] = 0x7BFF7BFFu; }

            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00100010u; ks += 0x00010001u) {
                const uint32_t a0 = v14_decode_a_from_e4(w0, is_t2, sub_mul, s_n2_off);
                const uint32_t a1 = v14_decode_a_from_e4(w1, is_t2, sub_mul, s_n2_off);
                if (ks < 0x000F000Fu) { w0 = ld_lut_el_u32(lp, pol_el); w1 = ld_lut_el_u32(lp + 8u, pol_el); lp += 65536u; }
                uint32_t d0, d1;
                #define V14_B4_1(I, C) do { \
                    qmma_16816(d0, d1, a0, a1, bt[I], C, C); \
                    b0[I] = h2_min(b0[I], v14_lop3_stamp(d0, ks, 0xFFF0FFF0u)); \
                    b1[I] = h2_min(b1[I], v14_lop3_stamp(d1, ks, 0xFFF0FFF0u)); \
                } while (0)
                V14_B4_1(0, da.x); V14_B4_1(1, da.y); V14_B4_1(2, da.z); V14_B4_1(3, da.w);
                if (ks < 0x000F000Fu) { asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(da.x),"=r"(da.y),"=r"(da.z),"=r"(da.w) : "r"(slo)); slo += 2048u; }
                V14_B4_1(4, db4.x); V14_B4_1(5, db4.y); V14_B4_1(6, db4.z); V14_B4_1(7, db4.w);
                if (ks < 0x000F000Fu) { asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(db4.x),"=r"(db4.y),"=r"(db4.z),"=r"(db4.w) : "r"(shi)); shi += 2048u; }
                #undef V14_B4_1
            }
            uint2* const dout_w = dp_out + (size_t)w_l * 65536u * 8u;
            const uint32_t e00 = v14_h2pair_pos_to_e2m6<USE_B2>(b0[0], b0[1]);
            const uint32_t e01 = v14_h2pair_pos_to_e2m6<USE_B2>(b0[2], b0[3]);
            const uint32_t e02 = v14_h2pair_pos_to_e2m6<USE_B2>(b0[4], b0[5]);
            const uint32_t e03 = v14_h2pair_pos_to_e2m6<USE_B2>(b0[6], b0[7]);
            const uint32_t e10 = v14_h2pair_pos_to_e2m6<USE_B2>(b1[0], b1[1]);
            const uint32_t e11 = v14_h2pair_pos_to_e2m6<USE_B2>(b1[2], b1[3]);
            const uint32_t e12 = v14_h2pair_pos_to_e2m6<USE_B2>(b1[4], b1[5]);
            const uint32_t e13 = v14_h2pair_pos_to_e2m6<USE_B2>(b1[6], b1[7]);
            st_dp_na_el_u64(&dout_w[(size_t)(db | g) * 8u + t_in],           make_uint2(e00, e01), pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)(db | g) * 8u + 4u + t_in],      make_uint2(e02, e03), pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)(db | 8u | g) * 8u + t_in],      make_uint2(e10, e11), pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)(db | 8u | g) * 8u + 4u + t_in], make_uint2(e12, e13), pol_el);
            uint8_t* const sp1 = s_bp_sp[1][w_l];
            if (sp1 != nullptr) {
                const bool ho = (s_bp_pack[w_l] != 0u);
                flush_bp_v14_xpose_b4(sp1, db | g,      b0, t_in, ho, pol_ef);
                flush_bp_v14_xpose_b4(sp1, db | 8u | g, b1, t_in, ho, pol_ef);
            }
            mq0 = __vminu4(mq0, __vminu4(e00, e10));
            mq1 = __vminu4(mq1, __vminu4(e01, e11));
            mq2 = __vminu4(mq2, __vminu4(e02, e12));
            mq3 = __vminu4(mq3, __vminu4(e03, e13));
        }
        asm volatile("bar.sync %0, 512;" :: "r"(sub_bar) : "memory");
    }
    flush_mq(cur_w);
}

template <bool USE_B2>
__device__ __noinline__ void v14_b5_sweep_2s(
    const uint2* __restrict__ dp_in,
    uint2* __restrict__ dp_out,
    uint4* __restrict__ s_dyn_smem,
    const uint32_t* __restrict__ g_b5,
    uint32_t s_b5_tiles[6][32],
    uint8_t* const s_bp_sp[2][4],
    uint32_t* __restrict__ g_mq_out,
    uint64_t pol_el,
    uint64_t pol_ef)
{
    constexpr uint32_t BIAS_H2_5 = USE_B2 ? 0x40004000u : 0x44004400u;
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t lut_lane = (g << 1) | (uint32_t)(t_in == 2u);
    const uint32_t sub_mul  = (t_in == 1u) ? 3u : ((t_in == 3u) ? 6u : 0u);
    uint4* const   s_lo     = s_dyn_smem;               // 64 KiB (4096 uint4)
    uint2* const   s_hi     = reinterpret_cast<uint2*>(s_lo + 4096u); // 32 KiB (4096 uint2)
    const uint32_t s_lo_st1 = (uint32_t)__cvta_generic_to_shared(&s_lo[(warp_id << 2) | (t_in ^ (warp_id & 3u))]);
    const uint32_t s_hi_st1 = (uint32_t)__cvta_generic_to_shared(&s_hi[(warp_id << 2) | (t_in ^ (warp_id & 3u))]);

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < 96u; item += gridDim.x) {
        const uint32_t w_l  = item >> 5;
        const uint32_t x_lo = item & 31u;

        // st == 0 (8M g_q7x_lut_e4n2 + 2-insn nz_sub, bt0..5 in regs or clean C++ SMEM, 0 CSE bug!)
        if (tid < 192u) s_b5_tiles[tid >> 5][tid & 31u] = g_b5[w_l * 384u + tid];
        __syncthreads();
        {
            const uint32_t bt0 = s_b5_tiles[0][lane_id], bt1 = s_b5_tiles[1][lane_id], bt2 = s_b5_tiles[2][lane_id];
            const uint32_t bt3 = s_b5_tiles[3][lane_id], bt4 = s_b5_tiles[4][lane_id], bt5 = s_b5_tiles[5][lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t db  = (warp_id << 10) | (x_lo << 5) | (sub << 4);
                const uint32_t* lp = g_q7x_lut_e4n2 + ((db << 1) | lut_lane);
                const uint2* dp_p  = dp_in + (size_t)w_l * 32768u * 6u + (size_t)((warp_id << 5) | x_lo) * 6u;
                uint32_t w0 = ld_lut_el_u32(lp, pol_el);
                uint32_t w1 = ld_lut_el_u32(lp + 16u, pol_el); lp += 65536u;
                uint2 dpa = ld_dp_na_el_u64(dp_p + t_in, pol_el);
                uint32_t dpb = ld_dp_na_el_u32(&reinterpret_cast<const uint32_t*>(dp_p + 4u)[t_in], pol_el);
                dp_p += 1024u * 6u;

                uint32_t b0_0=0x7BFF7BFFu,b1_0=0x7BFF7BFFu,k0_0=0,k1_0=0;
                uint32_t b0_1=0x7BFF7BFFu,b1_1=0x7BFF7BFFu,k0_1=0,k1_1=0;
                uint32_t b0_2=0x7BFF7BFFu,b1_2=0x7BFF7BFFu,k0_2=0,k1_2=0;
                uint32_t b0_3=0x7BFF7BFFu,b1_3=0x7BFF7BFFu,k0_3=0,k1_3=0;
                uint32_t b0_4=0x7BFF7BFFu,b1_4=0x7BFF7BFFu,k0_4=0,k1_4=0;
                uint32_t b0_5=0x7BFF7BFFu,b1_5=0x7BFF7BFFu,k0_5=0,k1_5=0;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00200020u; ks += 0x00010001u) {
                    const uint32_t a0 = v14_nz_sub(w0, sub_mul);
                    const uint32_t a1 = v14_nz_sub(w1, sub_mul);
                    if (ks < 0x001F001Fu) { w0 = ld_lut_el_u32(lp, pol_el); w1 = ld_lut_el_u32(lp + 16u, pol_el); lp += 65536u; }
                    const uint32_t ax = dpa.x, ay = dpa.y, bx = dpb;
                    if (ks < 0x001F001Fu) {
                        dpa = ld_dp_na_el_u64(dp_p + t_in, pol_el);
                        dpb = ld_dp_na_el_u32(&reinterpret_cast<const uint32_t*>(dp_p + 4u)[t_in], pol_el);
                        dp_p += 1024u * 6u;
                    }
                    uint32_t d0, d1, c0;
                    #define V14_B5_0(BT, SRC, PS, B0, B1, K0, K1) do { \
                        c0 = __byte_perm(SRC, 0u, PS) * 16u + BIAS_H2_5; \
                        qmma_16816(d0, d1, a0, a1, BT, c0, c0); \
                        v14_argmin_exact(d0, B0, K0, ks); v14_argmin_exact(d1, B1, K1, ks); \
                    } while (0)
                    V14_B5_0(bt0, ax, 0x4140u, b0_0, b1_0, k0_0, k1_0);
                    V14_B5_0(bt1, ax, 0x4342u, b0_1, b1_1, k0_1, k1_1);
                    V14_B5_0(bt2, ay, 0x4140u, b0_2, b1_2, k0_2, k1_2);
                    V14_B5_0(bt3, ay, 0x4342u, b0_3, b1_3, k0_3, k1_3);
                    V14_B5_0(bt4, bx, 0x4140u, b0_4, b1_4, k0_4, k1_4);
                    V14_B5_0(bt5, bx, 0x4342u, b0_5, b1_5, k0_5, k1_5);
                    #undef V14_B5_0
                }
                const uint32_t r0 = (warp_id << 5) | (sub << 4) | g, r1 = r0 | 8u;
                s_lo[(r0 << 2) | (t_in ^ (r0 & 3u))] = make_uint4(b0_0, b0_1, b0_2, b0_3);
                s_hi[(r0 << 2) | (t_in ^ (r0 & 3u))] = make_uint2(b0_4, b0_5);
                s_lo[(r1 << 2) | (t_in ^ (r1 & 3u))] = make_uint4(b1_0, b1_1, b1_2, b1_3);
                s_hi[(r1 << 2) | (t_in ^ (r1 & 3u))] = make_uint2(b1_4, b1_5);
                uint8_t* const sp0 = s_bp_sp[0][w_l];
                if (sp0 != nullptr) {
                    flush_bp_v14_xpose_b5(sp0, db | g,      k0_0, k0_1, k0_2, k0_3, k0_4, k0_5, t_in, pol_ef);
                    flush_bp_v14_xpose_b5(sp0, db | 8u | g, k1_0, k1_1, k1_2, k1_3, k1_4, k1_5, t_in, pol_ef);
                }
            }
        }
        __syncthreads();
        if (tid < 192u) s_b5_tiles[tid >> 5][tid & 31u] = g_b5[w_l * 384u + 192u + tid];
        __syncthreads();

        // st == 1
        uint32_t mq0 = 0xFFFFFFFFu, mq1 = 0xFFFFFFFFu, mq2 = 0xFFFFFFFFu;
        {
            const uint32_t bt0 = s_b5_tiles[0][lane_id], bt1 = s_b5_tiles[1][lane_id], bt2 = s_b5_tiles[2][lane_id];
            const uint32_t bt3 = s_b5_tiles[3][lane_id], bt4 = s_b5_tiles[4][lane_id], bt5 = s_b5_tiles[5][lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t db  = (x_lo << 10) | (warp_id << 5) | (sub << 4);
                const uint32_t* lp = g_q7x_lut_e4n2 + ((db << 1) | lut_lane);
                uint32_t slo = s_lo_st1, shi = s_hi_st1;
                uint32_t w0 = ld_lut_el_u32(lp, pol_el);
                uint32_t w1 = ld_lut_el_u32(lp + 16u, pol_el); lp += 65536u;
                uint4 da;
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(da.x),"=r"(da.y),"=r"(da.z),"=r"(da.w) : "r"(slo)); slo += 2048u;

                uint32_t b0_0=0x7BFF7BFFu,b1_0=0x7BFF7BFFu,k0_0=0,k1_0=0;
                uint32_t b0_1=0x7BFF7BFFu,b1_1=0x7BFF7BFFu,k0_1=0,k1_1=0;
                uint32_t b0_2=0x7BFF7BFFu,b1_2=0x7BFF7BFFu,k0_2=0,k1_2=0;
                uint32_t b0_3=0x7BFF7BFFu,b1_3=0x7BFF7BFFu,k0_3=0,k1_3=0;
                uint32_t b0_4=0x7BFF7BFFu,b1_4=0x7BFF7BFFu,k0_4=0,k1_4=0;
                uint32_t b0_5=0x7BFF7BFFu,b1_5=0x7BFF7BFFu,k0_5=0,k1_5=0;

                #pragma unroll 1
                for (uint32_t ks = 0u; ks < 0x00200020u; ks += 0x00010001u) {
                    const uint32_t a0 = v14_nz_sub(w0, sub_mul);
                    const uint32_t a1 = v14_nz_sub(w1, sub_mul);
                    if (ks < 0x001F001Fu) { w0 = ld_lut_el_u32(lp, pol_el); w1 = ld_lut_el_u32(lp + 16u, pol_el); lp += 65536u; }
                    uint2 db2;
                    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(db2.x),"=r"(db2.y) : "r"(shi)); shi += 1024u;
                    uint32_t d0, d1;
                    #define V14_B5_1(BT, C, B0, B1, K0, K1) do { \
                        qmma_16816(d0, d1, a0, a1, BT, C, C); \
                        v14_argmin_exact(d0, B0, K0, ks); v14_argmin_exact(d1, B1, K1, ks); \
                    } while (0)
                    V14_B5_1(bt0, da.x, b0_0, b1_0, k0_0, k1_0);
                    V14_B5_1(bt1, da.y, b0_1, b1_1, k0_1, k1_1);
                    V14_B5_1(bt2, da.z, b0_2, b1_2, k0_2, k1_2);
                    V14_B5_1(bt3, da.w, b0_3, b1_3, k0_3, k1_3);
                    if (ks < 0x001F001Fu) { asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(da.x),"=r"(da.y),"=r"(da.z),"=r"(da.w) : "r"(slo)); slo += 2048u; }
                    V14_B5_1(bt4, db2.x, b0_4, b1_4, k0_4, k1_4);
                    V14_B5_1(bt5, db2.y, b0_5, b1_5, k0_5, k1_5);
                    #undef V14_B5_1
                }
                uint2* const dout_lo = dp_out + (size_t)w_l * 32768u * 6u;
                const uint32_t e00 = v14_h2pair_pos_to_e2m6<USE_B2>(b0_0, b0_1);
                const uint32_t e01 = v14_h2pair_pos_to_e2m6<USE_B2>(b0_2, b0_3);
                const uint32_t e02 = v14_h2pair_pos_to_e2m6<USE_B2>(b0_4, b0_5);
                const uint32_t e10 = v14_h2pair_pos_to_e2m6<USE_B2>(b1_0, b1_1);
                const uint32_t e11 = v14_h2pair_pos_to_e2m6<USE_B2>(b1_2, b1_3);
                const uint32_t e12 = v14_h2pair_pos_to_e2m6<USE_B2>(b1_4, b1_5);
                const size_t o0 = (size_t)(db | g) * 6u, o1 = (size_t)(db | 8u | g) * 6u;
                st_dp_na_el_u64(&dout_lo[o0 + t_in], make_uint2(e00, e01), pol_el);
                st_dp_na_el_u64(&dout_lo[o1 + t_in], make_uint2(e10, e11), pol_el);
                st_dp_na_el_u32(&reinterpret_cast<uint32_t*>(dout_lo + o0 + 4u)[t_in], e02, pol_el);
                st_dp_na_el_u32(&reinterpret_cast<uint32_t*>(dout_lo + o1 + 4u)[t_in], e12, pol_el);
                uint8_t* const sp1 = s_bp_sp[1][w_l];
                if (sp1 != nullptr) {
                    flush_bp_v14_xpose_b5(sp1, db | g,      k0_0, k0_1, k0_2, k0_3, k0_4, k0_5, t_in, pol_ef);
                    flush_bp_v14_xpose_b5(sp1, db | 8u | g, k1_0, k1_1, k1_2, k1_3, k1_4, k1_5, t_in, pol_ef);
                }
                mq0 = __vminu4(mq0, __vminu4(e00, e10));
                mq1 = __vminu4(mq1, __vminu4(e01, e11));
                mq2 = __vminu4(mq2, __vminu4(e02, e12));
            }
        }
        // CTA-level mq reduction via s_b5_tiles (16x fewer global atomics, 0 warp contention!)
        __syncthreads();
        uint32_t* s_mq = &s_b5_tiles[0][0];
        if (tid < 48u) s_mq[tid] = 255u;
        __syncthreads();
        #pragma unroll
        for (int off = 4; off <= 16; off <<= 1) {
            mq0 = __vminu4(mq0, __shfl_xor_sync(0xFFFFFFFFu, mq0, off));
            mq1 = __vminu4(mq1, __shfl_xor_sync(0xFFFFFFFFu, mq1, off));
            mq2 = __vminu4(mq2, __shfl_xor_sync(0xFFFFFFFFu, mq2, off));
        }
        if (g == 0u) {
            const uint32_t t2 = t_in << 1;
            atomicMin(&s_mq[t2 +  0u],  mq0        & 0xFFu); atomicMin(&s_mq[t2 +  1u], (mq0 >>  8) & 0xFFu);
            atomicMin(&s_mq[t2 +  8u], (mq0 >> 16) & 0xFFu); atomicMin(&s_mq[t2 +  9u], (mq0 >> 24) & 0xFFu);
            atomicMin(&s_mq[t2 + 16u],  mq1        & 0xFFu); atomicMin(&s_mq[t2 + 17u], (mq1 >>  8) & 0xFFu);
            atomicMin(&s_mq[t2 + 24u], (mq1 >> 16) & 0xFFu); atomicMin(&s_mq[t2 + 25u], (mq1 >> 24) & 0xFFu);
            atomicMin(&s_mq[t2 + 32u],  mq2        & 0xFFu); atomicMin(&s_mq[t2 + 33u], (mq2 >>  8) & 0xFFu);
            atomicMin(&s_mq[t2 + 40u], (mq2 >> 16) & 0xFFu); atomicMin(&s_mq[t2 + 41u], (mq2 >> 24) & 0xFFu);
        }
        __syncthreads();
        if (tid < 48u) atomicMin(&g_mq_out[w_l * 48u + tid], s_mq[tid]);
        __syncthreads();
    }
}

// ============================================================================
// V15 BI-WAVA 2-Step Backward DP Engines (B=3, B=4, B=5; __noinline__, 0 spills!)
//   - B=3 (64t/32t): 8x128 sub-CTAs, 64 KiB SMEM, 0 ks loop, 8x fewer L2 DP reads!
//   - B=4 (128t/96t): 32 warps, 32 KiB SMEM EXACT, Zero-Inner-Shuffle yhi=0..1!
//   - B=5 (144t): 32 warps, 96 KiB SMEM EXACT, 8M LUT, Zero-Inner-Shuffle yhi=0..3!
// ============================================================================
__device__ __forceinline__ void v15_pack_bp_b3(
    const uint32_t b[8], bool half_only, uint32_t& w32, uint16_t& w16)
{
    const uint32_t t0 = b[0] & 7u, t1 = (b[0] >> 16) & 7u, t2 = b[1] & 7u, t3 = (b[1] >> 16) & 7u;
    const uint32_t t4 = b[2] & 7u, t5 = (b[2] >> 16) & 7u, t6 = b[3] & 7u, t7 = (b[3] >> 16) & 7u;
    if (half_only) {
        w32 = t0 | (t1<<3) | (t2<<6) | (t3<<9) | (t4<<12) | (t5<<15) | (t6<<18) | (t7<<21);
        w16 = 0u;
    } else {
        const uint32_t t8 = b[4] & 7u, t9 = (b[4] >> 16) & 7u;
        const uint32_t ta = b[5] & 7u, tb = (b[5] >> 16) & 7u, tc = b[6] & 7u, td = (b[6] >> 16) & 7u;
        const uint32_t te = b[7] & 7u, tf = (b[7] >> 16) & 7u;
        w32 = t0 | (t1<<3) | (t2<<6) | (t3<<9) | (t4<<12) | (t5<<15) | (t6<<18) | (t7<<21) | (t8<<24) | (t9<<27) | ((tf&3u)<<30);
        w16 = (uint16_t)(ta | (tb<<3) | (tc<<6) | (td<<9) | (te<<12) | ((tf>>2)<<15));
    }
}

__device__ __forceinline__ uint2 v15_pack_bp_b4(const uint32_t b[8], uint32_t hm) {
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t k0 = (b[i] & 7u) | (((hm >> (2 * i)) & 1u) << 3);
        const uint32_t k1 = ((b[i] >> 16) & 7u) | (((hm >> (2 * i + 1)) & 1u) << 3);
        lo |= (k0 << (i * 8)) | (k1 << (i * 8 + 4));
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t k0 = (b[4 + i] & 7u) | (((hm >> (8 + 2 * i)) & 1u) << 3);
        const uint32_t k1 = ((b[4 + i] >> 16) & 7u) | (((hm >> (8 + 2 * i + 1)) & 1u) << 3);
        hi |= (k0 << (i * 8)) | (k1 << (i * 8 + 4));
    }
    return make_uint2(lo, hi);
}

__device__ __forceinline__ uint2 v15_pack_bp_b5(const uint32_t b[6], uint32_t hi2) {
    uint32_t lo = 0u, hi = 0u;
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const uint32_t k0 = (b[i] & 7u) | (((hi2 >> (4 * i)) & 3u) << 3);
        const uint32_t k1 = ((b[i] >> 16) & 7u) | (((hi2 >> (4 * i + 2)) & 3u) << 3);
        lo |= (k0 << (i * 10)) | (k1 << (i * 10 + 5));
    }
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        const uint32_t k0 = (b[3 + i] & 7u) | (((hi2 >> (12 + 4 * i)) & 3u) << 3);
        const uint32_t k1 = ((b[3 + i] >> 16) & 7u) | (((hi2 >> (12 + 4 * i + 2)) & 3u) << 3);
        hi |= (k0 << (i * 10)) | (k1 << (i * 10 + 5));
    }
    return make_uint2(lo, hi);
}

// ============================================================================
// V15.2 Zero-LUT 1-POPC OTF HMMA.1688 2-Step Backward DP (B=3, 4, 5)
//   Exact full-FP16 dual of V13 Forward DP!
//   - B=3: 64t (4x256 sub-CTAs, 32 KiB SMEM, 0.097 ms/2s, PACK24 rotated)
//   - B=4: 128t (W<=2x64t, 32 KiB SMEM, 0.162 ms/2s, PACK32 rotated)
//   - B=5: 144t (W=3x48t, 96 KiB SMEM, 0.161 ms/2s, single-u2 6B DP, PACK40+20)
// ============================================================================

__device__ __noinline__ void v15_b3_hmma_bwd_2s(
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

    const uint32_t x_sub   = warp_id >> 3;
    const uint32_t w_idx   = warp_id & 7u;
    const uint32_t sub_bar = x_sub + 1u;
    const uint32_t sub_id  = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_str = gridDim.x << 2;
    uint4* const   s_mid   = s_dyn_smem + (size_t)x_sub * 512u;
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(w_idx, g)]);
    const uint32_t bp_off  = (t_in << 3) | g;
    uint32_t* const bp0_l0 = reinterpret_cast<uint32_t*>(bp0_lo) + bp_off;
    uint32_t* const bp0_l1 = (bp0_hi != nullptr) ? (reinterpret_cast<uint32_t*>(bp0_hi) + bp_off) : nullptr;
    uint32_t* const bp1_l0 = reinterpret_cast<uint32_t*>(bp1_lo) + bp_off;
    uint32_t* const bp1_l1 = (bp1_hi != nullptr) ? (reinterpret_cast<uint32_t*>(bp1_hi) + bp_off) : nullptr;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr uint32_t BH2_3 = v13_e2m6_bias_h2<3>();

    #pragma unroll 1
    for (uint32_t x_mid = sub_id; x_mid < 2048u; x_mid += sub_str) {
        // st == 0: s_m(v) = (v<<14)|(x_mid<<3)|w_idx, y1=0..7 (peeled y1=0 & y1=7 -> 0 R2UR, 0 branch!)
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
            // V16 swapped row order: row = (w_idx << 3) | v -> st1 stride is constant +1024 B (0 S2R/IMAD/LOP3!)
            const uint32_t r0 = (w_idx << 3) | n0, r1 = (w_idx << 3) | n1;
            s_mid[swiz_col(r0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            s_mid[swiz_col(r1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t g8 = (x_mid << 3) | w_idx;
            flush_bp_v13_pack24_fast(bp0_l0, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
            if (bp0_l1 != nullptr) flush_bp_v13_pack24_fast(bp0_l1, g8, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
        // st == 1: s_prev(u) = (u<<14)|(w_idx<<11)|x_mid, y0=0..7 (constant +1024 B sdp_off, peeled!)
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
            const uint32_t st0 = (n0 << 14) | (w_idx << 11) | x_mid;
            const uint32_t st1 = (n1 << 14) | (w_idx << 11) | x_mid;
            st_dp_na_el_u64(&dp_out[(size_t)st0 * 8u + g], h2u4_to_e2m6<3>(h0), pol_el);
            st_dp_na_el_u64(&dp_out[(size_t)st1 * 8u + g], h2u4_to_e2m6<3>(h1), pol_el);
            mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
            mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            const uint32_t g8 = (w_idx << 11) | x_mid;
            flush_bp_v13_pack24_fast(bp1_l0, g8, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
            if (bp1_l1 != nullptr) flush_bp_v13_pack24_fast(bp1_l1, g8, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
    }
    mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
    if (t_in == 0u) {
        const uint2 em = h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}

__device__ __noinline__ void v15_b4_hmma_bwd_2s(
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
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[swiz_col(w_e, g)]);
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
            const uint2 em = h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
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
        uint8_t* const bp0_0  = s_bp_sp[0][w_l * 2u + 0u];
        uint8_t* const bp0_1  = s_bp_sp[0][w_l * 2u + 1u];
        uint8_t* const bp1_0  = s_bp_sp[1][w_l * 2u + 0u];
        uint8_t* const bp1_1  = s_bp_sp[1][w_l * 2u + 1u];

        // st == 0 (peeled y1=0 & y1=15 -> 0 branch, 0 R2UR!)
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
            // V16 swapped row order: row = (w_e << 4) | v -> st1 stride is constant +2048 B!
            const uint32_t v0 = (hn_e << 3) | n0, v1 = (hn_e << 3) | n1;
            const uint32_t r0 = (w_e << 4) | v0, r1 = (w_e << 4) | v1;
            s_mid[swiz_col(r0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            s_mid[swiz_col(r1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            const uint32_t g8 = (((x_mid << 4) | w_e) << 1) | hn_e;
            if (bp0_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
            if (bp0_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp0_1, g8, k01_2, k23_2, k01_3, k23_3, lane_id, pol_ef);
        }
        __syncthreads();
        // st == 1 (constant +2048 B sdp_off, peeled!)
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
            st_dp_na_el_u64(&dout_w[(size_t)st0 * 8u + g], h2u4_to_e2m6<4>(h0), pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)st1 * 8u + g], h2u4_to_e2m6<4>(h1), pol_el);
            mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
            mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            const uint32_t g8 = (((w_e << 8) | x_mid) << 1) | hn_e;
            if (bp1_0 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
            if (bp1_1 != nullptr) flush_bp_v13_pack32_n8_b4_cs(bp1_1, g8, k01_2, k23_2, k01_3, k23_3, lane_id, pol_ef);
        }
        __syncthreads();
    }
    flush_mq_w(cur_w);
}

__device__ __noinline__ void v15_b5_hmma_bwd_2s(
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
    uint64_t pol_ef)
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

    uint2* const    s_lo = s_dyn_smem;
    uint32_t* const s_hi = reinterpret_cast<uint32_t*>(s_dyn_smem + 8192u);
    const uint32_t  s_lo_st1_base = (uint32_t)__cvta_generic_to_shared(&s_lo[swiz_col(warp_id, g)]);
    const uint32_t  s_hi_st1_base = (uint32_t)__cvta_generic_to_shared(&s_hi[swiz_col(warp_id, g)]);
    const uint32_t  total_items = W_loc << 5;
    constexpr uint32_t BH2_5B = v13_e2m6_bias_h2<5>();

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t w_l   = item >> 5;
        const uint32_t x_mid = item & 31u;
        const uint2*   din_lo  = dp_in  + (size_t)w_l * 32768u * 8u;
        uint2*         dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
        uint8_t* const bp0_w   = s_bp_sp[0][w_l];
        uint8_t* const bp1_w   = s_bp_sp[1][w_l];

        // st == 0 (peeled y1=0 & y1=31 -> 0 branch, 0 R2UR!)
        {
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
                uint2 dlo = ld_dp_na_el_u64(dp_lp, pol_el); dp_lp += 8u;
                uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t lx = dlo.x, ly = dlo.y;
                    dlo = ld_dp_na_el_u64(dp_lp, pol_el); dp_lp += 8u;
                    uint32_t c0, c1;
                    c0 = __byte_perm(lx, 0u, 0x4040u)*16u + BH2_5B; c1 = __byte_perm(lx, 0u, 0x4141u)*16u + BH2_5B; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(lx, 0u, 0x4242u)*16u + BH2_5B; c1 = __byte_perm(lx, 0u, 0x4343u)*16u + BH2_5B; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                    c0 = __byte_perm(ly, 0u, 0x4040u)*16u + BH2_5B; c1 = __byte_perm(ly, 0u, 0x4141u)*16u + BH2_5B; mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t lx = dlo.x, ly = dlo.y;
                    dlo = ld_dp_na_el_u64(dp_lp, pol_el); dp_lp += 8u;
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
                // V16 swapped row order: row = (warp_id << 5) | v -> st1 stride is constant +2048/+1024 B!
                const uint32_t v0 = (sub << 3) | n0, v1 = (sub << 3) | n1;
                const uint32_t r0 = (warp_id << 5) | v0, r1 = (warp_id << 5) | v1;
                s_lo[swiz_col(r0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_hi[swiz_col(r0, g)] = __byte_perm(b01_2, b23_2, 0x5410);
                s_lo[swiz_col(r1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                s_hi[swiz_col(r1, g)] = __byte_perm(b01_2, b23_2, 0x7632);
                const uint32_t g8 = (((x_mid << 5) | warp_id) << 2) | sub;
                flush_bp_v13_pack40_n8_b5_cs(bp0_w, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
                flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, g8, k01_2, k23_2, g, t_in, lane_id, pol_ef);
            }
        }
        if (tid < 48u) s_mq_tmp[tid] = 255u;
        __syncthreads();
        // st == 1 (constant +2048/+1024 B SMEM ptrs, peeled -> 0 S2R/IMAD/LOP3!)
        {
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
                const uint32_t st0 = (((sub << 3) | n0) << 10) | (warp_id << 5) | x_mid;
                const uint32_t st1 = (((sub << 3) | n1) << 10) | (warp_id << 5) | x_mid;
                st_dp_na_el_u64(&dout_lo[(size_t)st0 * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0x, r0y), h2pair_to_e2m6<5>(h0z, 0u)), pol_el);
                st_dp_na_el_u64(&dout_lo[(size_t)st1 * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1x, r1y), h2pair_to_e2m6<5>(h1z, 0u)), pol_el);
                mh0 = h2_min(mh0, h2_min(r0x, r1x)); mh1 = h2_min(mh1, h2_min(r0y, r1y)); mh2 = h2_min(mh2, h2_min(h0z, h1z));
                const uint32_t g8 = (((warp_id << 5) | x_mid) << 2) | sub;
                flush_bp_v13_pack40_n8_b5_cs(bp1_w, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
                flush_bp_v13_pack20_n8_b5_ef(bp1_w + 655360u, g8, k01_2, k23_2, g, t_in, lane_id, pol_ef);
            }
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
            mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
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

// ============================================================================
// V16 B=5 Zero-LUT 1-POPC OTF HMMA.1688 Single-uint2 6B E2M6 2-Step Forward DP
//   Parameterized W_loc (1..3 -> 48t/96t/144t), hoisted +2048/+1024 SMEM, peeled, 0 BRA.DIV!
// ============================================================================
__device__ __noinline__ void v15_b5_hmma_fwd_2s(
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
    uint64_t pol_ef)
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
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x08000000u : 0xC8000000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x009BAAF6u : 0x07C6CDAAu;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    uint2* const    s_lo = s_dyn_smem;
    uint32_t* const s_hi = reinterpret_cast<uint32_t*>(s_dyn_smem + 8192u);
    const uint32_t  s_lo_st1_base = (uint32_t)__cvta_generic_to_shared(&s_lo[swiz_col(warp_id, g)]);
    const uint32_t  s_hi_st1_base = (uint32_t)__cvta_generic_to_shared(&s_hi[swiz_col(warp_id, g)]);
    const uint32_t  total_items = W_loc << 5;
    constexpr uint32_t BH2_5F = v13_e2m6_bias_h2<5>();

    #pragma unroll 1
    for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
        const uint32_t w_l  = item >> 5;
        const uint32_t x_lo = item & 31u;
        const uint2*   din_lo  = dp_in  + (size_t)w_l * 32768u * 8u;
        uint2*         dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
        uint8_t* const bp0_w   = s_bp_sp[0][w_l];
        uint8_t* const bp1_w   = s_bp_sp[1][w_l];

        // st == 0 (peeled p=0 & p=31 -> 0 branch, 0 R2UR!)
        {
            const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
            const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
            const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t db0   = (warp_id << 10) | (x_lo << 5) | (sub << 3);
                const uint64_t p0_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
                uint32_t otf_lo = (uint32_t)p0_64, otf_hi = (uint32_t)(p0_64 >> 32);
                const uint2* dp_lp = din_lo + (size_t)((warp_id << 5) | x_lo) * 8u + g;
                uint2 dlo = ld_dp_na_el_u64(dp_lp, pol_el); dp_lp += 1024u * 8u;
                uint32_t b01_0, b23_0, b01_1, b23_1, b01_2, b23_2;
                uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u;
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t lx = dlo.x, ly = dlo.y;
                    dlo = ld_dp_na_el_u64(dp_lp, pol_el); dp_lp += 1024u * 8u;
                    uint32_t c0, c1;
                    c0 = __byte_perm(lx, 0u, 0x4040u)*16u + BH2_5F; c1 = __byte_perm(lx, 0u, 0x4141u)*16u + BH2_5F; mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                    c0 = __byte_perm(lx, 0u, 0x4242u)*16u + BH2_5F; c1 = __byte_perm(lx, 0u, 0x4343u)*16u + BH2_5F; mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                    c0 = __byte_perm(ly, 0u, 0x4040u)*16u + BH2_5F; c1 = __byte_perm(ly, 0u, 0x4141u)*16u + BH2_5F; mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                }
                #pragma unroll 1
                for (uint32_t ks = 0x00010001u; ks < 0x001F001Fu; ks += 0x00010001u) {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t lx = dlo.x, ly = dlo.y;
                    dlo = ld_dp_na_el_u64(dp_lp, pol_el); dp_lp += 1024u * 8u;
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(lx, 0u, 0x4040u)*16u + BH2_5F; c1 = __byte_perm(lx, 0u, 0x4141u)*16u + BH2_5F; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                    c0 = __byte_perm(lx, 0u, 0x4242u)*16u + BH2_5F; c1 = __byte_perm(lx, 0u, 0x4343u)*16u + BH2_5F; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                    c0 = __byte_perm(ly, 0u, 0x4040u)*16u + BH2_5F; c1 = __byte_perm(ly, 0u, 0x4141u)*16u + BH2_5F; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                }
                {
                    uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                    uint32_t d0, d1, c0, c1;
                    c0 = __byte_perm(dlo.x, 0u, 0x4040u)*16u + BH2_5F; c1 = __byte_perm(dlo.x, 0u, 0x4141u)*16u + BH2_5F; mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x001F001Fu); h2_argmin_update(d1, b23_0, k23_0, 0x001F001Fu);
                    c0 = __byte_perm(dlo.x, 0u, 0x4242u)*16u + BH2_5F; c1 = __byte_perm(dlo.x, 0u, 0x4343u)*16u + BH2_5F; mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x001F001Fu); h2_argmin_update(d1, b23_1, k23_1, 0x001F001Fu);
                    c0 = __byte_perm(dlo.y, 0u, 0x4040u)*16u + BH2_5F; c1 = __byte_perm(dlo.y, 0u, 0x4141u)*16u + BH2_5F; mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x001F001Fu); h2_argmin_update(d1, b23_2, k23_2, 0x001F001Fu);
                }
                const uint32_t mb = (warp_id << 5) | (sub << 3);
                s_lo[swiz_col(mb + n0, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                s_hi[swiz_col(mb + n0, g)] = __byte_perm(b01_2, b23_2, 0x5410);
                s_lo[swiz_col(mb + n1, g)] = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                s_hi[swiz_col(mb + n1, g)] = __byte_perm(b01_2, b23_2, 0x7632);
                if (bp0_w != nullptr) {
                    flush_bp_v13_pack40_n8_b5_cs(bp0_w, db0 >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
                    flush_bp_v13_pack20_n8_b5_ef(bp0_w + 655360u, db0 >> 3, k01_2, k23_2, g, t_in, lane_id, pol_ef);
                }
            }
        }
        if (tid < 48u) s_mq_tmp[tid] = 255u;
        __syncthreads();
        // st == 1 (constant +2048/+1024 B SMEM ptrs, peeled -> 0 IMAD, 0 BRA.DIV!)
        {
            const uint2 af0 = g_a_cta[w_l * 192u + 96u + lane_id];
            const uint2 af1 = g_a_cta[w_l * 192u + 128u + lane_id];
            const uint2 af2 = g_a_cta[w_l * 192u + 160u + lane_id];
            uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                const uint32_t db0   = (x_lo << 10) | (warp_id << 5) | (sub << 3);
                const uint64_t p0_64 = (uint64_t)((db0 | g) << 12) * (uint64_t)M_OTF;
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
                st_dp_na_el_u64(&dout_lo[(size_t)(db0 + n0) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0x, r0y), h2pair_to_e2m6<5>(h0z, 0u)), pol_el);
                st_dp_na_el_u64(&dout_lo[(size_t)(db0 + n1) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1x, r1y), h2pair_to_e2m6<5>(h1z, 0u)), pol_el);
                mh0 = h2_min(mh0, h2_min(r0x, r1x)); mh1 = h2_min(mh1, h2_min(r0y, r1y)); mh2 = h2_min(mh2, h2_min(h0z, h1z));
                if (bp1_w != nullptr) {
                    flush_bp_v13_pack40_n8_b5_cs(bp1_w, db0 >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
                    flush_bp_v13_pack20_n8_b5_ef(bp1_w + 655360u, db0 >> 3, k01_2, k23_2, g, t_in, lane_id, pol_ef);
                }
            }
            mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
            mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
            mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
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

// ============================================================================
// V16 Isolated __noinline__ B=3 & B=4 Zero-LUT 1-POPC OTF HMMA.1688 Forward DP
//   Kills ALL 17 rematerialized OTF insns/iter in B=4 Fwd + 14/16 spills + BRA.DIV!
// ============================================================================
__device__ __noinline__ void v16_b3_hmma_fwd_2s(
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
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t n0       = t_in << 1;
    const uint32_t n1       = n0 | 1u;
    const uint32_t s_c7_off = (uint32_t)__cvta_generic_to_shared(s_c7);
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    const uint32_t D_LO_OTF = (t_in < 2u) ? 0x20000000u : 0x20000000u;
    const uint32_t D_HI_OTF = (t_in < 2u) ? 0x026EABD8u : 0x1F1B36ABu;
    const uint32_t is_t0 = (t_in == 0u), is_t1 = (t_in == 1u), is_t2 = (t_in == 2u), is_t3 = (t_in == 3u);

    const uint32_t x_sub      = warp_id >> 3;
    const uint32_t w_idx      = warp_id & 7u;
    const uint32_t sub_bar    = x_sub + 1u;
    const uint32_t sub_cta_id = x_sub * gridDim.x + blockIdx.x;
    const uint32_t sub_stride = gridDim.x << 2;
    uint4* const   s_mid_sub  = s_dyn_smem + (size_t)x_sub * 512u;
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid_sub[swiz_col(w_idx, g)]);
    const uint32_t bp_off     = (t_in << 3) | g;
    uint8_t* const sp0_0 = s_bp_sp[0][0], *const sp0_1 = s_bp_sp[0][1];
    uint8_t* const sp1_0 = s_bp_sp[1][0], *const sp1_1 = s_bp_sp[1][1];
    const uint32_t pk1 = s_bp_pack[1], bt1 = s_bp_bt[1];
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr size_t   DP_STEP = (size_t)(1u << 14) * 8u;
    constexpr uint32_t BH2_3   = v13_e2m6_bias_h2<3>();

    #pragma unroll 1
    for (uint32_t x_lo = sub_cta_id; x_lo < 2048u; x_lo += sub_stride) {
        // st == 0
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
            s_mid_sub[swiz_col(m_b + n0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            s_mid_sub[swiz_col(m_b + n1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            if (sp0_0 != nullptr) {
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_0) + bp_off, d_base >> 3, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                if (sp0_1 != nullptr) {
                    if (pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp0_1) + bp_off, d_base >> 3, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
                    else     flush_bp_v13_planar_tail_n8<3>(sp0_1, bt1, d_base >> 3, k01_2, k23_2, k01_3, k23_3, g, t_in, pol_ef);
                }
            }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(sub_bar) : "memory");
        // st == 1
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
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t c0, c1, dpw = dp.w;
                c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                c0 = __byte_perm(dpw, dpw, 0x1010); c1 = __byte_perm(dpw, dpw, 0x3232); mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x00070007u; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, dpw = dp.w;
                c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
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
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
            mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            st_dp_na_el_u64(&dp_out[(size_t)(d_base + n0) * 8u + g], h2u4_to_e2m6<3>(h0), pol_el);
            st_dp_na_el_u64(&dp_out[(size_t)(d_base + n1) * 8u + g], h2u4_to_e2m6<3>(h1), pol_el);
            if (sp1_0 != nullptr) {
                flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_0) + bp_off, d_base >> 3, k01_0, k23_0, k01_1, k23_1, t_in, pol_ef);
                if (sp1_1 != nullptr) {
                    if (pk1) flush_bp_v13_pack24_fast(reinterpret_cast<uint32_t*>(sp1_1) + bp_off, d_base >> 3, k01_2, k23_2, k01_3, k23_3, t_in, pol_ef);
                    else     flush_bp_v13_planar_tail_n8<3>(sp1_1, bt1, d_base >> 3, k01_2, k23_2, k01_3, k23_3, g, t_in, pol_ef);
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
        const uint2 em = h2u4_to_e2m6<3>(make_uint4(mh0, mh1, mh2, mh3));
        atomicMin(&s_lm_mq[g      ],  em.x        & 0xFFu); atomicMin(&s_lm_mq[g +  8u], (em.x >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 16u], (em.x >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 24u], (em.x >> 24) & 0xFFu);
        atomicMin(&s_lm_mq[g + 32u],  em.y        & 0xFFu); atomicMin(&s_lm_mq[g + 40u], (em.y >>  8) & 0xFFu);
        atomicMin(&s_lm_mq[g + 48u], (em.y >> 16) & 0xFFu); atomicMin(&s_lm_mq[g + 56u], (em.y >> 24) & 0xFFu);
    }
}

__device__ __noinline__ void v16_b4_hmma_fwd_2s(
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
    const uint32_t warp_id  = tid >> 5;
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

    const uint32_t w_e  = warp_id >> 1;
    const uint32_t hn_e = warp_id & 1u;
    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[(w_e << 3) | (g ^ (w_e & 7u))]);
    const uint32_t total_items = W_loc * 256u;
    uint32_t cur_w = 0u;
    uint32_t mh0 = 0x7BFF7BFFu, mh1 = 0x7BFF7BFFu, mh2 = 0x7BFF7BFFu, mh3 = 0x7BFF7BFFu;
    constexpr size_t   DP_STEP = (size_t)(1u << 12) * 8u;
    constexpr uint32_t BH2_4   = v13_e2m6_bias_h2<4>();

    auto flush_mq_w = [&](uint32_t wl) {
        mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
        mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
        mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
        mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 1)); mh3 = h2_min(mh3, __shfl_xor_sync(0xFFFFFFFFu, mh3, 2));
        if (t_in == 0u) {
            const uint2 em = h2u4_to_e2m6<4>(make_uint4(mh0, mh1, mh2, mh3));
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

        // st == 0 (peeled a=0 & a=15 -> 0 remat, 0 spills!)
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
            s_mid[swiz_col(mb + n0, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            s_mid[swiz_col(mb + n1, g)] = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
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
        // st == 1 (peeled a=0 & a=15, constant +2048 B sdp_off!)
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
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t c0, c1, dpw = dp.w;
                c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(b01_0, b23_0, af0.x, af0.y, b0, c0, c1);
                c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(b01_1, b23_1, af1.x, af1.y, b0, c0, c1);
                c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 2048u;
                mma_m16n8k8_f16_f16(b01_2, b23_2, af2.x, af2.y, b0, c0, c1);
                c0 = __byte_perm(dpw, dpw, 0x1010); c1 = __byte_perm(dpw, dpw, 0x3232); mma_m16n8k8_f16_f16(b01_3, b23_3, af3.x, af3.y, b0, c0, c1);
            }
            #pragma unroll 1
            for (uint32_t ks = 0x00010001u; ks < 0x000F000Fu; ks += 0x00010001u) {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1, dpw = dp.w;
                c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 2048u;
                mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                c0 = __byte_perm(dpw, dpw, 0x1010); c1 = __byte_perm(dpw, dpw, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, ks); h2_argmin_update(d1, b23_3, k23_3, ks);
            }
            {
                uint32_t b0 = otf_1popc_next(otf_lo, otf_hi, D_LO_OTF, D_HI_OTF, MASK_OTF, s_c7_off, is_t3, is_t0, is_t1, is_t2);
                uint32_t d0, d1, c0, c1;
                c0 = __byte_perm(dp.x, dp.x, 0x1010); c1 = __byte_perm(dp.x, dp.x, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1); h2_argmin_update(d0, b01_0, k01_0, 0x000F000Fu); h2_argmin_update(d1, b23_0, k23_0, 0x000F000Fu);
                c0 = __byte_perm(dp.y, dp.y, 0x1010); c1 = __byte_perm(dp.y, dp.y, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1); h2_argmin_update(d0, b01_1, k01_1, 0x000F000Fu); h2_argmin_update(d1, b23_1, k23_1, 0x000F000Fu);
                c0 = __byte_perm(dp.z, dp.z, 0x1010); c1 = __byte_perm(dp.z, dp.z, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1); h2_argmin_update(d0, b01_2, k01_2, 0x000F000Fu); h2_argmin_update(d1, b23_2, k23_2, 0x000F000Fu);
                c0 = __byte_perm(dp.w, dp.w, 0x1010); c1 = __byte_perm(dp.w, dp.w, 0x3232); mma_m16n8k8_f16_f16(d0, d1, af3.x, af3.y, b0, c0, c1); h2_argmin_update(d0, b01_3, k01_3, 0x000F000Fu); h2_argmin_update(d1, b23_3, k23_3, 0x000F000Fu);
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410), __byte_perm(b01_2, b23_2, 0x5410), __byte_perm(b01_3, b23_3, 0x5410));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632), __byte_perm(b01_2, b23_2, 0x7632), __byte_perm(b01_3, b23_3, 0x7632));
            mh0 = h2_min(mh0, h2_min(h0.x, h1.x)); mh1 = h2_min(mh1, h2_min(h0.y, h1.y));
            mh2 = h2_min(mh2, h2_min(h0.z, h1.z)); mh3 = h2_min(mh3, h2_min(h0.w, h1.w));
            st_dp_na_el_u64(&dout_w[(size_t)(db + n0) * 8u + g], h2u4_to_e2m6<4>(h0), pol_el);
            st_dp_na_el_u64(&dout_w[(size_t)(db + n1) * 8u + g], h2u4_to_e2m6<4>(h1), pol_el);
            uint8_t* sp0 = s_bp_sp[1][sl0];
            if (sp0 != nullptr) {
                if (s_bp_pack[sl0]) flush_bp_v13_pack32_n8_b4_cs(sp0, db >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
                else                flush_bp_v13_planar_tail_n8<4>(sp0, s_bp_bt[sl0], db >> 3, k01_0, k23_0, k01_1, k23_1, g, t_in, pol_ef);
            }
            uint8_t* sp1 = s_bp_sp[1][sl0 | 1u];
            if (sp1 != nullptr) {
                if (s_bp_pack[sl0 | 1u]) flush_bp_v13_pack32_n8_b4_cs(sp1, db >> 3, k01_2, k23_2, k01_3, k23_3, lane_id, pol_ef);
                else                     flush_bp_v13_planar_tail_n8<4>(sp1, s_bp_bt[sl0 | 1u], db >> 3, k01_2, k23_2, k01_3, k23_3, g, t_in, pol_ef);
            }
        }
        __syncthreads();
    }
    flush_mq_w(cur_w);
}

#include "v16_1b_parts.cuh"
#include "v16_2_parts.cuh"
#include "v18_qmma_trackA.cuh"
#include "w11_blackwell_mma.cuh"
#include "wave10_gss_phbc_parts.cuh"
#include "w11_gss_phb_turbo.cuh"
#include "w12_l2_b5tails.cuh"
#include "w13_pha_turbo.cuh"

// ============================================================================
// Forward DP Kernel: k_pair_fwd_g_w<B, G, S, QUAD, LDGSTS, K_STATES, NT>
// Exact mangled symbol & FwdArgs (80 B) ABI match to exlr8enc 0.1.24/25/26.
// ============================================================================

template <int B, int G, int S, bool QUAD, bool LDGSTS, int K_STATES, int NT>
__global__ __launch_bounds__(1024, 1)
void k_pair_fwd_g_w(FwdArgs args)
{
    static_assert(QUAD && LDGSTS && K_STATES == 4, "q7x hot-swap instantiation");
    static_assert(B == 3 || B == 4 || B == 5, "B must be 3, 4, or 5");
    static_assert(S >= 1 && S <= 16, "S out of range");

    if (args.n_tiles <= 0) return;

    ensure_q7x_lut_ready();
    if constexpr ((B == 3 && V18_QMMA_B3 && !W11_MMA_B3) || (B == 4 && V18_QMMA_B4 && !W11_MMA_B4) || (B == 5 && V18_QMMA_B5 && !W11_MMA_B5)) {
        v18_init_e4_luts();
    }

    constexpr uint32_t Ws           = 20u - (uint32_t)B;
    constexpr uint32_t N_STATES     = 1u << Ws;
    constexpr int      MAX_W_INIT   = (B == 3) ? 1 : ((B == 4) ? 3 : 1);
    constexpr uint32_t HMAX2        = 0x7BFF7BFFu;
    constexpr uint32_t HSENT        = 0x7800u;
    constexpr int      T_CONE_START = (B == 3) ? 6 : ((B == 4) ? 4 : 3);
    constexpr int      WAVA_T       = v13_wava_steps<B>();
    constexpr int      WAVA_FB_OFF  = v13_wava_fb_offset<B>();
    constexpr int      PHASEC_LEN   = v13_bridge_len<B>();
    // Per-bank size in uint2 (half of 16 MiB = 8 MiB = 1,048,576 uint2!):
    //   B=3 M32: 1 * 131072 * 8 u2 = 8 MiB/bank (M16: 4 MiB/bank)
    //   B=4 M32: 2 *  65536 * 8 u2 = 8 MiB/bank (M16 W<=3: 6 MiB/bank)
    //   B=5 M64: 1 *  32768 * 8 u4 = 4 MiB/bank (M32/M16: 2 MiB/bank)
    constexpr size_t   HALF_DP_U2   = V15_BANK_U2; // exact 9.0 MiB/bank (3 banks in 27 MiB g_dp_buf)!

    const uint32_t tid          = threadIdx.x;
    const uint32_t warp_id      = tid >> 5;
    const uint32_t lane_id      = tid & 31u;
    const uint32_t g            = lane_id >> 2;
    const uint32_t t_in         = lane_id & 3u;
    const uint32_t n0           = t_in << 1;
    const uint32_t n1           = n0 + 1u;
    const uint32_t orig_n_tiles = (uint32_t)args.n_tiles;
    const bool     load_b       = (t_in < 3u);
    const uint32_t perm_sel     = (t_in == 0u) ? 0x4440u : ((t_in == 1u) ? 0x4441u : 0x4442u);

    // ------------------------------------------------------------------------
    // Fast Path 1: Pass 1 (mode==1, bp_t0==32, t=0..64, n_tiles<=256) -> 0 DP!
    // ------------------------------------------------------------------------
    if (args.mode == 1 && args.t_start == 0 && args.t_end == 64 &&
        args.bp_t0 == 32 && args.n_tiles <= WAVA_MAX_TILES)
    {
        const uint32_t gtid = blockIdx.x * blockDim.x + tid;
        if (gtid < orig_n_tiles && args.best != nullptr) {
            args.best[gtid] = ((uint64_t)0x3F800000ull << 32);
        }
        if (blockIdx.x == 0u && tid == 0u) {
            const uintptr_t kx = (uintptr_t)args.X;
            for (int si = 0; si < WAVA_CACHE_SLOTS; ++si) {
                if (ld_cg_u64_s(reinterpret_cast<const uint64_t*>(&g_wava_cache[si].key_X)) == (uint64_t)kx &&
                    ld_cg_i32(&g_wava_cache[si].key_B) == B) {
                    st_release_gpu_u32(&g_wava_cache[si].state, 0u);
                }
            }
        }
        return;
    }

    extern __shared__ uint2 s_dyn_smem[]; // B=3: 80 KiB, B=4: 64 KiB, B=5: 96 KiB in the V22 build
    __shared__ uint32_t     s_b0_k8[4][64];
    __shared__ uint32_t     s_c7[8]; // 32 B: 0-bank-conflict 1-POPC OTF table!
    __shared__ uint32_t     s_n2_e4[(B == 5 && W11_MMA_B5) ? 8 : 40]; // 160 B: V14/V18/W11 SMEM table
    __shared__ uint32_t     s_w11_sh_b4[(B == 4 && W11_MMA_B4) ? 128 : 1]; // 512 B B=4 W11 shifts
    __shared__ uint32_t     s_b5_tiles[(B == 5) ? 6 : 1][32]; // 768 B (B=5) for 0-spill V14 B-frags!
    // Static A-frag staging (B=5 moved to per-CTA g_a_b5[blockIdx.x] to free 4 KiB static SMEM for 96 KiB s_mid!)
    __shared__ uint2        s_a_flat[(B == 5) ? 1 : ((B == 3) ? 256 : 512)];
    __shared__ uint32_t     s_lm_mq[(B == 5) ? 1 : 128]; // Per-CTA E2M6 min_q reduction (512 B B=3,4; B=5 writes g_e2m6_mq directly -> keeps static SMEM < 3 KiB for 96 KiB dynamic!)
    __shared__ uint8_t*     s_bp_sp[2][4];               // Hoisted per-sweep BP step pointers (kills IMAD.WIDE in item loop!)
    __shared__ uint32_t     s_bp_bt[4];
    __shared__ uint8_t      s_bp_pack[4];
    __shared__ int32_t      s_init_p[MAX_W_INIT][32];
    __shared__ int32_t      s_end_p[MAX_W_INIT][32];
    __shared__ uint32_t     s_barrier_exp;
    __shared__ volatile uint32_t s_tile_base;
    __shared__ volatile int      s_W_wave;
    __shared__ volatile int      s_wave_M;      // 16, 32, 48, 64, 128, or 144
    __shared__ volatile int      s_wave_dp_mode; // 0=u2 M32, 1=u1 M16, 2=u4 M64, 3=u2 E2M6 M64, 4=B5 M48
    __shared__ float        s_mc[32];
    __shared__ uint32_t     s_ms[32];
    __shared__ uint32_t     s_action;       // 1 = run_wava / gss_fast, 2 = run_normal_v10
    __shared__ int32_t      s_hit_slot;
    __shared__ uint32_t     s_hit_ok;
    __shared__ uint32_t     s_n_unclosed;
    __shared__ volatile int32_t  s_active_slot_idx;
    // Per-phase parameters in SMEM (volatile prevents ptxas hoisting across hot HMMA loops -> 0 spills!)
    __shared__ const float4*  volatile s_cur_X;
    __shared__ const int32_t* volatile s_cur_init_p;
    __shared__ const int32_t* volatile s_cur_end_p;
    __shared__ volatile uint32_t       s_cur_n_tiles;
    __shared__ volatile int32_t        s_cur_mode;
    __shared__ volatile int32_t        s_cur_offset;
    __shared__ volatile int32_t        s_cur_bp_t0;
    __shared__ volatile int32_t        s_cur_t_start;
    __shared__ volatile int32_t        s_cur_t_end;
    __shared__ volatile int32_t        s_cur_t_lim;
    __shared__ volatile uint32_t       s_dp_bank;
    __shared__ volatile uint32_t       s_cur_alloc_steps;
    __shared__ volatile uint32_t       s_cur_min_pack_bt;
    __shared__ volatile uint32_t       s_cur_use_cone;
    __shared__ volatile uint32_t       s_cur_is_wava;
    __shared__ volatile uint32_t       s_cur_is_gss;
    __shared__ volatile uint32_t       s_cur_b4_m16;
    __shared__ volatile uint32_t       s_mq_final;
    __shared__ volatile uint32_t       s_wave_is_biwava;
#if V13_ENABLE_CONE
    __shared__ uint32_t s_cone_aux[(B == 4) ? 1088 : 1]; // 4352 B >= 64*33*2=4224 B!
    __shared__ uint32_t s_bp_stage[(B == 3) ? 64 : 1];   // 256 B for B=3 t=5 coalesced 1-bit BP!
#endif
    const uint64_t pol_el = v13_l2_policy_evict_last();
    const uint64_t pol_ef = v13_l2_policy_evict_first();
    const bool is_gss_req = (args.mode == 2 && args.offset == 0 &&
                             args.t_start == 0 && args.t_end == 64 &&
                             args.bp_t0 == 0 && args.n_tiles <= WAVA_MAX_TILES &&
                             args.X != nullptr && ((uintptr_t)args.cb == 1ULL));

    // ------------------------------------------------------------------------
    // Fast Path 2: Cache Lookup on mode==2 (Pass 2 & Refine 1/2/3!)
    // ------------------------------------------------------------------------
    if (tid == 0u) {
        s_barrier_exp = 0u;
        s_hit_slot    = -1;
        s_hit_ok      = 1u;
        if (!is_gss_req && args.mode == 2 &&
#if W13_FP2_OFFSET_ONLY
            args.offset != 0 &&
#endif
            args.t_start == 0 && args.t_end == 64 &&
            args.bp_t0 == 0 && args.n_tiles <= WAVA_MAX_TILES && args.X != nullptr)
        {
#if W13_BACK_OPT
            s_hit_slot = w13_find_wava_slot_fast<B, false>(args.X, args.bp, args.n_tiles);
#else
            const uintptr_t kx = (uintptr_t)args.X;
            for (int si = 0; si < WAVA_CACHE_SLOTS; ++si) {
                if (ld_acquire_gpu_u32(&g_wava_cache[si].state) == 2u &&
                    ld_cg_u64_s(reinterpret_cast<const uint64_t*>(&g_wava_cache[si].key_X)) == (uint64_t)kx &&
                    ld_cg_i32(&g_wava_cache[si].key_n_tiles) == args.n_tiles &&
                    ld_cg_i32(&g_wava_cache[si].key_B) == B)
                {
                    s_hit_slot = si;
                    break;
                }
            }
#endif
        }
    }
    __syncthreads();

    if (s_hit_slot >= 0) {
        const WavaCacheSlot* sl = &g_wava_cache[s_hit_slot];
        const int off_q = args.offset & 63;
        #pragma unroll 1
        for (uint32_t ti = warp_id; ti < orig_n_tiles; ti += 32u) {
            const uint32_t h = v13_tile_x_hash_warp(args.X, ti, lane_id);
            if (lane_id == 0u) {
                if (h != ld_cg_u32(&sl->x_hash[ti]) || ld_cg_u8(&sl->closed[ti]) == 0u) {
                    s_hit_ok = 0u;
                } else if (args.offset != 0 && args.init_p != nullptr) {
                    const int32_t exp_st = (int32_t)((uint32_t)ld_cg_i32(&sl->edges[ti][off_q]) >> B);
                    if (ld_cg_i32(&args.init_p[ti]) != exp_st) {
                        s_hit_ok = 0u;
                    }
                }
            }
        }
        __syncthreads();
        if (s_hit_ok != 0u) {
#ifdef V13_INSTRUMENT
            if (blockIdx.x == 0u && tid == 0u) g_v13_inst[B - 3][2]++;
#endif
            return;
        }
    }

    // Preserve Fix #4: All 48 CTAs missed Fast Path 2 -> sync BEFORE CTA 0 mutates g_wava_cache!
    // Under W13_FP2_OFFSET_ONLY, offset==0 never reads g_wava_cache above -> barrier skipped cleanly!
#if W13_FP2_OFFSET_ONLY
    if (args.offset != 0)
#endif
    grid_barrier_v13(args.barrier, s_barrier_exp);

    if (tid == 0u) {
        const bool do_wava = (args.mode == 2 && args.offset == 0 &&
                              args.t_start == 0 && args.t_end == 64 &&
                              args.bp_t0 == 0 && args.n_tiles <= WAVA_MAX_TILES &&
                              args.X != nullptr);
        if (do_wava) {
            s_action = 1u;
            if (blockIdx.x == 0u) {
                const uintptr_t kx = (uintptr_t)args.X;
                int pick = -1;
                for (int si = 0; si < WAVA_CACHE_SLOTS; ++si) {
                    if (ld_cg_u64_s(reinterpret_cast<const uint64_t*>(&g_wava_cache[si].key_X)) == (uint64_t)kx &&
                        ld_cg_i32(&g_wava_cache[si].key_B) == B) { pick = si; break; }
                }
                if (pick < 0) {
                    for (int si = 0; si < WAVA_CACHE_SLOTS; ++si) {
                        if (ld_acquire_gpu_u32(&g_wava_cache[si].state) == 0u) { pick = si; break; }
                    }
                }
                if (pick < 0) {
                    const uint32_t cur = ld_cg_u32(&g_wava_rr_cursor);
                    pick = (int)(cur & (uint32_t)(WAVA_CACHE_SLOTS - 1));
                    st_cg_u32(&g_wava_rr_cursor, (cur + 1u) & (uint32_t)(WAVA_CACHE_SLOTS - 1));
                }
                WavaCacheSlot* sl = &g_wava_cache[pick];
                st_release_gpu_u32(&sl->state, 0u);
                st_cg_u64_s(reinterpret_cast<uint64_t*>(&sl->key_X),  (uint64_t)kx);
                st_cg_u64_s(reinterpret_cast<uint64_t*>(&sl->key_bp), (uint64_t)(uintptr_t)args.bp);
                st_cg_i32(&sl->key_n_tiles, args.n_tiles);
                st_cg_i32(&sl->key_B,       B);
                st_release_gpu_u32(&g_wava_active_slot, (uint32_t)pick);
                v18_phasec_zero_cnt();
            }
        } else {
            s_action = 2u;
            if (blockIdx.x == 0u && args.X != nullptr) {
                const uintptr_t kx = (uintptr_t)args.X;
                for (int si = 0; si < WAVA_CACHE_SLOTS; ++si) {
                    if (ld_cg_u64_s(reinterpret_cast<const uint64_t*>(&g_wava_cache[si].key_X)) == (uint64_t)kx &&
                        ld_cg_i32(&g_wava_cache[si].key_B) == B) {
                        st_release_gpu_u32(&g_wava_cache[si].state, 0u);
                    }
                }
            }
        }
    }

    if (tid < 256u) {
        const uint32_t row = tid >> 6;
        const uint32_t idx = tid & 63u;
        if (row < 2u) {
            const int clo = (int)(idx & 7u) - 3;
            const int chi = (int)((idx >> 3) & 7u) - 3;
            s_b0_k8[row][idx] = pack_h2(__float2half_rn((float)clo), __float2half_rn((float)chi));
        } else if (row == 2u) {
            s_b0_k8[row][idx] = pack_h2(__float2half_rn((float)idx), __float2half_rn(1.0f));
        } else {
            s_b0_k8[row][idx] = 0u;
        }
    }
    if (tid < 8u) {
        const int c = (int)tid - 3;
        s_c7[tid] = (tid < 7u) ? pack_h2(__float2half_rn((float)c), __float2half_rn((float)(c * c))) : 0u;
    }
    if constexpr ((B == 3 && W11_MMA_B3) || (B == 4 && W11_MMA_B4) || (B == 5 && W11_MMA_B5)) {
        w11_init_smem_b0_table(s_n2_e4, tid);
    } else if constexpr ((B == 3 && V18_QMMA_B3) || (B == 4 && V18_QMMA_B4)) {
        v18_init_smem_n2_table(s_n2_e4, tid);
    } else {
    if (tid < 40u) {
        const float fn = (float)((tid <= 36u) ? tid : 0u);
        const uint32_t h0 = (uint32_t)__half_as_ushort(__float2half_rn(fn));
        const uint16_t e0 = (uint16_t)v14_cvt_f16x2_e4m3x2(h0);
        const float n2h = __half2float(__ushort_as_half((uint16_t)(v14_cvt_e4m3x2_f16x2(e0) & 0xFFFFu)));
        const float n2l = fn - n2h;
        const uint32_t hl = (uint32_t)__half_as_ushort(__float2half_rn(n2l));
        const uint16_t el = (uint16_t)v14_cvt_f16x2_e4m3x2(hl);
        s_n2_e4[tid] = (uint32_t)(e0 & 0xFFu) | (((uint32_t)(el & 0xFFu)) << 8) | (0x38u << 16) | (0x20u << 24);
    }
    }
    __syncthreads();

    if (s_action == 1u) {
        grid_barrier_v13(args.barrier, s_barrier_exp);
        if (tid == 0u) {
            s_active_slot_idx = (int32_t)ld_acquire_gpu_u32(&g_wava_active_slot);
        }
        __syncthreads();
        WavaCacheSlot* sl_init = &g_wava_cache[s_active_slot_idx];
        const uint32_t gw = (blockIdx.x * 32u) + warp_id;
        const uint32_t tw = gridDim.x * 32u;
        #pragma unroll 1
        for (uint32_t ti = gw; ti < orig_n_tiles; ti += tw) {
            const uint32_t h   = v13_tile_x_hash_warp(args.X, ti, lane_id);
            const uint8_t  cut = v15_tile_peak_cut_warp(args.X, ti, lane_id);
            if (lane_id == 0u) {
                st_cg_u32(&sl_init->x_hash[ti],    h);
                st_cg_f32(&sl_init->best_cost[ti], 1e30f);
                st_cg_u8(&sl_init->closed[ti],     0u);
                st_cg_u8(&sl_init->tile_cut[ti],   cut);
                st_cg_u8(&sl_init->pin_shift[ti],  0u);
                st_cg_i32(&sl_init->pin_st[ti],    0);
            }
        }
    }

    const uint32_t s_b0_off = (uint32_t)__cvta_generic_to_shared(&s_b0_k8[t_in][0]);
    auto bank_ptr = [&](uint32_t bk) -> uint2* {
        return g_dp_buf + (size_t)bk * V15_BANK_U2;
    };

#ifdef V13_INSTRUMENT
    uint64_t inst_t0 = 0, inst_t1 = 0, inst_t2 = 0;
#endif
    // ------------------------------------------------------------------------
    // Unified 2-Phase Execution Loop:
    //   run_phase == 0: Phase A+B (WAVA-84/84/90) OR Normal V10 fallback
    //   run_phase == 1: Phase C (Compacted 1-Pinned-Pass Zero-Scatter Cones)
    // ------------------------------------------------------------------------
    if (s_action == 1u && is_gss_req && w11_gss_fast_enabled<B>()) {
        if (tid == 0u) s_cur_is_gss = 1u;
        __syncthreads();
        w11_gss_fast_driver<B>(
            reinterpret_cast<const float4*>(args.X),
            args.bp,
            s_dyn_smem,
            s_c7,
            &g_wava_cache[s_active_slot_idx],
            args.barrier,
            s_barrier_exp,
            orig_n_tiles);
    } else
    #pragma unroll 1
    for (int run_phase = 0; run_phase < 2; ++run_phase) {
        if (run_phase == 0) {
#ifdef V13_INSTRUMENT
            if (blockIdx.x == 0u && tid == 0u) inst_t0 = v13_ns();
#endif
            if (tid == 0u) {
                s_cur_X = reinterpret_cast<const float4*>(args.X);
                if (s_action == 1u) {
                    const bool     gss_bi   = v16_gss_biwava_enabled<B>() && is_gss_req && v15_biwava_enabled<B>();
                    const bool     gss_open = gss_bi || ((V14_GSS_OPEN != 0) && is_gss_req);
                    const bool     b4_m16   = (B == 4) && !(gss_bi && orig_n_tiles == 32u) && v13_use_b4_m16(orig_n_tiles);
                    const int      t_end_w  = gss_open ? V13_GSS_T : WAVA_T;
                    const int      bp_t0_w  = gss_open ? (V13_GSS_T - 64) : v13_wava_bp_t0<B>();
                    const int      bp_span  = t_end_w - bp_t0_w;
                    const bool     b5_m16   = (B == 5) && (orig_n_tiles >= 17u && orig_n_tiles <= 48u);
                    s_cur_init_p      = nullptr;
                    s_cur_end_p       = nullptr;
                    s_cur_n_tiles     = orig_n_tiles;
                    s_cur_mode        = 0;
                    s_cur_offset      = 0;
                    s_cur_bp_t0       = bp_t0_w;
                    s_cur_t_start     = 0;
                    s_cur_t_end       = t_end_w;
                    s_cur_alloc_steps = 64u;
                    s_cur_min_pack_bt = b4_m16 ? v13_min_pack16_b4(bp_span)
                                      : (b5_m16 ? v13_min_pack16_b5(bp_span) : v13_min_pack32<B>(bp_span));
                    s_cur_use_cone    = 0u;
                    s_cur_is_wava     = 1u;
                    s_cur_is_gss      = gss_open ? 1u : 0u;
                    s_cur_b4_m16      = b4_m16 ? 1u : 0u;
                } else {
                    const bool b4_m16 = (B == 4) && v13_use_b4_m16(orig_n_tiles);
                    s_cur_init_p      = args.init_p;
                    s_cur_end_p       = nullptr;
                    s_cur_n_tiles     = orig_n_tiles;
                    s_cur_mode        = args.mode;
                    s_cur_offset      = args.offset;
                    s_cur_bp_t0       = args.bp_t0;
                    s_cur_t_start     = args.t_start;
                    s_cur_t_end       = args.t_end;
                    s_cur_alloc_steps = (uint32_t)(64 - args.bp_t0);
                    s_cur_min_pack_bt = b4_m16 ? 8u : v13_min_pack32<B>(64);
                    s_cur_is_wava     = 0u;
                    s_cur_is_gss      = 0u;
                    s_cur_b4_m16      = b4_m16 ? 1u : 0u;
                    uint32_t cone_ok  = 0u;
#if V13_ENABLE_CONE
                    if (args.mode == 2 && args.t_start == 0 && args.t_end == 64 &&
                        args.bp_t0 == 0 && args.init_p != nullptr)
                    {
                        cone_ok = 1u;
                        for (uint32_t ti = 0u; ti < orig_n_tiles; ++ti) {
                            const int32_t ip = ld_cg_i32(&args.init_p[ti]);
                            if (ip < 0 || ip >= (int32_t)N_STATES) { cone_ok = 0u; break; }
                        }
                    }
#endif
                    s_cur_use_cone = cone_ok;
                }
                s_tile_base = 0u;
            }
            __syncthreads();
        } else {
            if (s_action != 1u || (s_cur_is_gss != 0u && (V16_GSS_PHASEC == 0))) break;
#if V18_PHASEC_FAST_EXIT
            if (ld_acquire_gpu_u32(&g_wava_unclosed_cnt) == 0u) {
#ifdef V13_INSTRUMENT
                if (blockIdx.x == 0u && tid == 0u) {
                    inst_t1 = v13_ns();
                    g_v13_inst[B - 3][0]++;
                    g_v13_inst[B - 3][3] += orig_n_tiles;
                    g_v13_inst[B - 3][11] = orig_n_tiles;
                }
#endif
                break;
            }
            if (blockIdx.x == 0u && tid == 0u) {
                WavaCacheSlot* sl = &g_wava_cache[s_active_slot_idx];
                uint32_t nu = 0u;
                for (uint32_t ti = 0u; ti < orig_n_tiles; ++ti) {
                    if (ld_cg_u8(&sl->closed[ti]) == 0u) {
                        st_cg_u16(&g_wava_unclosed_idx[nu++], (uint16_t)ti);
                    }
                }
                st_release_gpu_u32(&g_wava_unclosed_cnt, nu);
            }
            grid_barrier_v13(args.barrier, s_barrier_exp);
#else
            grid_barrier_v13(args.barrier, s_barrier_exp);
            if (blockIdx.x == 0u && tid == 0u) {
                WavaCacheSlot* sl = &g_wava_cache[s_active_slot_idx];
                uint32_t nu = 0u;
                for (uint32_t ti = 0u; ti < orig_n_tiles; ++ti) {
                    if (ld_cg_u8(&sl->closed[ti]) == 0u) {
                        st_cg_u16(&g_wava_unclosed_idx[nu++], (uint16_t)ti);
                    }
                }
                st_release_gpu_u32(&g_wava_unclosed_cnt, nu);
            }
            grid_barrier_v13(args.barrier, s_barrier_exp);
#endif
            if (tid == 0u) {
                const uint32_t nu = ld_acquire_gpu_u32(&g_wava_unclosed_cnt);
#ifdef V13_INSTRUMENT
                if (blockIdx.x == 0u) {
                    inst_t1 = v13_ns();
                    g_v13_inst[B - 3][0]++;
                    g_v13_inst[B - 3][3] += orig_n_tiles;
                    g_v13_inst[B - 3][4] += nu;
                    g_v13_inst[B - 3][11] = orig_n_tiles;
                    if (nu > 32u) g_v13_inst[B - 3][10]++;
                }
#endif
                const bool b4_m16 = (B == 4) && v13_use_b4_m16(nu);
                s_n_unclosed      = nu;
                s_cur_X           = g_wava_X_compact;
                s_cur_init_p      = g_wava_pin_compact;
                s_cur_end_p       = g_wava_pin_end_compact;
                s_cur_n_tiles     = nu;
                s_cur_mode        = 2;
                s_cur_offset      = w11_phasec_fb_off<B>(is_gss_req);
                s_cur_bp_t0       = 0;
                s_cur_t_start     = 0;
                s_cur_t_end       = w11_phasec_len<B>(is_gss_req);
                s_cur_alloc_steps = 64u;
                s_cur_min_pack_bt = b4_m16 ? 8u : v13_min_pack32<B>(64);
                s_cur_use_cone    = (V13_ENABLE_CONE != 0) ? 1u : 0u;
                s_cur_is_wava     = 0u;
                s_cur_b4_m16      = b4_m16 ? 1u : 0u;
                s_tile_base       = 0u;
            }
            __syncthreads();
            if (s_n_unclosed == 0u) break;

            const uint32_t n_unc    = s_n_unclosed;
            const uint32_t total_q  = n_unc * 64u;
            const uint32_t gtid     = blockIdx.x * blockDim.x + tid;
            const uint32_t gstride  = gridDim.x * blockDim.x;
            const float4*  orig_X_q = reinterpret_cast<const float4*>(args.X);
            WavaCacheSlot* sl_cp    = &g_wava_cache[s_active_slot_idx];
            #pragma unroll 1
            for (uint32_t idx = gtid; idx < total_q; idx += gstride) {
                const uint32_t ui   = idx >> 6;
                const uint32_t q    = idx & 63u;
                const uint32_t r_ti = (uint32_t)ld_cg_u16(&g_wava_unclosed_idx[ui]);
                const uint32_t psh  = (uint32_t)ld_cg_u8(&sl_cp->pin_shift[r_ti]);
                st_cg_f4(&g_wava_X_compact[idx], ld_cg_f4(&orig_X_q[(size_t)r_ti * 64u + ((q + psh) & 63u)]));
                if (q == 0u) {
                    st_cg_i32(&g_wava_pin_compact[ui],     ld_cg_i32(&sl_cp->pin_st[r_ti]));
                    st_cg_i32(&g_wava_pin_end_compact[ui], ld_cg_i32(&sl_cp->pin_end[r_ti]));
                }
            }
            grid_barrier_v13(args.barrier, s_barrier_exp);
        }

        // --------------------------------------------------------------------
        // Adaptive Wave Loop (tile_base advances by wave_M: 16, 32, 48, or 64)
        // --------------------------------------------------------------------
        #pragma unroll 1
        while (s_tile_base < s_cur_n_tiles) {
            if (tid == 0u) {
                const uint32_t tb  = s_tile_base;
                const uint32_t rem = s_cur_n_tiles - tb;
                uint32_t is_bi = 0u;
                const bool bi_gss_ok = v16_gss_biwava_enabled<B>() && (s_cur_is_gss != 0u);
                if constexpr (B == 3) {
                    const int tf_b3 = (s_cur_is_gss != 0u) ? (32 + v16_gss_ov<3>()) : v15_tf<3>();
                    const int tb_b3 = (s_cur_is_gss != 0u) ? (32 + v16_gss_ov<3>()) : v15_tb<3>();
                    const bool b3_m32_ok = (W11_MMA_B3 != 0) && (V16_B3_3S != 0) && ((tf_b3 % 3) == 0) && ((tb_b3 % 3) == 0);
                    if (v15_biwava_enabled<3>() && s_cur_is_wava != 0u && (!is_gss_req || bi_gss_ok) && (rem >= 64u || rem == 32u)) {
                        if (b3_m32_ok && ((W12_L2_PIN_B3 >= 2) || (W12_L2_PIN_B3 == 1 && rem == 32u))) {
                            s_wave_M = 32; s_W_wave = 1; s_wave_dp_mode = 10; is_bi = 1u;
                        } else {
                            s_wave_M = 64; s_W_wave = 1; s_wave_dp_mode = 3; is_bi = 1u;
                        }
                    } else if (V14_XPOSE_B3 != 0 && s_cur_is_wava != 0u && (V14_GSS_E2M6 != 0 || !is_gss_req) && rem >= 17u) {
                        s_wave_M = 64; s_W_wave = 1; s_wave_dp_mode = 5;
                    } else if (V13_USE_E2M6 != 0 && s_cur_is_wava != 0u && (V14_GSS_E2M6 != 0 || !is_gss_req) && rem >= 17u) {
                        // 64t & 32t BOTH run M=64 E2M6 2-step!
                        s_wave_M = 64; s_W_wave = 1; s_wave_dp_mode = 3;
                    } else if (rem <= 16u) {
                        s_wave_M = 16; s_W_wave = 1; s_wave_dp_mode = 1;
                    } else {
                        s_wave_M = 32; s_W_wave = 1; s_wave_dp_mode = 0;
                    }
                } else if constexpr (B == 4) {
                    if (v15_biwava_enabled<4>() && s_cur_is_wava != 0u && (!is_gss_req || bi_gss_ok) && s_cur_b4_m16 == 0u &&
                        (rem >= 128u || rem == 96u || rem == 64u || ((bi_gss_ok || (W12_L2_PIN_B4 != 0 && W11_MMA_B4 != 0)) && rem == 32u))) {
                        if (W12_L2_PIN_B4 != 0 && W11_MMA_B4 != 0) {
                            if (rem >= 64u) {
                                s_W_wave = 1; s_wave_M = 64; s_wave_dp_mode = 3; is_bi = 1u;
                            } else {
                                s_W_wave = 1; s_wave_M = 32; s_wave_dp_mode = 10; is_bi = 1u;
                            }
                        } else {
                            s_W_wave = (rem >= 65u) ? 2 : 1;
                            s_wave_M = s_W_wave * 64;
                            s_wave_dp_mode = 3;
                            is_bi = 1u;
                        }
                    } else if (V14_XPOSE_B4 != 0 && s_cur_is_wava != 0u && (V14_GSS_E2M6 != 0 || !is_gss_req) && s_cur_b4_m16 == 0u && rem >= 49u) {
                        s_W_wave = (rem >= 65u) ? 2 : 1;
                        s_wave_M = s_W_wave * 64;
                        s_wave_dp_mode = 5;
                    } else if (V13_USE_E2M6 != 0 && s_cur_is_wava != 0u && (V14_GSS_E2M6 != 0 || !is_gss_req) && s_cur_b4_m16 == 0u && rem >= 49u) {
                        // 128t AND 96t -> W=2 E2M6!
                        s_W_wave = (rem >= 65u) ? 2 : 1;
                        s_wave_M = s_W_wave * 64;
                        s_wave_dp_mode = 3;
                    } else if (s_cur_b4_m16 != 0u) {
                        const int w = (int)((rem + 15u) >> 4);
                        s_W_wave = (w > 3) ? 3 : w;
                        s_wave_M = s_W_wave * 16;
                        s_wave_dp_mode = 1;
                    } else {
                        const int nb = (int)((rem + 31u) >> 5);
                        s_W_wave = (nb > 2) ? 2 : nb;
                        s_wave_M = s_W_wave * 32;
                        s_wave_dp_mode = 0;
                    }
                } else { // B == 5
                    const bool can_2s = (s_cur_mode != 2 && s_cur_use_cone == 0u && (((s_cur_t_end - s_cur_t_start) & 1) == 0));
                    const bool b5_bi_ok = v15_biwava_enabled<5>() && s_cur_is_wava != 0u && can_2s &&
                        (!is_gss_req || bi_gss_ok || V15_BIWAVA_GSS_B5 != 0);
                    const bool b5_pin_split = (W12_L2_PIN_B5 != 0) && (W12_B5_TAIL_QMMA != 0) && (W11_MMA_B5 != 0) && (V16_B5_TAILS != 0) && !is_gss_req && (rem >= 144u);
                    if (b5_bi_ok && !b5_pin_split &&
                        ((!is_gss_req && rem >= 140u) || (is_gss_req && (rem >= 140u || rem == 96u || rem == 48u)))) {
                        s_W_wave = (rem >= 140u) ? 3 : ((rem == 96u) ? 2 : 1);
                        s_wave_M = s_W_wave * 48;
                        s_wave_dp_mode = 3;
                        is_bi = 1u;
                    } else if ((V16_B5_TAILS != 0) && b5_bi_ok && !is_gss_req && rem >= 72u) {
                        s_W_wave = 3; s_wave_M = 72; s_wave_dp_mode = 6; is_bi = 1u;
                    } else if ((V16_B5_TAILS != 0) && b5_bi_ok && !is_gss_req && rem >= 36u) {
                        s_W_wave = 3; s_wave_M = 36; s_wave_dp_mode = 7; is_bi = 1u;
                    } else if ((V16_B5_TAILS != 0) && b5_bi_ok && !is_gss_req && rem >= 12u && rem != 16u) {
                        s_W_wave = 1; s_wave_M = 12; s_wave_dp_mode = 8; is_bi = 1u;
                    } else if ((V16_B5_TAILS != 0) && b5_bi_ok && !is_gss_req && rem >= 8u) {
                        s_W_wave = 1; s_wave_M = 8;  s_wave_dp_mode = 9; is_bi = 1u;
                    } else if (V14_XPOSE_B5 != 0 && s_cur_is_wava != 0u && (V14_GSS_B5 != 0 || !is_gss_req) && can_2s && rem >= 134u) {
                        s_W_wave = 3; s_wave_M = 144; s_wave_dp_mode = 5;
                    } else if (V13_USE_E2M6 != 0 && s_cur_is_wava != 0u && !is_gss_req && can_2s && rem >= 134u) {
                        // 144t -> V15.4 Zero-LUT 1-POPC OTF HMMA.1688 E2M6 2-step Forward DP!
                        s_W_wave = 3; s_wave_M = 144; s_wave_dp_mode = 3;
                    } else if (V13_B5_M48 != 0 && can_2s && rem >= 134u) {
                        // 144t -> W=3 x M=48 2-step FULL FP16 (1 wave, 96/48=2.00 SM bal, 0 M=16 tail!)
                        s_W_wave = 3; s_wave_M = 144; s_wave_dp_mode = 4;
                    } else if (can_2s && rem >= 49u) {
                        // 72t (or fallback 144t) -> W<=4 x M=32 2-step FULL FP16 (96/48=2.00 on 72t!)
                        const uint32_t nw = (rem + 31u) >> 5;
                        s_W_wave = (nw >= 4u) ? 4 : (int)nw;
                        s_wave_M = s_W_wave * 32;
                        s_wave_dp_mode = 0;
                    } else if (can_2s && rem >= 17u) {
                        // 36t (17..48t) -> W<=3 x M=16 2-step FULL FP16 (1 wave, 96/48=2.00 on 36t, 0 M=16 tail!)
                        const uint32_t nw = (rem + 15u) >> 4;
                        s_W_wave = (nw >= 3u) ? 3 : (int)nw;
                        s_wave_M = s_W_wave * 16;
                        s_wave_dp_mode = 1;
                    } else if (rem >= 17u) {
                        s_wave_M = 32; s_W_wave = 1; s_wave_dp_mode = 0;
                    } else {
                        s_wave_M = 16; s_W_wave = 1; s_wave_dp_mode = 1; // 1-step M=16 x N=8!
                    }
                }
                s_wave_is_biwava = is_bi;
                if (s_cur_is_wava != 0u) {
                    const int ov_cur = (s_cur_is_gss != 0u) ? v16_gss_ov<B>() : v15_ov<B>();
                    s_cur_offset = (is_bi != 0u) ? (64 - ov_cur) : 0;
                    s_cur_bp_t0  = (is_bi != 0u) ? 0 : ((s_cur_is_gss != 0u) ? (V13_GSS_T - 64) : v13_wava_bp_t0<B>());
                }
            }
            __syncthreads();

            // Load s_init_p & s_end_p for this wave (only needed for mode==2, where dp_mode is 0 or 1)
            if (s_cur_mode == 2) {
                const uint32_t tb        = s_tile_base;
                const uint32_t cur_nt    = s_cur_n_tiles;
                const int32_t* cur_ip    = s_cur_init_p;
                const int32_t* cur_ep    = s_cur_end_p;
                const bool     b4_m16    = (B == 4) && (s_cur_b4_m16 != 0u);
                const uint32_t slice_max = b4_m16 ? 16u : 32u;
                const uint32_t W_u       = (uint32_t)s_W_wave;
                if (tid < W_u * slice_max) {
                    const uint32_t w_l  = b4_m16 ? (tid >> 4) : (tid >> 5);
                    const uint32_t m_l  = b4_m16 ? (tid & 15u) : (tid & 31u);
                    const uint32_t tile = tb + w_l * slice_max + m_l;
                    const int32_t ip_v  = (cur_ip != nullptr && tile < cur_nt)
                                          ? ld_cg_i32(&cur_ip[tile]) : -1;
                    s_init_p[w_l][m_l]  = ip_v;
                    s_end_p[w_l][m_l]   = (cur_ep != nullptr && tile < cur_nt)
                                          ? ld_cg_i32(&cur_ep[tile]) : ip_v;
                }
            }
            __syncthreads();

            // DP Initialization OR Zero-Scatter Forward Cone
#if V13_ENABLE_CONE
            if (s_cur_use_cone != 0u) {
                v13_cone_fwd<B, MAX_W_INIT>(
                    args.bp, s_cur_offset, s_cur_X, s_init_p, g_dp_buf, s_dyn_smem, s_cone_aux, s_bp_stage,
                    s_tile_base, s_W_wave, s_cur_n_tiles, s_cur_alloc_steps, s_cur_min_pack_bt,
                    (s_wave_dp_mode == 1), (s_cur_b4_m16 != 0u));
            } else
#endif
            {
                const int dp_m = s_wave_dp_mode;
                const uint32_t gtid    = blockIdx.x * blockDim.x + tid;
                const uint32_t gstride = gridDim.x * blockDim.x;
                if (dp_m == 1) {
                    // uint32_t DP (B=3 M=16 or B=4 M=16 W<=3)
                    uint32_t* dp_u1 = reinterpret_cast<uint32_t*>(g_dp_buf);
                    const uint32_t total_u1 = (uint32_t)s_W_wave * N_STATES * 8u;
                    if (s_cur_mode == 2) {
                        #pragma unroll 1
                        for (uint32_t idx = gtid; idx < total_u1; idx += gstride) {
                            const uint32_t g_i   = idx & 7u;
                            const uint32_t s_all = idx >> 3;
                            const uint32_t w_l   = s_all >> (20 - B);
                            const uint32_t s     = s_all & (N_STATES - 1u);
                            const int32_t ip0 = s_init_p[w_l][g_i];
                            const int32_t ip1 = s_init_p[w_l][g_i + 8u];
                            const uint32_t x0 = (ip0 >= 0 && s != (uint32_t)ip0) ? HSENT : 0u;
                            const uint32_t x1 = (ip1 >= 0 && s != (uint32_t)ip1) ? HSENT : 0u;
                            st_cg_u32(&dp_u1[idx], x0 | (x1 << 16));
                        }
                    } else {
                        #pragma unroll 1
                        for (uint32_t idx = gtid; idx < total_u1; idx += gstride) {
                            st_cg_u32(&dp_u1[idx], 0u);
                        }
                    }
                } else if (dp_m == 2) {
                    // uint4 DP (B=5 W<=2 x M=64, always non-cone -> mode 0 or 1!)
                    uint4* dp_u4 = reinterpret_cast<uint4*>(g_dp_buf);
                    const uint32_t total_u4 = (uint32_t)s_W_wave * N_STATES * 8u;
                    #pragma unroll 1
                    for (uint32_t idx = gtid; idx < total_u4; idx += gstride) {
                        st_cg_u128(&dp_u4[idx], make_uint4(0u, 0u, 0u, 0u));
                    }
                } else if (dp_m == 4) {
                    // B=5 W=3 x M=48 FP16 DP: 9.0 MiB/bank (6 MiB uint2 lo + 3 MiB uint32 hi), always non-cone mode 0!
                    const uint32_t total_u2 = (uint32_t)(HALF_DP_U2); // full 9.0 MiB bank = 1,179,648 uint2!
                    #pragma unroll 1
                    for (uint32_t idx = gtid; idx < total_u2; idx += gstride) {
                        st_cg_u64(&g_dp_buf[idx], make_uint2(0u, 0u));
                    }
                } else if (dp_m == 6 || dp_m == 7) {
                    // V16.1b / W12 B=5 tail BI-WAVA DP: 72t = 3.0 MiB (3*N5*4 u2), 36t = 1.5 MiB (3*N5*2 u2)
                    const uint32_t total_u2 = (dp_m == 6) ? (3u * N_STATES * 4u) : (3u * N_STATES * 2u);
                    w12_zero_dp_u64(g_dp_buf, total_u2, gtid, gstride);
                    if (blockIdx.x == 0u && tid < ((dp_m == 6) ? 72u : 36u)) {
                        st_cg_u32(&g_e2m6_mq[0][tid], 255u);
                        st_cg_u32(&g_e2m6_mq[1][tid], 255u);
                        st_cg_u32(&g_e2m6_mq[2][tid], 255u);
                    }
                } else if (dp_m == 8 || dp_m == 9) {
                    // V16.1b / W12 B=5 12t/8t concurrent 32+16 CTA worker initializes its own banks & g_sub_bar
                } else if (dp_m == 10) {
                    // W12 L2-Pinned M=32 uint32_t E2M6 DP: B=3 4.0 MiB/bank (12 MiB L2!), B=4 2.0 MiB/bank (6 MiB L2!)
                    w12_zero_dp_u64(g_dp_buf, N_STATES * 4u, gtid, gstride);
                    if (blockIdx.x == 0u && tid < 32u) {
                        st_cg_u32(&g_e2m6_mq[0][tid], 255u);
                        st_cg_u32(&g_e2m6_mq[1][tid], 255u);
                        st_cg_u32(&g_e2m6_mq[2][tid], 255u);
                    }
                } else if (dp_m == 3 || dp_m == 5) {
                    // uint2 E2M6 u8x8 DP (V13 dp_m=3 or V14 Xpose dp_m=5; B=5 Xpose uses 6 u2/state = 4.5 MiB/bank!)
                    const uint32_t total_u2 = (dp_m == 5 && B == 5)
                                            ? (3u * N_STATES * 6u)
                                            : ((uint32_t)s_W_wave * N_STATES * 8u);
                    w12_zero_dp_u64(g_dp_buf, total_u2, gtid, gstride);
                    if (blockIdx.x == 0u && tid < 144u) {
                        st_cg_u32(&g_e2m6_mq[0][tid], 255u);
                        st_cg_u32(&g_e2m6_mq[1][tid], 255u);
                        st_cg_u32(&g_e2m6_mq[2][tid], 255u);
                    }
                } else {
                    // uint2 DP (M=32 or B=5 M=16)
                    const uint32_t total_u2 = (uint32_t)s_W_wave * N_STATES * 8u;
                    if (s_cur_mode == 2) {
                        #pragma unroll 1
                        for (uint32_t idx = gtid; idx < total_u2; idx += gstride) {
                            const uint32_t g_i   = idx & 7u;
                            const uint32_t s_all = idx >> 3;
                            const uint32_t w_l   = s_all >> (20 - B);
                            const uint32_t s     = s_all & (N_STATES - 1u);
                            const int32_t ip0 = s_init_p[w_l][g_i];
                            const int32_t ip1 = s_init_p[w_l][g_i + 8u];
                            const int32_t ip2 = s_init_p[w_l][g_i + 16u];
                            const int32_t ip3 = s_init_p[w_l][g_i + 24u];
                            const uint32_t x0 = (ip0 >= 0 && s != (uint32_t)ip0) ? HSENT : 0u;
                            const uint32_t x1 = (ip1 >= 0 && s != (uint32_t)ip1) ? HSENT : 0u;
                            const uint32_t y0 = (ip2 >= 0 && s != (uint32_t)ip2) ? HSENT : 0u;
                            const uint32_t y1 = (ip3 >= 0 && s != (uint32_t)ip3) ? HSENT : 0u;
                            st_cg_u64(&g_dp_buf[idx], make_uint2(x0 | (x1 << 16), y0 | (y1 << 16)));
                        }
                    } else {
                        #pragma unroll 1
                        for (uint32_t idx = gtid; idx < total_u2; idx += gstride) {
                            st_cg_u64(&g_dp_buf[idx], make_uint2(0u, 0u));
                        }
                    }
                }
            }
            grid_barrier_v13(args.barrier, s_barrier_exp);

#if V13_ENABLE_CONE
            int t = (s_cur_use_cone != 0u) ? T_CONE_START : s_cur_t_start;
            if (tid == 0u) {
                const int tf_cur = (s_cur_is_gss != 0u) ? (32 + v16_gss_ov<B>()) : v15_tf<B>();
                s_cur_t_lim = (s_wave_is_biwava != 0u) ? tf_cur
                            : ((s_cur_use_cone != 0u) ? (s_cur_t_end - T_CONE_START) : s_cur_t_end);
                s_dp_bank   = 0u;
            }
#else
            int t = s_cur_t_start;
            if (tid == 0u) {
                const int tf_cur = (s_cur_is_gss != 0u) ? (32 + v16_gss_ov<B>()) : v15_tf<B>();
                s_cur_t_lim = (s_wave_is_biwava != 0u) ? tf_cur : s_cur_t_end;
                s_dp_bank   = 0u;
            }
#endif
            __syncthreads();

            // ================================================================
            // WIDTH B == 3: M=64 E2M6 2-Step (1-POPC OTF + 4x256 Named Bar!) + V12c1 M=32 & M=16 FP16
            // ================================================================
            if constexpr (B == 3) {
                if (s_wave_dp_mode == 5) {
                    // --- V14 B=3 64t/32t Xpose-64 3-Slice QMMA.16816 (isolated __noinline__, 0 spills, bt[] in regs!) ---
                    uint32_t* const s_b3 = reinterpret_cast<uint32_t*>(s_a_flat); // 512 u32 = 2048 B!
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const uint32_t tb64    = s_tile_base;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        if (tid < 512u) {
                            const uint32_t st_o  = tid >> 8;
                            const uint32_t tg    = (tid >> 5) & 7u;
                            const uint32_t l_id  = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            s_b3[tid] = make_v14_b_frag<false>(
                                s_cur_X, g_e2m6_mq[mq_in], tb64 + (tg << 3), (tg << 3), cur_nt, q_idx, t_rel, l_id, (st_o == 0u));
                        }
                        if (tid == 0u) {
                            const uint32_t bt_s = (tb64 + 64u <= cur_nt) ? 64u : (cur_nt - tb64);
                            const bool     ho   = (bt_s <= 32u);
                            const size_t   str  = ho ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 24u);
                            uint8_t* const bp_base = args.bp + (size_t)tb64 * 64u * (size_t)N_STATES;
                            s_bp_pack[0]  = ho ? 1u : 0u;
                            s_bp_sp[0][0] = (t >= bp_t0_l)     ? (bp_base + (size_t)(t - bp_t0_l)     * str) : nullptr;
                            s_bp_sp[1][0] = (t + 1 >= bp_t0_l) ? (bp_base + (size_t)(t + 1 - bp_t0_l) * str) : nullptr;
                        }
                        if (tid < 64u) s_lm_mq[tid] = 255u;
                        if (blockIdx.x == 0u && tid < 64u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();

#if V14_XPOSE_B3
                        v14_b3_sweep_2s(
                            bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                            s_b3, s_n2_e4, s_lm_mq, s_bp_sp[0][0], s_bp_sp[1][0], (s_bp_pack[0] != 0u),
                            pol_el, pol_ef);
#endif

                        __syncthreads();
                        if (tid < 64u) atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 3) {
                    // --- V16.2 B=3 M=64 E2M6 3-step In-Place 64 KiB + Wave-6 M-split (0 spills!) ---
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

                    if (V16_B3_3S != 0 && (((s_cur_t_lim - t) % 3) == 0)) {
                        uint2* const s_a_3s   = s_dyn_smem + 8192u; // +64 KiB inside 80 KiB dyn SMEM
                        uint8_t** const s_bp6 = &s_bp_sp[0][0];
                        #pragma unroll 1
                        for (; t + 2 < s_cur_t_lim; t += 3) {
                            const uint32_t cur_nt  = s_cur_n_tiles;
                            const uint32_t tb64    = s_tile_base;
                            const int      t_rel   = t - s_cur_t_start;
                            const int      bp_t0_l = s_cur_bp_t0;
                            const uint8_t* const t_cuts_3s = (s_wave_is_biwava != 0u) ? g_wava_cache[s_active_slot_idx].tile_cut : nullptr;
                            if (tid < 384u) {
                                const uint32_t st_off = tid >> 7;
                                const uint32_t sub_m  = (tid >> 5) & 3u;
                                const uint32_t l_id   = tid & 31u;
                                const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
#if W11_MMA_B3
                                s_a_3s[tid] = (W13_PHA_TURBO != 0)
                                    ? w13_build_a_scaled_e4(s_cur_X, tb64 + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts_3s)
                                    : w11_build_a_scaled_e4(s_cur_X, tb64 + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts_3s);
#elif V18_QMMA_B3
                                s_a_3s[tid] = v18_build_a_e4_nt<3>(
                                    s_cur_X, g_e2m6_mq[mq_in],
                                    tb64 + (sub_m << 4), (sub_m << 4), cur_nt,
                                    q_idx, t_rel, l_id, (st_off == 0u), 0.5f, 0.5f, t_cuts_3s);
#else
                                s_a_3s[tid] = v16_make_a_e2m6_3s<3>(
                                    s_cur_X, g_e2m6_mq[mq_in],
                                    tb64 + (sub_m << 4), (sub_m << 4), cur_nt,
                                    q_idx, t_rel, l_id, st_off, t_cuts_3s);
#endif
                            }
#if W11_MMA_B3
                            else if (tid >= 512u && tid < 544u) {
                                if constexpr (W13_PHA_TURBO != 0 && W13_ST0_STAMP_B3 != 0) {
                                    w13_build_b3_3s_shifts_stamp(
                                        reinterpret_cast<uint32_t*>(s_a_3s + 384u),
                                        s_cur_X, g_e2m6_mq[mq_in], tb64, cur_nt,
                                        (uint32_t)(t + s_cur_offset) & 63u,
                                        (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                        (uint32_t)(t + 2 + s_cur_offset) & 63u,
                                        t_rel, tid - 512u, t_cuts_3s);
                                } else {
                                    w11_build_b3_3s_shifts(
                                        reinterpret_cast<uint32_t*>(s_a_3s + 384u),
                                        s_cur_X, g_e2m6_mq[mq_in], tb64, cur_nt,
                                        (uint32_t)(t + s_cur_offset) & 63u,
                                        (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                        (uint32_t)(t + 2 + s_cur_offset) & 63u,
                                        t_rel, tid - 512u, t_cuts_3s);
                                }
                            }
#endif
                            if (tid < 6u) {
                                const uint32_t st_o  = tid >> 1;
                                const uint32_t half  = tid & 1u;
                                const uint32_t tb_s  = tb64 + (half << 5);
                                const uint32_t bt_s  = (tb_s < cur_nt) ? ((tb_s + 32u <= cur_nt) ? 32u : (cur_nt - tb_s)) : 0u;
                                const uint32_t mpb_l = s_cur_min_pack_bt;
                                const uint32_t as_l  = s_cur_alloc_steps;
                                if (st_o == 0u) {
                                    s_bp_bt[half]   = bt_s;
                                    s_bp_pack[half] = (bt_s >= mpb_l) ? 1u : 0u;
                                }
                                s_bp6[tid] = (bt_s && (t + (int)st_o) >= bp_t0_l)
                                    ? v13_batch_step_ptr<3>(args.bp, tb_s, bt_s, as_l, mpb_l, (uint32_t)(t + (int)st_o - bp_t0_l), false) : nullptr;
                            }
                            if (tid < 64u) s_lm_mq[tid] = 255u;
                            if (blockIdx.x == 0u && tid < 64u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                            __syncthreads();

#if W11_MMA_B3
                            if constexpr (W13_PHA_TURBO != 0) {
                                w13_b3_qmma_fwd_3s(
                                    bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                    s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, (uint32_t)s_bp_pack[1], s_bp_bt[1]);
                            } else if constexpr (W12_DP_LD_POLICY != 0 || W12_B5_ST1_OPT != 0) {
                                w12_b3_qmma_fwd_3s(
                                    bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                    s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, (uint32_t)s_bp_pack[1], s_bp_bt[1]);
                            } else {
                                w11_b3_qmma_fwd_3s(
                                    bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                    s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, (uint32_t)s_bp_pack[1], s_bp_bt[1]);
                            }
#elif V18_QMMA_B3
                            v18_nt_b3_qmma_fwd_3s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                s_a_3s, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp6, (uint32_t)s_bp_pack[1], s_bp_bt[1]);
#else
                            v16_b3_hmma_fwd_3s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                s_a_3s, s_c7, s_lm_mq, s_bp6, (uint32_t)s_bp_pack[1], s_bp_bt[1], pol_el, pol_ef);
#endif

                            if constexpr (!(W11_MMA_B3 != 0 && W13_PHA_TURBO != 0 && W13_FAST_BARRIER != 0)) {
                                __syncthreads();
                            }
                            if (tid < 64u) {
                                if constexpr (W13_PHA_TURBO != 0) w13_red_min_global(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                                else                              atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                            }
                            if constexpr (W13_PHA_TURBO != 0) w13_grid_barrier(args.barrier, s_barrier_exp);
                            else                              grid_barrier_v13(args.barrier, s_barrier_exp);
                            dp_bk ^= 1u;
                            const uint32_t mq_nxt = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = mq_nxt;
                        }
                    } else {
                        #pragma unroll 1
                        for (; t + 1 < s_cur_t_lim; t += 2) {
                            const uint32_t cur_nt  = s_cur_n_tiles;
                            const uint32_t tb64    = s_tile_base;
                            const int      t_rel   = t - s_cur_t_start;
                            const int      bp_t0_l = s_cur_bp_t0;
                            const uint8_t* const t_cuts_2s = (s_wave_is_biwava != 0u) ? g_wava_cache[s_active_slot_idx].tile_cut : nullptr;
                            if (tid < 256u) {
                                const uint32_t st_off = tid >> 7;
                                const uint32_t sub_m  = (tid >> 5) & 3u;
                                const uint32_t l_id   = tid & 31u;
                                const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
#if W11_MMA_B3
                                s_a_flat[(st_off << 7) | (sub_m << 5) | l_id] = w11_build_a_scaled_e4(
                                    s_cur_X, tb64 + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts_2s);
#elif V18_QMMA_B3
                                s_a_flat[(st_off << 7) | (sub_m << 5) | l_id] = v18_build_a_e4_nt<3>(
                                    s_cur_X, g_e2m6_mq[mq_in],
                                    tb64 + (sub_m << 4), (sub_m << 4), cur_nt,
                                    q_idx, t_rel, l_id, (st_off == 0u), 0.5f, 0.5f, t_cuts_2s);
#else
                                s_a_flat[(st_off << 7) | (sub_m << 5) | l_id] = make_v16_a_e2m6_st1bias<B>(
                                    s_cur_X, g_e2m6_mq[mq_in],
                                    tb64 + (sub_m << 4), (sub_m << 4), cur_nt,
                                    q_idx, t_rel, l_id, (st_off == 0u), t_cuts_2s);
#endif
                            }
#if W11_MMA_B3
                            else if (tid >= 512u && tid < 544u) {
                                w11_build_b3_2s_shifts(
                                    &s_n2_e4[8], s_cur_X, g_e2m6_mq[mq_in], tb64, cur_nt,
                                    (uint32_t)(t + s_cur_offset) & 63u,
                                    (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                    t_rel, tid - 512u, t_cuts_2s);
                            }
#endif
                            if (tid < 2u) {
                                const uint32_t tb_s  = tb64 + (tid << 5);
                                const uint32_t bt_s  = (tb_s < cur_nt) ? ((tb_s + 32u <= cur_nt) ? 32u : (cur_nt - tb_s)) : 0u;
                                const uint32_t mpb_l = s_cur_min_pack_bt;
                                const uint32_t as_l  = s_cur_alloc_steps;
                                s_bp_bt[tid]    = bt_s;
                                s_bp_pack[tid]  = (bt_s >= mpb_l) ? 1u : 0u;
                                s_bp_sp[0][tid] = (bt_s && t >= bp_t0_l)
                                    ? v13_batch_step_ptr<3>(args.bp, tb_s, bt_s, as_l, mpb_l, (uint32_t)(t - bp_t0_l), false) : nullptr;
                                s_bp_sp[1][tid] = (bt_s && t + 1 >= bp_t0_l)
                                    ? v13_batch_step_ptr<3>(args.bp, tb_s, bt_s, as_l, mpb_l, (uint32_t)(t + 1 - bp_t0_l), false) : nullptr;
                            }
                            if (tid < 64u) s_lm_mq[tid] = 255u;
                            if (blockIdx.x == 0u && tid < 64u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                            __syncthreads();

#if W11_MMA_B3
                            w11_b3_qmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                s_a_flat, &s_n2_e4[8], s_n2_e4, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt);
#elif V18_QMMA_B3
                            v18_nt_b3_qmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                s_a_flat, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt);
#else
                            v16b_b3_hmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                s_a_flat, s_c7, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt, pol_el, pol_ef);
#endif

                            __syncthreads();
                            if (tid < 64u) atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                            grid_barrier_v13(args.barrier, s_barrier_exp);
                            dp_bk ^= 1u;
                            const uint32_t mq_nxt = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = mq_nxt;
                        }
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 10) {
                    // --- W12 L2-Pinned B=3 M=32 Zero-PRMT 3-Step QMMA.16816 (4 MiB/bank x 3 = 12 MiB L2!) ---
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;
                    uint2* const s_a_3s   = s_dyn_smem + 8192u;
                    uint8_t** const s_bp3 = &s_bp_sp[0][0];
                    #pragma unroll 1
                    for (; t + 2 < s_cur_t_lim; t += 3) {
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const uint32_t tb32    = s_tile_base;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        const uint8_t* const t_cuts_3s = (s_wave_is_biwava != 0u) ? g_wava_cache[s_active_slot_idx].tile_cut : nullptr;
                        if (tid < 192u) {
                            const uint32_t st_off = tid >> 6;
                            const uint32_t sub_m  = (tid >> 5) & 1u;
                            const uint32_t l_id   = tid & 31u;
                            const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
                            s_a_3s[tid] = w11_build_a_scaled_e4(
                                s_cur_X, tb32 + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts_3s);
                        } else if (tid >= 256u && tid < 272u) {
                            w12_build_b3_m32_3s_shifts(
                                reinterpret_cast<uint32_t*>(s_a_3s + 192u),
                                s_cur_X, g_e2m6_mq[mq_in], tb32, cur_nt,
                                (uint32_t)(t + s_cur_offset) & 63u,
                                (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                (uint32_t)(t + 2 + s_cur_offset) & 63u,
                                t_rel, tid - 256u, t_cuts_3s);
                        }
                        if (tid < 3u) {
                            const uint32_t bt_s  = (tb32 + 32u <= cur_nt) ? 32u : (cur_nt - tb32);
                            const uint32_t mpb_l = s_cur_min_pack_bt;
                            const uint32_t as_l  = s_cur_alloc_steps;
                            if (tid == 0u) {
                                s_bp_bt[0]   = bt_s;
                                s_bp_pack[0] = (bt_s >= mpb_l) ? 1u : 0u;
                            }
                            s_bp3[tid] = (bt_s && (t + (int)tid) >= bp_t0_l)
                                ? v13_batch_step_ptr<3>(args.bp, tb32, bt_s, as_l, mpb_l, (uint32_t)(t + (int)tid - bp_t0_l), false) : nullptr;
                        }
                        if (tid < 32u) s_lm_mq[tid] = 255u;
                        if (blockIdx.x == 0u && tid < 32u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();
#if W11_MMA_B3 && (W12_L2_PIN_B3 != 0)
                        w12_b3_m32_fwd_3s(
                            reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk)),
                            reinterpret_cast<uint32_t*>(bank_ptr(dp_bk ^ 1u)),
                            reinterpret_cast<uint4*>(s_dyn_smem),
                            s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 192u), s_n2_e4, s_lm_mq, s_bp3, (uint32_t)s_bp_pack[0], s_bp_bt[0]);
#endif
                        __syncthreads();
                        if (tid < 32u) atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t mq_nxt = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = mq_nxt;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 0) {
                    // --- M=32 V12c1: 64 KiB XOR-swizzled SMEM, peeled a=0,1 & a=6,7, hoisted 32-bit PACK24! ---
                    uint2* const s_dp_a = s_dyn_smem;
                    uint2* const s_dp_b = s_dyn_smem + 4096u;

                    #pragma unroll 1
                    for (; t + 2 < s_cur_t_lim; t += 3) {
                        const uint32_t cur_nt = s_cur_n_tiles;
                        const uint32_t tb32   = s_tile_base;
                        const int      t_rel  = t - s_cur_t_start;
                        if (tid < 192u) {
                            const uint32_t st_off = tid >> 6;
                            const uint32_t sub_m  = (tid >> 5) & 1u;
                            const uint32_t l_id   = tid & 31u;
                            const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
                            s_a_flat[(st_off << 6) | (sub_m << 5) | l_id] = make_v13_h2_a_frag_lane<3, 0>(
                                s_cur_X, bank_ptr(s_dp_bank), s_init_p[0],
                                tb32 + (sub_m << 4), sub_m, cur_nt,
                                q_idx, t_rel, s_cur_mode, l_id, (st_off == 0u));
                        }
                        __syncthreads();

                        const uint2* dp_in  = bank_ptr(s_dp_bank);
                        uint2*       dp_out = bank_ptr(s_dp_bank ^ 1u);

                        #pragma unroll 1
                        for (uint32_t x_lo = blockIdx.x; x_lo < 256u; x_lo += gridDim.x) {
                            #pragma unroll
                            for (int st = 0; st < 3; ++st) {
                                const uint2 af0 = s_a_flat[(st << 6) | lane_id];
                                const uint2 af1 = s_a_flat[(st << 6) | 32u | lane_id];
                                const uint32_t w_hi = warp_id >> 2;
                                const bool write_bp = (t + st >= s_cur_bp_t0);
                                uint32_t* bp_lane_step = nullptr;
                                if (write_bp) {
                                    const uint32_t bt32 = (tb32 + 32u <= cur_nt) ? 32u : (cur_nt - tb32);
                                    const uint32_t sr   = (uint32_t)(t + st - s_cur_bp_t0);
                                    uint8_t* sp = v13_batch_step_ptr<3>(args.bp, tb32, bt32, s_cur_alloc_steps, s_cur_min_pack_bt, sr, false);
                                    bp_lane_step = reinterpret_cast<uint32_t*>(sp) + (t_in << 3) + g;
                                }

                                #pragma unroll 1
                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                    const uint32_t w_lo   = ((warp_id & 3u) << 1) | sub;
                                    const uint32_t d_base = (st == 0) ? ((w_hi << 14) | (w_lo << 11) | (x_lo << 3))
                                                          : (st == 1) ? ((w_hi << 14) | (x_lo << 6) | (w_lo << 3))
                                                                      : ((x_lo << 9) | (w_hi << 6) | (w_lo << 3));
                                    const uint32_t s0_b   = (w_hi << 11) | (w_lo << 8) | x_lo;
                                    const uint32_t* lut_p = g_q7x_lut_pre4 + (d_base | g);
                                    const uint2*    dp_p  = dp_in + (size_t)s0_b * 8u + g;
                                    const uint32_t  s_row0 = (w_hi << 3) | w_lo;
                                    uint32_t        sdp_i  = (s_row0 << 3) | (g ^ (s_row0 & 7u));
                                    constexpr size_t DP_STEP = (size_t)(1u << 14) * 8u;

                                    auto load_dp = [&]() -> uint2 {
                                        if (st == 0)      { uint2 v = ld_cg_u64(dp_p); dp_p += DP_STEP; return v; }
                                        else if (st == 1) { uint2 v = s_dp_a[sdp_i]; sdp_i += 512u; return v; }
                                        else              { uint2 v = s_dp_b[sdp_i]; sdp_i += 512u; return v; }
                                    };
                                    auto load_lut = [&]() -> uint32_t {
                                        uint32_t v = load_b ? __ldg(lut_p) : 0u; lut_p += (1u << 17); return v;
                                    };

                                    uint2 dp0 = load_dp(), dp1;
                                    uint32_t p0 = load_lut(), p1;
                                    uint32_t best01_0, best23_0, best01_1, best23_1;
                                    uint32_t bk01_0 = 0u, bk23_0 = 0u, bk01_1 = 0u, bk23_1 = 0u;

                                    // Peel a = 0, 1 + 2x ping-pong a = 2, 4 + Peel a = 6, 7 (0 branches, 0 spills!)
                                    dp1 = load_dp(); p1 = load_lut();
                                    {
                                        uint32_t c01_0 = __byte_perm(dp0.x, dp0.x, 0x1010), c23_0 = __byte_perm(dp0.x, dp0.x, 0x3232);
                                        uint32_t c01_1 = __byte_perm(dp0.y, dp0.y, 0x1010), c23_1 = __byte_perm(dp0.y, dp0.y, 0x3232);
                                        uint32_t b0 = decode_pre4_b0(p0, load_b, perm_sel, s_b0_off);
                                        mma_m16n8k8_f16_f16(best01_0, best23_0, af0.x, af0.y, b0, c01_0, c23_0);
                                        mma_m16n8k8_f16_f16(best01_1, best23_1, af1.x, af1.y, b0, c01_1, c23_1);
                                    }
                                    dp0 = load_dp(); p0 = load_lut();
                                    {
                                        uint32_t c01_0 = __byte_perm(dp1.x, dp1.x, 0x1010), c23_0 = __byte_perm(dp1.x, dp1.x, 0x3232);
                                        uint32_t c01_1 = __byte_perm(dp1.y, dp1.y, 0x1010), c23_1 = __byte_perm(dp1.y, dp1.y, 0x3232);
                                        uint32_t b0 = decode_pre4_b0(p1, load_b, perm_sel, s_b0_off), d0, d1, d2, d3;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c01_0, c23_0);
                                        mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0, c01_1, c23_1);
                                        h2_argmin_update(d0, best01_0, bk01_0, 0x00010001u); h2_argmin_update(d1, best23_0, bk23_0, 0x00010001u);
                                        h2_argmin_update(d2, best01_1, bk01_1, 0x00010001u); h2_argmin_update(d3, best23_1, bk23_1, 0x00010001u);
                                    }
                                    #pragma unroll 1
                                    for (uint32_t ks = 0x00020002u; ks < 0x00060006u; ks += 0x00020002u) {
                                        dp1 = load_dp(); p1 = load_lut();
                                        {
                                            uint32_t c01_0 = __byte_perm(dp0.x, dp0.x, 0x1010), c23_0 = __byte_perm(dp0.x, dp0.x, 0x3232);
                                            uint32_t c01_1 = __byte_perm(dp0.y, dp0.y, 0x1010), c23_1 = __byte_perm(dp0.y, dp0.y, 0x3232);
                                            uint32_t b0 = decode_pre4_b0(p0, load_b, perm_sel, s_b0_off), d0, d1, d2, d3;
                                            mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c01_0, c23_0);
                                            mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0, c01_1, c23_1);
                                            h2_argmin_update(d0, best01_0, bk01_0, ks); h2_argmin_update(d1, best23_0, bk23_0, ks);
                                            h2_argmin_update(d2, best01_1, bk01_1, ks); h2_argmin_update(d3, best23_1, bk23_1, ks);
                                        }
                                        dp0 = load_dp(); p0 = load_lut();
                                        {
                                            uint32_t c01_0 = __byte_perm(dp1.x, dp1.x, 0x1010), c23_0 = __byte_perm(dp1.x, dp1.x, 0x3232);
                                            uint32_t c01_1 = __byte_perm(dp1.y, dp1.y, 0x1010), c23_1 = __byte_perm(dp1.y, dp1.y, 0x3232);
                                            uint32_t b0 = decode_pre4_b0(p1, load_b, perm_sel, s_b0_off), d0, d1, d2, d3;
                                            mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c01_0, c23_0);
                                            mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0, c01_1, c23_1);
                                            const uint32_t ks1 = ks + 0x00010001u;
                                            h2_argmin_update(d0, best01_0, bk01_0, ks1); h2_argmin_update(d1, best23_0, bk23_0, ks1);
                                            h2_argmin_update(d2, best01_1, bk01_1, ks1); h2_argmin_update(d3, best23_1, bk23_1, ks1);
                                        }
                                    }
                                    dp1 = load_dp(); p1 = load_lut();
                                    {
                                        uint32_t c01_0 = __byte_perm(dp0.x, dp0.x, 0x1010), c23_0 = __byte_perm(dp0.x, dp0.x, 0x3232);
                                        uint32_t c01_1 = __byte_perm(dp0.y, dp0.y, 0x1010), c23_1 = __byte_perm(dp0.y, dp0.y, 0x3232);
                                        uint32_t b0 = decode_pre4_b0(p0, load_b, perm_sel, s_b0_off), d0, d1, d2, d3;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c01_0, c23_0);
                                        mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0, c01_1, c23_1);
                                        h2_argmin_update(d0, best01_0, bk01_0, 0x00060006u); h2_argmin_update(d1, best23_0, bk23_0, 0x00060006u);
                                        h2_argmin_update(d2, best01_1, bk01_1, 0x00060006u); h2_argmin_update(d3, best23_1, bk23_1, 0x00060006u);
                                    }
                                    {
                                        uint32_t c01_0 = __byte_perm(dp1.x, dp1.x, 0x1010), c23_0 = __byte_perm(dp1.x, dp1.x, 0x3232);
                                        uint32_t c01_1 = __byte_perm(dp1.y, dp1.y, 0x1010), c23_1 = __byte_perm(dp1.y, dp1.y, 0x3232);
                                        uint32_t b0 = decode_pre4_b0(p1, load_b, perm_sel, s_b0_off), d0, d1, d2, d3;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c01_0, c23_0);
                                        mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0, c01_1, c23_1);
                                        h2_argmin_update(d0, best01_0, bk01_0, 0x00070007u); h2_argmin_update(d1, best23_0, bk23_0, 0x00070007u);
                                        h2_argmin_update(d2, best01_1, bk01_1, 0x00070007u); h2_argmin_update(d3, best23_1, bk23_1, 0x00070007u);
                                    }

                                    const uint2 r0 = make_uint2(__byte_perm(best01_0, best23_0, 0x5410), __byte_perm(best01_1, best23_1, 0x5410));
                                    const uint2 r1 = make_uint2(__byte_perm(best01_0, best23_0, 0x7632), __byte_perm(best01_1, best23_1, 0x7632));
                                    const uint32_t m_b = (w_hi << 6) | (w_lo << 3);
                                    if (st == 0)      { s_dp_a[swiz_col(m_b + n0, g)] = r0; s_dp_a[swiz_col(m_b + n1, g)] = r1; }
                                    else if (st == 1) { s_dp_b[swiz_col(m_b + n0, g)] = r0; s_dp_b[swiz_col(m_b + n1, g)] = r1; }
                                    else              { st_cg_u64(&dp_out[(size_t)(d_base + n0) * 8u + g], r0); st_cg_u64(&dp_out[(size_t)(d_base + n1) * 8u + g], r1); }

                                    // M=32 path guarantees bt32 >= 17 == min_pack_bt -> ALWAYS PACK24!
                                    if (write_bp) {
                                        flush_bp_v13_pack24_fast(bp_lane_step, d_base >> 3, bk01_0, bk23_0, bk01_1, bk23_1, t_in, pol_ef);
                                    }
                                }
                                __syncthreads();
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        if (tid == 0u) s_dp_bank = s_dp_bank ^ 1u;
                        __syncthreads();
                    }

                    // 1-step tail for M=32 (only t=57 in Phase C cone; 0 tail in WAVA-84!)
                    #pragma unroll 1
                    for (; t < s_cur_t_lim; ++t) {
                        const uint32_t cur_nt = s_cur_n_tiles;
                        const uint32_t tb32   = s_tile_base;
                        const bool write_bp   = (t >= s_cur_bp_t0);
                        const int  t_rel      = t - s_cur_t_start;
                        if (tid < 64u) {
                            const uint32_t sub_m = tid >> 5, l_id = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + s_cur_offset) & 63u;
                            s_a_flat[(sub_m << 5) | l_id] = make_v13_h2_a_frag_lane<3, 0>(
                                s_cur_X, bank_ptr(s_dp_bank), s_init_p[0],
                                tb32 + (sub_m << 4), sub_m, cur_nt,
                                q_idx, t_rel, s_cur_mode, l_id, true);
                        }
                        __syncthreads();

                        const uint2* dp_in  = bank_ptr(s_dp_bank);
                        uint2*       dp_out = bank_ptr(s_dp_bank ^ 1u);
                        const uint2  af0 = s_a_flat[lane_id], af1 = s_a_flat[32u | lane_id];
                        const uint32_t gw = (blockIdx.x * 32u) + warp_id, tw = gridDim.x * 32u;
                        uint32_t* bp_lane_step = nullptr;
                        if (write_bp) {
                            const uint32_t bt32 = (tb32 + 32u <= cur_nt) ? 32u : (cur_nt - tb32);
                            const uint32_t sr   = (uint32_t)(t - s_cur_bp_t0);
                            uint8_t* sp = v13_batch_step_ptr<3>(args.bp, tb32, bt32, s_cur_alloc_steps, s_cur_min_pack_bt, sr, false);
                            bp_lane_step = reinterpret_cast<uint32_t*>(sp) + (t_in << 3) + g;
                        }

                        #pragma unroll 1
                        for (uint32_t d_hi = gw; d_hi < (N_STATES >> 3); d_hi += tw) {
                            const uint32_t d_base = d_hi << 3;
                            const uint32_t* lut_p = g_q7x_lut_pre4 + (d_base | g);
                            const uint2*    dp_p  = dp_in + (size_t)d_hi * 8u + g;
                            constexpr size_t DP_STEP = (size_t)(1u << 14) * 8u;
                            uint32_t best01_0 = HMAX2, best23_0 = HMAX2, bk01_0 = 0u, bk23_0 = 0u;
                            uint32_t best01_1 = HMAX2, best23_1 = HMAX2, bk01_1 = 0u, bk23_1 = 0u;
                            #pragma unroll 1
                            for (uint32_t a = 0u; a < 8u; ++a) {
                                const uint2 dp = ld_cg_u64(dp_p); dp_p += DP_STEP;
                                const uint32_t p = load_b ? __ldg(lut_p) : 0u; lut_p += (1u << 17);
                                const uint32_t b0 = decode_pre4_b0(p, load_b, perm_sel, s_b0_off);
                                uint32_t d0, d1, d2, d3;
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp.x, dp.x, 0x1010), __byte_perm(dp.x, dp.x, 0x3232));
                                mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0, __byte_perm(dp.y, dp.y, 0x1010), __byte_perm(dp.y, dp.y, 0x3232));
                                const uint32_t ks = (a << 16) | a;
                                h2_argmin_update(d0, best01_0, bk01_0, ks); h2_argmin_update(d1, best23_0, bk23_0, ks);
                                h2_argmin_update(d2, best01_1, bk01_1, ks); h2_argmin_update(d3, best23_1, bk23_1, ks);
                            }
                            st_cg_u64(&dp_out[(size_t)(d_base + n0) * 8u + g], make_uint2(__byte_perm(best01_0, best23_0, 0x5410), __byte_perm(best01_1, best23_1, 0x5410)));
                            st_cg_u64(&dp_out[(size_t)(d_base + n1) * 8u + g], make_uint2(__byte_perm(best01_0, best23_0, 0x7632), __byte_perm(best01_1, best23_1, 0x7632)));
                            if (write_bp) {
                                flush_bp_v13_pack24_fast(bp_lane_step, d_hi, bk01_0, bk23_0, bk01_1, bk23_1, t_in, pol_ef);
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        if (tid == 0u) s_dp_bank = s_dp_bank ^ 1u;
                        __syncthreads();
                    }
                } else {
                    // --- M=16 Small-Batch B=3 (rem <= 16: 8 MiB u1 DP, 32 KiB XOR-swizzled SMEM, 1 HMMA/LUT!) ---
                    uint32_t* const s_dp_a = reinterpret_cast<uint32_t*>(s_dyn_smem);
                    uint32_t* const s_dp_b = s_dp_a + 4096u;

                    #pragma unroll 1
                    for (; t + 2 < s_cur_t_lim; t += 3) {
                        const uint32_t cur_nt = s_cur_n_tiles;
                        const uint32_t tb32   = s_tile_base;
                        const uint32_t bt32   = cur_nt - tb32;
                        const int      t_rel  = t - s_cur_t_start;
                        if (tid < 96u) {
                            const uint32_t st_off = tid >> 5, l_id = tid & 31u;
                            const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
                            s_a_flat[(st_off << 5) | l_id] = make_v13_h2_a_frag_lane<3, 1>(
                                s_cur_X, bank_ptr(s_dp_bank), s_init_p[0],
                                tb32, 0u, cur_nt, q_idx, t_rel, s_cur_mode, l_id, (st_off == 0u));
                        }
                        __syncthreads();

                        const uint32_t* dp_in  = reinterpret_cast<const uint32_t*>(bank_ptr(s_dp_bank));
                        uint32_t*       dp_out = reinterpret_cast<uint32_t*>(bank_ptr(s_dp_bank ^ 1u));

                        #pragma unroll 1
                        for (uint32_t x_lo = blockIdx.x; x_lo < 256u; x_lo += gridDim.x) {
                            #pragma unroll
                            for (int st = 0; st < 3; ++st) {
                                const uint2 af0 = s_a_flat[(st << 5) | lane_id];
                                const uint32_t w_hi = warp_id >> 2;
                                const bool write_bp = (t + st >= s_cur_bp_t0);
                                uint8_t* sp = write_bp
                                    ? v13_batch_step_ptr<3>(args.bp, tb32, bt32, s_cur_alloc_steps, s_cur_min_pack_bt, (uint32_t)(t + st - s_cur_bp_t0), false)
                                    : nullptr;

                                #pragma unroll 1
                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                    const uint32_t w_lo   = ((warp_id & 3u) << 1) | sub;
                                    const uint32_t d_base = (st == 0) ? ((w_hi << 14) | (w_lo << 11) | (x_lo << 3))
                                                          : (st == 1) ? ((w_hi << 14) | (x_lo << 6) | (w_lo << 3))
                                                                      : ((x_lo << 9) | (w_hi << 6) | (w_lo << 3));
                                    const uint32_t s0_b   = (w_hi << 11) | (w_lo << 8) | x_lo;
                                    const uint32_t* lut_p = g_q7x_lut_pre4 + (d_base | g);
                                    const uint32_t* dp_p  = dp_in + (size_t)s0_b * 8u + g;
                                    const uint32_t  s_row0 = (w_hi << 3) | w_lo;
                                    uint32_t        sdp_i  = (s_row0 << 3) | (g ^ (s_row0 & 7u));
                                    constexpr size_t DP_STEP = (size_t)(1u << 14) * 8u;

                                    auto load_dp = [&]() -> uint32_t {
                                        if (st == 0)      { uint32_t v = ld_cg_u32(dp_p); dp_p += DP_STEP; return v; }
                                        else if (st == 1) { uint32_t v = s_dp_a[sdp_i]; sdp_i += 512u; return v; }
                                        else              { uint32_t v = s_dp_b[sdp_i]; sdp_i += 512u; return v; }
                                    };
                                    auto load_lut = [&]() -> uint32_t {
                                        uint32_t v = load_b ? __ldg(lut_p) : 0u; lut_p += (1u << 17); return v;
                                    };

                                    uint32_t dp0 = load_dp(), dp1;
                                    uint32_t p0 = load_lut(), p1;
                                    uint32_t best01, best23, bk01 = 0u, bk23 = 0u;

                                    dp1 = load_dp(); p1 = load_lut();
                                    {
                                        uint32_t b0 = decode_pre4_b0(p0, load_b, perm_sel, s_b0_off);
                                        mma_m16n8k8_f16_f16(best01, best23, af0.x, af0.y, b0, __byte_perm(dp0, dp0, 0x1010), __byte_perm(dp0, dp0, 0x3232));
                                    }
                                    dp0 = load_dp(); p0 = load_lut();
                                    {
                                        uint32_t b0 = decode_pre4_b0(p1, load_b, perm_sel, s_b0_off), d0, d1;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp1, dp1, 0x1010), __byte_perm(dp1, dp1, 0x3232));
                                        h2_argmin_update(d0, best01, bk01, 0x00010001u); h2_argmin_update(d1, best23, bk23, 0x00010001u);
                                    }
                                    #pragma unroll 1
                                    for (uint32_t ks = 0x00020002u; ks < 0x00060006u; ks += 0x00020002u) {
                                        dp1 = load_dp(); p1 = load_lut();
                                        {
                                            uint32_t b0 = decode_pre4_b0(p0, load_b, perm_sel, s_b0_off), d0, d1;
                                            mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp0, dp0, 0x1010), __byte_perm(dp0, dp0, 0x3232));
                                            h2_argmin_update(d0, best01, bk01, ks); h2_argmin_update(d1, best23, bk23, ks);
                                        }
                                        dp0 = load_dp(); p0 = load_lut();
                                        {
                                            uint32_t b0 = decode_pre4_b0(p1, load_b, perm_sel, s_b0_off), d0, d1;
                                            mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp1, dp1, 0x1010), __byte_perm(dp1, dp1, 0x3232));
                                            const uint32_t ks1 = ks + 0x00010001u;
                                            h2_argmin_update(d0, best01, bk01, ks1); h2_argmin_update(d1, best23, bk23, ks1);
                                        }
                                    }
                                    dp1 = load_dp(); p1 = load_lut();
                                    {
                                        uint32_t b0 = decode_pre4_b0(p0, load_b, perm_sel, s_b0_off), d0, d1;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp0, dp0, 0x1010), __byte_perm(dp0, dp0, 0x3232));
                                        h2_argmin_update(d0, best01, bk01, 0x00060006u); h2_argmin_update(d1, best23, bk23, 0x00060006u);
                                    }
                                    {
                                        uint32_t b0 = decode_pre4_b0(p1, load_b, perm_sel, s_b0_off), d0, d1;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp1, dp1, 0x1010), __byte_perm(dp1, dp1, 0x3232));
                                        h2_argmin_update(d0, best01, bk01, 0x00070007u); h2_argmin_update(d1, best23, bk23, 0x00070007u);
                                    }

                                    const uint32_t r0 = __byte_perm(best01, best23, 0x5410);
                                    const uint32_t r1 = __byte_perm(best01, best23, 0x7632);
                                    const uint32_t m_b = (w_hi << 6) | (w_lo << 3);
                                    if (st == 0)      { s_dp_a[swiz_col(m_b + n0, g)] = r0; s_dp_a[swiz_col(m_b + n1, g)] = r1; }
                                    else if (st == 1) { s_dp_b[swiz_col(m_b + n0, g)] = r0; s_dp_b[swiz_col(m_b + n1, g)] = r1; }
                                    else              { st_cg_u32(&dp_out[(size_t)(d_base + n0) * 8u + g], r0); st_cg_u32(&dp_out[(size_t)(d_base + n1) * 8u + g], r1); }

                                    if (write_bp) {
                                        flush_bp_v13_planar_m16_n8<3>(sp, bt32, d_base >> 3, bk01, bk23, g, t_in, pol_ef);
                                    }
                                }
                                __syncthreads();
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        if (tid == 0u) s_dp_bank = s_dp_bank ^ 1u;
                        __syncthreads();
                    }

                    // 1-step tail for M=16 (t=57 in Phase C cone!)
                    #pragma unroll 1
                    for (; t < s_cur_t_lim; ++t) {
                        const uint32_t cur_nt = s_cur_n_tiles;
                        const uint32_t tb32   = s_tile_base;
                        const uint32_t bt32   = cur_nt - tb32;
                        const bool write_bp   = (t >= s_cur_bp_t0);
                        const int  t_rel      = t - s_cur_t_start;
                        if (tid < 32u) {
                            const uint32_t q_idx = (uint32_t)(t + s_cur_offset) & 63u;
                            s_a_flat[tid] = make_v13_h2_a_frag_lane<3, 1>(
                                s_cur_X, bank_ptr(s_dp_bank), s_init_p[0],
                                tb32, 0u, cur_nt, q_idx, t_rel, s_cur_mode, tid, true);
                        }
                        __syncthreads();

                        const uint32_t* dp_in  = reinterpret_cast<const uint32_t*>(bank_ptr(s_dp_bank));
                        uint32_t*       dp_out = reinterpret_cast<uint32_t*>(bank_ptr(s_dp_bank ^ 1u));
                        const uint2     af0    = s_a_flat[lane_id];
                        const uint32_t  gw     = (blockIdx.x * 32u) + warp_id, tw = gridDim.x * 32u;
                        uint8_t* sp = write_bp
                            ? v13_batch_step_ptr<3>(args.bp, tb32, bt32, s_cur_alloc_steps, s_cur_min_pack_bt, (uint32_t)(t - s_cur_bp_t0), false)
                            : nullptr;

                        #pragma unroll 1
                        for (uint32_t d_hi = gw; d_hi < (N_STATES >> 3); d_hi += tw) {
                            const uint32_t d_base = d_hi << 3;
                            const uint32_t* lut_p = g_q7x_lut_pre4 + (d_base | g);
                            const uint32_t* dp_p  = dp_in + (size_t)d_hi * 8u + g;
                            constexpr size_t DP_STEP = (size_t)(1u << 14) * 8u;
                            uint32_t best01 = HMAX2, best23 = HMAX2, bk01 = 0u, bk23 = 0u;
                            #pragma unroll 1
                            for (uint32_t a = 0u; a < 8u; ++a) {
                                const uint32_t dp = ld_cg_u32(dp_p); dp_p += DP_STEP;
                                const uint32_t p  = load_b ? __ldg(lut_p) : 0u; lut_p += (1u << 17);
                                const uint32_t b0 = decode_pre4_b0(p, load_b, perm_sel, s_b0_off);
                                uint32_t d0, d1;
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, __byte_perm(dp, dp, 0x1010), __byte_perm(dp, dp, 0x3232));
                                const uint32_t ks = (a << 16) | a;
                                h2_argmin_update(d0, best01, bk01, ks); h2_argmin_update(d1, best23, bk23, ks);
                            }
                            st_cg_u32(&dp_out[(size_t)(d_base + n0) * 8u + g], __byte_perm(best01, best23, 0x5410));
                            st_cg_u32(&dp_out[(size_t)(d_base + n1) * 8u + g], __byte_perm(best01, best23, 0x7632));
                            if (write_bp) {
                                flush_bp_v13_planar_m16_n8<3>(sp, bt32, d_hi, bk01, bk23, g, t_in, pol_ef);
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        if (tid == 0u) s_dp_bank = s_dp_bank ^ 1u;
                        __syncthreads();
                    }
                }
            }
            // ================================================================
            // WIDTH B == 4: W<=3 M=16 (cur_nt<=48) + XOR-Swizzled W<=2 M=32 (>48)
            // ================================================================
            else if constexpr (B == 4) {
                constexpr uint32_t EDGE_SH  = 16u;
                constexpr uint32_t PREV_SH  = 12u;
                constexpr uint32_t DP_STEP  = (1u << PREV_SH) * 8u;
                constexpr uint32_t LUT_STEP = 1u << EDGE_SH;
                constexpr uint32_t KS_LAST1 = 15u * 0x00010001u;

                const uint32_t half_cta = warp_id >> 4;
                const uint32_t w_idx    = warp_id & 15u;

                if (s_wave_dp_mode == 5) {
                    // --- V14 B=4 W<=2 x 64t Xpose-64 3-Slice QMMA.16816 (isolated __noinline__, 0 spills, midpoint 4-bit!) ---
                    constexpr bool  USE_B2_B4 = (V14_B4_B2 != 0);
                    uint32_t* const s_b4      = reinterpret_cast<uint32_t*>(s_a_flat); // 1024 u32 = 4096 B!
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const int      t_rel   = t - s_cur_t_start;
                        const uint32_t W_loc   = (uint32_t)s_W_wave;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const uint32_t tb_l    = s_tile_base;
                        const int      bp_t0_l = s_cur_bp_t0;
                        if (tid < W_loc * 512u) {
                            const uint32_t w_l   = tid >> 9;
                            const uint32_t st_o  = (tid >> 8) & 1u;
                            const uint32_t tg    = (tid >> 5) & 7u;
                            const uint32_t l_id  = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            s_b4[tid] = make_v14_b_frag<USE_B2_B4>(
                                s_cur_X, g_e2m6_mq[mq_in], tb_l + (w_l << 6) + (tg << 3), (w_l << 6) + (tg << 3),
                                cur_nt, q_idx, t_rel, l_id, (st_o == 0u));
                        }
                        if (tid < W_loc) {
                            const uint32_t tb_s = tb_l + (tid << 6);
                            const uint32_t bt_s = (tb_s < cur_nt) ? ((tb_s + 64u <= cur_nt) ? 64u : (cur_nt - tb_s)) : 0u;
                            const bool     ho   = (bt_s <= 32u);
                            const size_t   str  = ho ? ((size_t)N_STATES * 16u) : ((size_t)N_STATES * 32u);
                            uint8_t* const bp_b = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES;
                            s_bp_pack[tid]  = ho ? 1u : 0u;
                            s_bp_sp[0][tid] = (bt_s && t >= bp_t0_l)     ? (bp_b + (size_t)(t - bp_t0_l)     * str) : nullptr;
                            s_bp_sp[1][tid] = (bt_s && t + 1 >= bp_t0_l) ? (bp_b + (size_t)(t + 1 - bp_t0_l) * str) : nullptr;
                        }
                        if (tid < 128u) s_lm_mq[tid] = 255u;
                        if (blockIdx.x == 0u && tid < 128u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();

#if V14_XPOSE_B4
                        v14_b4_sweep_2s<USE_B2_B4>(
                            bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                            s_b4, s_n2_e4, s_lm_mq, s_bp_sp, s_bp_pack, W_loc, pol_el, pol_ef);
#endif

                        __syncthreads();
                        if (tid < W_loc * 64u) atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 3) {
                    // --- V16 Isolated __noinline__ B=4 W<=2 x 64t E2M6 2-step (0 remat, 0 spills, SHFL.BFLY 2!) ---
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const int t_rel        = t - s_cur_t_start;
                        const uint32_t W_loc   = (uint32_t)s_W_wave;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const uint32_t tb_l    = s_tile_base;
                        const int      bp_t0_l = s_cur_bp_t0;
                        const uint8_t* const t_cuts_b4 = (s_wave_is_biwava != 0u) ? g_wava_cache[s_active_slot_idx].tile_cut : nullptr;
                        if (tid < W_loc * 256u) {
                            const uint32_t w_l    = tid >> 8;
                            const uint32_t st_off = (tid >> 7) & 1u;
                            const uint32_t sub_m  = (tid >> 5) & 3u;
                            const uint32_t l_id   = tid & 31u;
                            const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
#if W11_MMA_B4
                            s_a_flat[(w_l << 8) | (st_off << 7) | (sub_m << 5) | l_id] = (W13_PHA_TURBO != 0)
                                ? w13_build_a_scaled_e4(s_cur_X, tb_l + (w_l << 6) + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts_b4)
                                : w11_build_a_scaled_e4(s_cur_X, tb_l + (w_l << 6) + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts_b4);
#elif V18_QMMA_B4
                            s_a_flat[(w_l << 8) | (st_off << 7) | (sub_m << 5) | l_id] = v18_build_a_e4_nt<4>(
                                s_cur_X, g_e2m6_mq[mq_in],
                                tb_l + (w_l << 6) + (sub_m << 4), (w_l << 6) + (sub_m << 4), cur_nt,
                                q_idx, t_rel, l_id, (st_off == 0u), 0.0f, (st_off == 0u) ? 0.0f : 0.5f, t_cuts_b4);
#else
                            s_a_flat[(w_l << 8) | (st_off << 7) | (sub_m << 5) | l_id] = make_v13_a_e2m6<B>(
                                s_cur_X, g_e2m6_mq[mq_in],
                                tb_l + (w_l << 6) + (sub_m << 4), (w_l << 6) + (sub_m << 4), cur_nt,
                                q_idx, t_rel, l_id, (st_off == 0u), false, t_cuts_b4);
#endif
                        }
#if W11_MMA_B4
                        else if (tid >= 512u && tid < 512u + W_loc * 64u) {
                            const uint32_t idx   = tid - 512u;
                            const uint32_t w_l   = idx >> 6;
                            const uint32_t st_o  = (idx >> 5) & 1u;
                            const uint32_t sub_m = (idx >> 3) & 3u;
                            const uint32_t g_i   = idx & 7u;
                            w11_build_2s_shifts_pair<4, (W11_B4_ST1_STAMP != 0)>(
                                s_w11_sh_b4, s_cur_X, g_e2m6_mq[mq_in],
                                tb_l + (w_l << 6), (w_l << 6), cur_nt,
                                (uint32_t)(t + s_cur_offset) & 63u,
                                (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                t_rel, st_o, idx, sub_m, g_i, t_cuts_b4);
                        }
#endif
                        if (tid < W_loc * 2u) {
                            const uint32_t tb_s  = tb_l + (tid << 5);
                            const uint32_t bt_s  = (tb_s < cur_nt) ? ((tb_s + 32u <= cur_nt) ? 32u : (cur_nt - tb_s)) : 0u;
                            const uint32_t mpb_l = s_cur_min_pack_bt;
                            const uint32_t as_l  = s_cur_alloc_steps;
                            s_bp_bt[tid]    = bt_s;
                            s_bp_pack[tid]  = (bt_s >= mpb_l) ? 1u : 0u;
                            s_bp_sp[0][tid] = (bt_s && t >= bp_t0_l)
                                ? v13_batch_step_ptr<4>(args.bp, tb_s, bt_s, as_l, mpb_l, (uint32_t)(t - bp_t0_l), false) : nullptr;
                            s_bp_sp[1][tid] = (bt_s && t + 1 >= bp_t0_l)
                                ? v13_batch_step_ptr<4>(args.bp, tb_s, bt_s, as_l, mpb_l, (uint32_t)(t + 1 - bp_t0_l), false) : nullptr;
                        }
                        if (tid < 128u) s_lm_mq[tid] = 255u;
                        if (blockIdx.x == 0u && tid < 128u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();

#if W11_MMA_B4
                        if constexpr (W13_PHA_TURBO != 0) {
                            w13_b4_qmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt, W_loc);
                        } else if constexpr (W12_L2_PIN_B4 != 0 || W12_DP_LD_POLICY != 0) {
                            w12_b4_qmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt, W_loc);
                        } else {
                            w11_b4_qmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                                s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt, W_loc);
                        }
#elif V18_QMMA_B4
                        v18_nt_b4_qmma_fwd_2s(
                            bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                            s_a_flat, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt, W_loc);
#else
                        v16_b4_hmma_fwd_2s(
                            bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                            s_a_flat, s_c7, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt, W_loc, pol_el, pol_ef);
#endif

                        if constexpr (!(W11_MMA_B4 != 0 && W13_PHA_TURBO != 0 && W13_FAST_BARRIER != 0)) {
                            __syncthreads();
                        }
                        if (tid < W_loc * 64u) {
                            if constexpr (W13_PHA_TURBO != 0) w13_red_min_global(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                            else                              atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                        }
                        if constexpr (W13_PHA_TURBO != 0) w13_grid_barrier(args.barrier, s_barrier_exp);
                        else                              grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t mq_nxt = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = mq_nxt;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 10) {
                    // --- W12 L2-Pinned B=4 M=32 Zero-PRMT 2-Step QMMA.16816 (2 MiB/bank x 3 = 6 MiB L2!) ---
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;
                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const int      t_rel   = t - s_cur_t_start;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const uint32_t tb_l    = s_tile_base;
                        const int      bp_t0_l = s_cur_bp_t0;
                        const uint8_t* const t_cuts_b4 = (s_wave_is_biwava != 0u) ? g_wava_cache[s_active_slot_idx].tile_cut : nullptr;
                        if (tid < 128u) {
                            const uint32_t st_off = tid >> 6;
                            const uint32_t sub_m  = (tid >> 5) & 1u;
                            const uint32_t l_id   = tid & 31u;
                            const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
                            s_a_flat[(st_off << 7) | (sub_m << 5) | l_id] = w11_build_a_scaled_e4(
                                s_cur_X, tb_l + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts_b4);
                        } else if (tid >= 512u && tid < 544u) {
                            const uint32_t idx   = tid - 512u;
                            const uint32_t st_o  = idx >> 4;
                            const uint32_t sub_m = (idx >> 3) & 1u;
                            const uint32_t g_i   = idx & 7u;
                            w11_build_2s_shifts_pair<4, (W11_B4_ST1_STAMP != 0)>(
                                s_w11_sh_b4, s_cur_X, g_e2m6_mq[mq_in],
                                tb_l, 0u, cur_nt,
                                (uint32_t)(t + s_cur_offset) & 63u,
                                (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                t_rel, st_o, (st_o << 5) | (sub_m << 3) | g_i, sub_m, g_i, t_cuts_b4);
                        }
                        if (tid == 0u) {
                            const uint32_t bt_s  = (tb_l + 32u <= cur_nt) ? 32u : (cur_nt - tb_l);
                            const uint32_t mpb_l = s_cur_min_pack_bt;
                            const uint32_t as_l  = s_cur_alloc_steps;
                            s_bp_bt[0]    = bt_s;
                            s_bp_pack[0]  = (bt_s >= mpb_l) ? 1u : 0u;
                            s_bp_sp[0][0] = (bt_s && t >= bp_t0_l)
                                ? v13_batch_step_ptr<4>(args.bp, tb_l, bt_s, as_l, mpb_l, (uint32_t)(t - bp_t0_l), false) : nullptr;
                            s_bp_sp[1][0] = (bt_s && t + 1 >= bp_t0_l)
                                ? v13_batch_step_ptr<4>(args.bp, tb_l, bt_s, as_l, mpb_l, (uint32_t)(t + 1 - bp_t0_l), false) : nullptr;
                        }
                        if (tid < 32u) s_lm_mq[tid] = 255u;
                        if (blockIdx.x == 0u && tid < 32u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();
#if W11_MMA_B4 && (W12_L2_PIN_B4 != 0)
                        w12_b4_m32_fwd_2s(
                            reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk)),
                            reinterpret_cast<uint32_t*>(bank_ptr(dp_bk ^ 1u)),
                            reinterpret_cast<uint4*>(s_dyn_smem),
                            s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, s_bp_pack, s_bp_bt);
#endif
                        __syncthreads();
                        if (tid < 32u) atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t mq_nxt = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = mq_nxt;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_cur_b4_m16 != 0u) {
                    // --- B=4 M=16 W<=3: 16 KiB XOR-swizzled SMEM, <=12 MiB u1 DP, 100% SM bal at W=3! ---
                    uint32_t* const s_mid_ptr = reinterpret_cast<uint32_t*>(s_dyn_smem) + (size_t)half_cta * 2048u;

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const int t_rel = t - s_cur_t_start;
                        const uint32_t W_loc = (uint32_t)s_W_wave;
                        if (tid < W_loc * 64u) {
                            const uint32_t w_l    = tid >> 6;
                            const uint32_t st_off = (tid >> 5) & 1u;
                            const uint32_t l_id   = tid & 31u;
                            const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
                            const uint32_t* dp_in_w = reinterpret_cast<const uint32_t*>(bank_ptr(s_dp_bank))
                                                    + (size_t)w_l * (size_t)N_STATES * 8u;
                            s_a_flat[(w_l * 2u + st_off) * 32u + l_id] = make_v13_h2_a_frag_lane<4, 1>(
                                s_cur_X, dp_in_w, s_init_p[w_l],
                                s_tile_base + w_l * 16u, 0u, s_cur_n_tiles,
                                q_idx, t_rel, s_cur_mode, l_id, (st_off == 0u));
                        }
                        __syncthreads();

                        const uint32_t total_items = W_loc * 128u;
                        const uint32_t* dp_in_base  = reinterpret_cast<const uint32_t*>(bank_ptr(s_dp_bank));
                        uint32_t*       dp_out_base = reinterpret_cast<uint32_t*>(bank_ptr(s_dp_bank ^ 1u));

                        #pragma unroll 1
                        for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
                            const uint32_t w_l  = item >> 7;
                            const uint32_t x_lo = ((item & 127u) << 1) | half_cta;

                            #pragma unroll
                            for (int st = 0; st < 2; ++st) {
                                const uint32_t* dp_in_w = dp_in_base + (size_t)w_l * (size_t)N_STATES * 8u;
                                const uint2 af0 = s_a_flat[(w_l * 2u + (uint32_t)st) * 32u + lane_id];
                                const uint32_t db0 = (st == 0) ? ((w_idx << 12) | (x_lo << 4)) : ((x_lo << 8) | (w_idx << 4));
                                uint32_t e_idx  = db0 | g;
                                uint32_t dp_idx = (st == 0) ? (((w_idx << 8) | x_lo) * 8u + g)
                                                            : ((w_idx << 3) | (g ^ (w_idx & 7u)));
                                auto load_dp = [&]() -> uint32_t {
                                    if (st == 0) { uint32_t v = ld_cg_u32(&dp_in_w[dp_idx]); dp_idx += DP_STEP; return v; }
                                    else         { uint32_t v = s_mid_ptr[dp_idx]; dp_idx += 128u; return v; }
                                };

                                uint32_t dp = load_dp();
                                uint32_t pa = load_b ? __ldg(&g_q7x_lut_pre4[e_idx]) : 0u;
                                uint32_t pb = load_b ? __ldg(&g_q7x_lut_pre4[e_idx + 8u]) : 0u;
                                e_idx += LUT_STEP;
                                uint32_t b01_a = HMAX2, b23_a = HMAX2, k01_a = 0u, k23_a = 0u;
                                uint32_t b01_b = HMAX2, b23_b = HMAX2, k01_b = 0u, k23_b = 0u;

                                #pragma unroll 1
                                for (uint32_t ks = 0u; ks < KS_LAST1; ks += 0x00010001u) {
                                    uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                    pa = load_b ? __ldg(&g_q7x_lut_pre4[e_idx]) : 0u;
                                    uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                                    dp = load_dp();
                                    uint32_t d0, d1;
                                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                                    uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                    pb = load_b ? __ldg(&g_q7x_lut_pre4[e_idx + 8u]) : 0u; e_idx += LUT_STEP;
                                    h2_argmin_update(d0, b01_a, k01_a, ks); h2_argmin_update(d1, b23_a, k23_a, ks);
                                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                                    h2_argmin_update(d0, b01_b, k01_b, ks); h2_argmin_update(d1, b23_b, k23_b, ks);
                                }
                                {
                                    uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                    uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                    uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                                    uint32_t d0, d1;
                                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                                    h2_argmin_update(d0, b01_a, k01_a, KS_LAST1); h2_argmin_update(d1, b23_a, k23_a, KS_LAST1);
                                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                                    h2_argmin_update(d0, b01_b, k01_b, KS_LAST1); h2_argmin_update(d1, b23_b, k23_b, KS_LAST1);
                                }

                                const uint32_t db1 = db0 | 8u;
                                const uint32_t r0a = __byte_perm(b01_a, b23_a, 0x5410), r1a = __byte_perm(b01_a, b23_a, 0x7632);
                                const uint32_t r0b = __byte_perm(b01_b, b23_b, 0x5410), r1b = __byte_perm(b01_b, b23_b, 0x7632);
                                if (st == 0) {
                                    const uint32_t mb = w_idx << 4;
                                    s_mid_ptr[swiz_col(mb + n0,      g)] = r0a; s_mid_ptr[swiz_col(mb + n1,      g)] = r1a;
                                    s_mid_ptr[swiz_col(mb + 8u + n0, g)] = r0b; s_mid_ptr[swiz_col(mb + 8u + n1, g)] = r1b;
                                } else {
                                    uint32_t* dp_out_w = dp_out_base + (size_t)w_l * (size_t)N_STATES * 8u;
                                    st_cg_u32(&dp_out_w[(size_t)(db0 + n0) * 8u + g], r0a);
                                    st_cg_u32(&dp_out_w[(size_t)(db0 + n1) * 8u + g], r1a);
                                    st_cg_u32(&dp_out_w[(size_t)(db1 + n0) * 8u + g], r0b);
                                    st_cg_u32(&dp_out_w[(size_t)(db1 + n1) * 8u + g], r1b);
                                }
                                if (t + st >= s_cur_bp_t0) {
                                    const uint32_t tb16 = s_tile_base + w_l * 16u;
                                    const uint32_t nt_l = s_cur_n_tiles;
                                    const uint32_t bt16 = (tb16 + 16u <= nt_l) ? 16u : (nt_l - tb16);
                                    const uint32_t sr   = (uint32_t)(t + st - s_cur_bp_t0);
                                    const uint32_t mpb  = s_cur_min_pack_bt;
                                    uint8_t* sp = v13_batch_step_ptr<4>(args.bp, tb16, bt16, s_cur_alloc_steps, mpb, sr, true);
                                    if (bt16 >= mpb) {
                                        flush_bp_v13_pack16_m16_n16_b4_cs(sp, db0 >> 4, k01_a, k23_a, k01_b, k23_b, lane_id, pol_ef);
                                    } else {
                                        flush_bp_v13_planar_m16_n8<4>(sp, bt16, db0 >> 3, k01_a, k23_a, g, t_in, pol_ef);
                                        flush_bp_v13_planar_m16_n8<4>(sp, bt16, db1 >> 3, k01_b, k23_b, g, t_in, pol_ef);
                                    }
                                }
                                __syncthreads();
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        if (tid == 0u) s_dp_bank = s_dp_bank ^ 1u;
                        __syncthreads();
                    }
                } else {
                    // --- B=4 M=32 W<=2: 32 KiB XOR-swizzled SMEM, 16 MiB u2 DP! ---
                    uint2* const s_mid_ptr = s_dyn_smem + (size_t)half_cta * 2048u;

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const int t_rel = t - s_cur_t_start;
                        const uint32_t W_loc = (uint32_t)s_W_wave;
                        if (tid < W_loc * 128u) {
                            const uint32_t w_l    = tid >> 7;
                            const uint32_t st_off = (tid >> 6) & 1u;
                            const uint32_t sub_m  = (tid >> 5) & 1u;
                            const uint32_t l_id   = tid & 31u;
                            const uint32_t q_idx  = (uint32_t)(t + (int)st_off + s_cur_offset) & 63u;
                            s_a_flat[(w_l << 7) | (st_off << 6) | (sub_m << 5) | l_id] = make_v13_h2_a_frag_lane<4, 0>(
                                s_cur_X, bank_ptr(s_dp_bank) + (size_t)w_l * (size_t)N_STATES * 8u, s_init_p[w_l],
                                s_tile_base + w_l * 32u + (sub_m << 4), sub_m, s_cur_n_tiles,
                                q_idx, t_rel, s_cur_mode, l_id, (st_off == 0u));
                        }
                        __syncthreads();

                        const uint32_t total_items = W_loc * 128u;
                        const uint2* dp_in_base  = bank_ptr(s_dp_bank);
                        uint2*       dp_out_base = bank_ptr(s_dp_bank ^ 1u);

                        #pragma unroll 1
                        for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
                            const uint32_t w_l  = item >> 7;
                            const uint32_t x_lo = ((item & 127u) << 1) | half_cta;

                            #pragma unroll
                            for (int st = 0; st < 2; ++st) {
                                const uint2* dp_in_w = dp_in_base + (size_t)w_l * (size_t)N_STATES * 8u;
                                const uint2 af0 = s_a_flat[(w_l << 7) | ((uint32_t)st << 6) | lane_id];
                                const uint2 af1 = s_a_flat[(w_l << 7) | ((uint32_t)st << 6) | 32u | lane_id];
                                const uint32_t db0 = (st == 0) ? ((w_idx << 12) | (x_lo << 4)) : ((x_lo << 8) | (w_idx << 4));
                                uint32_t e_idx  = db0 | g;
                                uint32_t dp_idx = (st == 0) ? (((w_idx << 8) | x_lo) * 8u + g)
                                                            : ((w_idx << 3) | (g ^ (w_idx & 7u)));
                                auto load_dp = [&]() -> uint2 {
                                    if (st == 0) { uint2 v = ld_cg_u64(&dp_in_w[dp_idx]); dp_idx += DP_STEP; return v; }
                                    else         { uint2 v = s_mid_ptr[dp_idx]; dp_idx += 128u; return v; }
                                };

                                uint2 dp = load_dp();
                                uint32_t pa = load_b ? __ldg(&g_q7x_lut_pre4[e_idx]) : 0u;
                                uint32_t pb = load_b ? __ldg(&g_q7x_lut_pre4[e_idx + 8u]) : 0u;
                                e_idx += LUT_STEP;
                                uint32_t b01_0a = HMAX2, b23_0a = HMAX2, k01_0a = 0u, k23_0a = 0u;
                                uint32_t b01_1a = HMAX2, b23_1a = HMAX2, k01_1a = 0u, k23_1a = 0u;
                                uint32_t b01_0b = HMAX2, b23_0b = HMAX2, k01_0b = 0u, k23_0b = 0u;
                                uint32_t b01_1b = HMAX2, b23_1b = HMAX2, k01_1b = 0u, k23_1b = 0u;

                                #pragma unroll 1
                                for (uint32_t ks = 0u; ks < KS_LAST1; ks += 0x00010001u) {
                                    uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                    pa = load_b ? __ldg(&g_q7x_lut_pre4[e_idx]) : 0u;
                                    uint32_t c01_0 = __byte_perm(dp.x, dp.x, 0x1010), c23_0 = __byte_perm(dp.x, dp.x, 0x3232);
                                    uint32_t c01_1 = __byte_perm(dp.y, dp.y, 0x1010), c23_1 = __byte_perm(dp.y, dp.y, 0x3232);
                                    dp = load_dp();
                                    uint32_t d0, d1, d2, d3;
                                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01_0, c23_0);
                                    mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0a, c01_1, c23_1);
                                    uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                    pb = load_b ? __ldg(&g_q7x_lut_pre4[e_idx + 8u]) : 0u; e_idx += LUT_STEP;
                                    h2_argmin_update(d0, b01_0a, k01_0a, ks); h2_argmin_update(d1, b23_0a, k23_0a, ks);
                                    h2_argmin_update(d2, b01_1a, k01_1a, ks); h2_argmin_update(d3, b23_1a, k23_1a, ks);
                                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01_0, c23_0);
                                    mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0b, c01_1, c23_1);
                                    h2_argmin_update(d0, b01_0b, k01_0b, ks); h2_argmin_update(d1, b23_0b, k23_0b, ks);
                                    h2_argmin_update(d2, b01_1b, k01_1b, ks); h2_argmin_update(d3, b23_1b, k23_1b, ks);
                                }
                                {
                                    uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                    uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                    uint32_t c01_0 = __byte_perm(dp.x, dp.x, 0x1010), c23_0 = __byte_perm(dp.x, dp.x, 0x3232);
                                    uint32_t c01_1 = __byte_perm(dp.y, dp.y, 0x1010), c23_1 = __byte_perm(dp.y, dp.y, 0x3232);
                                    uint32_t d0, d1, d2, d3;
                                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01_0, c23_0);
                                    mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0a, c01_1, c23_1);
                                    h2_argmin_update(d0, b01_0a, k01_0a, KS_LAST1); h2_argmin_update(d1, b23_0a, k23_0a, KS_LAST1);
                                    h2_argmin_update(d2, b01_1a, k01_1a, KS_LAST1); h2_argmin_update(d3, b23_1a, k23_1a, KS_LAST1);
                                    mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01_0, c23_0);
                                    mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0b, c01_1, c23_1);
                                    h2_argmin_update(d0, b01_0b, k01_0b, KS_LAST1); h2_argmin_update(d1, b23_0b, k23_0b, KS_LAST1);
                                    h2_argmin_update(d2, b01_1b, k01_1b, KS_LAST1); h2_argmin_update(d3, b23_1b, k23_1b, KS_LAST1);
                                }

                                const uint32_t db1 = db0 | 8u;
                                const uint2 r0a = make_uint2(__byte_perm(b01_0a, b23_0a, 0x5410), __byte_perm(b01_1a, b23_1a, 0x5410));
                                const uint2 r1a = make_uint2(__byte_perm(b01_0a, b23_0a, 0x7632), __byte_perm(b01_1a, b23_1a, 0x7632));
                                const uint2 r0b = make_uint2(__byte_perm(b01_0b, b23_0b, 0x5410), __byte_perm(b01_1b, b23_1b, 0x5410));
                                const uint2 r1b = make_uint2(__byte_perm(b01_0b, b23_0b, 0x7632), __byte_perm(b01_1b, b23_1b, 0x7632));
                                if (st == 0) {
                                    const uint32_t mb = w_idx << 4;
                                    s_mid_ptr[swiz_col(mb + n0,      g)] = r0a; s_mid_ptr[swiz_col(mb + n1,      g)] = r1a;
                                    s_mid_ptr[swiz_col(mb + 8u + n0, g)] = r0b; s_mid_ptr[swiz_col(mb + 8u + n1, g)] = r1b;
                                } else {
                                    uint2* dp_out_w = dp_out_base + (size_t)w_l * (size_t)N_STATES * 8u;
                                    st_cg_u64(&dp_out_w[(size_t)(db0 + n0) * 8u + g], r0a);
                                    st_cg_u64(&dp_out_w[(size_t)(db0 + n1) * 8u + g], r1a);
                                    st_cg_u64(&dp_out_w[(size_t)(db1 + n0) * 8u + g], r0b);
                                    st_cg_u64(&dp_out_w[(size_t)(db1 + n1) * 8u + g], r1b);
                                }
                                if (t + st >= s_cur_bp_t0) {
                                    const uint32_t tb32 = s_tile_base + w_l * 32u;
                                    const uint32_t nt_l = s_cur_n_tiles;
                                    const uint32_t bt32 = (tb32 + 32u <= nt_l) ? 32u : (nt_l - tb32);
                                    const uint32_t sr   = (uint32_t)(t + st - s_cur_bp_t0);
                                    const uint32_t mpb  = s_cur_min_pack_bt;
                                    uint8_t* sp = v13_batch_step_ptr<4>(args.bp, tb32, bt32, s_cur_alloc_steps, mpb, sr, false);
                                    if (bt32 >= mpb) {
                                        flush_bp_v13_pack32_n16_b4_cs(sp, db0 >> 4,
                                            k01_0a, k23_0a, k01_1a, k23_1a,
                                            k01_0b, k23_0b, k01_1b, k23_1b, lane_id, pol_ef);
                                    } else {
                                        flush_bp_v13_planar_tail_n8<4>(sp, bt32, db0 >> 3, k01_0a, k23_0a, k01_1a, k23_1a, g, t_in, pol_ef);
                                        flush_bp_v13_planar_tail_n8<4>(sp, bt32, db1 >> 3, k01_0b, k23_0b, k01_1b, k23_1b, g, t_in, pol_ef);
                                    }
                                }
                                __syncthreads();
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        if (tid == 0u) s_dp_bank = s_dp_bank ^ 1u;
                        __syncthreads();
                    }
                }
            }
            // ================================================================
            // WIDTH B == 5: Zero-Waste 4-Tier 2-Step FP16 (W3M48 / W3M32 / W3M16) + 1-Step N=8
            // ================================================================
            else { // B == 5
                constexpr uint32_t EDGE_SH  = 15u;
                constexpr uint32_t PREV_SH  = 10u;
                constexpr uint32_t DP_STEP  = (1u << PREV_SH) * 8u;
                constexpr uint32_t LUT_STEP = 1u << EDGE_SH;
                constexpr uint32_t KS_LAST1 = 31u * 0x00010001u;
                const int M_cur = s_wave_M;
                uint2* const g_a_cta = g_a_b5[blockIdx.x & 63u];

                if (s_wave_dp_mode == 3) {
                    // --- V16 B=5 W<=3 x M=48 (144t/96t/48t) Zero-LUT 1-POPC OTF HMMA.1688 E2M6 2-Step Forward DP ---
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;
                    const uint32_t W_loc = (uint32_t)s_W_wave;
                    const uint8_t* const t_cuts = (s_wave_is_biwava != 0u) ? g_wava_cache[s_active_slot_idx].tile_cut : nullptr;
                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const uint32_t tb_l    = s_tile_base;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        if (tid < W_loc * 192u) {
                            const uint32_t w_l   = tid / 192u;
                            const uint32_t r     = tid - w_l * 192u;
                            const uint32_t st_o  = (r >= 96u) ? 1u : 0u;
                            const uint32_t rs    = r - st_o * 96u;
                            const uint32_t sub_m = rs >> 5;
                            const uint32_t l_id  = rs & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
#if W11_MMA_B5
                            g_a_cta[tid] = (W13_PHA_TURBO != 0)
                                ? w13_build_a_scaled_e4(s_cur_X, tb_l + w_l * 48u + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts)
                                : w11_build_a_scaled_e4(s_cur_X, tb_l + w_l * 48u + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts);
#elif V18_QMMA_B5
                            g_a_cta[tid] = v18_build_a_e4_nt<5>(
                                s_cur_X, g_e2m6_mq[mq_in], tb_l + w_l * 48u + (sub_m << 4), w_l * 48u + (sub_m << 4),
                                cur_nt, q_idx, t_rel, l_id, (st_o == 0u), 0.0f, 0.0f, t_cuts);
#else
                            g_a_cta[tid] = make_v13_a_e2m6<5>(
                                s_cur_X, g_e2m6_mq[mq_in], tb_l + w_l * 48u + (sub_m << 4), w_l * 48u + (sub_m << 4),
                                cur_nt, q_idx, t_rel, l_id, (st_o == 0u), false, t_cuts);
#endif
                        }
#if W11_MMA_B5
                        else if (tid >= 576u && tid < 576u + W_loc * 48u) {
                            const uint32_t idx   = tid - 576u;
                            const uint32_t w_l   = idx / 48u;
                            const uint32_t r     = idx - w_l * 48u;
                            const uint32_t st_o  = (r >= 24u) ? 1u : 0u;
                            const uint32_t rs    = r - st_o * 24u;
                            const uint32_t sub_m = rs >> 3;
                            const uint32_t g_i   = rs & 7u;
                            if constexpr (W13_PHA_TURBO != 0 && W13_B5_ST1_STAMP_OCT != 0) {
                                w13_build_b5_shifts_oct(
                                    &s_b5_tiles[0][0] + 48u, s_cur_X, g_e2m6_mq[mq_in],
                                    tb_l + w_l * 48u, w_l * 48u, cur_nt,
                                    (uint32_t)(t + s_cur_offset) & 63u,
                                    (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                    t_rel, st_o, idx, sub_m, g_i, t_cuts);
                            } else {
                                w11_build_2s_shifts_pair<5, (W11_B5_ST1_STAMP != 0)>(
                                    &s_b5_tiles[0][0] + 48u, s_cur_X, g_e2m6_mq[mq_in],
                                    tb_l + w_l * 48u, w_l * 48u, cur_nt,
                                    (uint32_t)(t + s_cur_offset) & 63u,
                                    (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                    t_rel, st_o, idx, sub_m, g_i, t_cuts);
                            }
                        }
#endif
                        if (tid < W_loc) {
                            const uint32_t tb_s = tb_l + tid * 48u;
                            uint8_t* const bp_b = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES;
                            const size_t   str  = (size_t)N_STATES * 30u;
                            s_bp_sp[0][tid] = (t >= bp_t0_l)     ? (bp_b + (size_t)(t - bp_t0_l)     * str) : nullptr;
                            s_bp_sp[1][tid] = (t + 1 >= bp_t0_l) ? (bp_b + (size_t)(t + 1 - bp_t0_l) * str) : nullptr;
                        }
                        if (blockIdx.x == 0u && tid < 144u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();

#if W11_MMA_B5
                        if constexpr (W13_PHA_TURBO != 0) {
                            w13_b5_qmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), s_dyn_smem,
                                g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc);
                        } else if constexpr (W12_DP_LD_POLICY != 0 || W12_B5_ST1_OPT != 0) {
                            w12_b5_qmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), s_dyn_smem,
                                g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc);
                        } else {
                            w11_b5_qmma_fwd_2s(
                                bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), s_dyn_smem,
                                g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc);
                        }
#elif V18_QMMA_B5
                        v18_nt_b5_qmma_fwd_2s(
                            bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), s_dyn_smem,
                            g_a_cta, g_q7x_lut_e4n2, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc);
#else
                        v15_b5_hmma_fwd_2s(
                            bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), s_dyn_smem,
                            g_a_cta, s_c7, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, pol_el, pol_ef);
#endif

                        if constexpr (W13_PHA_TURBO != 0) w13_grid_barrier(args.barrier, s_barrier_exp);
                        else                              grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 6) {
                    // --- V16.1b B=5 72t Tail BI-WAVA (W=3 x M=24, uint32 DP, PACK20+10, 100% SM bal!) ---
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;
                    const uint8_t* const t_cuts = g_wava_cache[s_active_slot_idx].tile_cut;
                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const uint32_t tb_l   = s_tile_base;
                        const uint32_t cur_nt = s_cur_n_tiles;
                        const int      t_rel  = t - s_cur_t_start;
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                        if (tid < 384u) {
                            const uint32_t w_l   = tid >> 7;
                            const uint32_t st_o  = (tid >> 6) & 1u;
                            const uint32_t sub_m = (tid >> 5) & 1u;
                            const uint32_t l_id  = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            g_a_cta[tid] = (W13_PHA_TURBO != 0)
                                ? w13_build_a_scaled_e4(s_cur_X, tb_l + w_l * 24u + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts)
                                : w11_build_a_scaled_e4(s_cur_X, tb_l + w_l * 24u + (sub_m << 4), cur_nt, q_idx, l_id, t_cuts);
                        } else if (tid >= 384u && tid < 480u) {
                            const uint32_t idx   = tid - 384u;
                            const uint32_t w_l   = idx >> 5;
                            const uint32_t st_o  = (idx >> 4) & 1u;
                            const uint32_t sub_m = (idx >> 3) & 1u;
                            const uint32_t g_i   = idx & 7u;
                            w12_build_b5_tail_shifts_pair<24u>(
                                &s_b5_tiles[0][0] + 24u, s_cur_X, g_e2m6_mq[mq_in],
                                tb_l + w_l * 24u, w_l * 24u, cur_nt,
                                (uint32_t)(t + s_cur_offset) & 63u,
                                (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                t_rel, st_o, idx, sub_m, g_i, t_cuts);
                        }
#else
                        if (tid < 384u) {
                            const uint32_t w_l   = tid >> 7;
                            const uint32_t st_o  = (tid >> 6) & 1u;
                            const uint32_t sub_m = (tid >> 5) & 1u;
                            const uint32_t l_id  = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            g_a_cta[tid] = make_v13_a_e2m6<5>(
                                s_cur_X, g_e2m6_mq[mq_in], tb_l + w_l * 24u + (sub_m << 4), w_l * 24u + (sub_m << 4),
                                cur_nt, q_idx, t_rel, l_id, (st_o == 0u), false, t_cuts);
                        }
#endif
                        if (tid < 3u) {
                            const uint32_t tb_s = tb_l + tid * 24u;
                            uint8_t* const bp_b = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES;
                            constexpr size_t str = v16_b5_tail_step_stride<24u>();
                            s_bp_sp[0][tid] = bp_b + (size_t)t * str;
                            s_bp_sp[1][tid] = bp_b + (size_t)(t + 1) * str;
                        }
                        if (blockIdx.x == 0u && tid < 72u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                        if constexpr (W13_PHA_TURBO != 0) {
                            w13_b5_72t_qmma_fwd_2s(
                                reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk)),
                                reinterpret_cast<uint32_t*>(bank_ptr(dp_bk ^ 1u)),
                                s_dyn_smem, g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u);
                        } else {
                            w12_b5_72t_qmma_fwd_2s(
                                reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk)),
                                reinterpret_cast<uint32_t*>(bank_ptr(dp_bk ^ 1u)),
                                s_dyn_smem, g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u);
                        }
#else
                        v16_b5_72t_fwd_2s(
                            reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk)),
                            reinterpret_cast<uint32_t*>(bank_ptr(dp_bk ^ 1u)),
                            s_dyn_smem, g_a_cta, s_c7, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u, pol_el, pol_ef);
#endif
                        if constexpr (W13_PHA_TURBO != 0) w13_grid_barrier(args.barrier, s_barrier_exp);
                        else                              grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 7) {
                    // --- V16.1b B=5 36t Tail BI-WAVA (W=3 x M=12, uint16 DP, PACK15_U16, 100% SM bal!) ---
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;
                    const uint8_t* const t_cuts = g_wava_cache[s_active_slot_idx].tile_cut;
                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const uint32_t tb_l   = s_tile_base;
                        const uint32_t cur_nt = s_cur_n_tiles;
                        const int      t_rel  = t - s_cur_t_start;
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                        if (tid < 192u) {
                            const uint32_t w_l   = tid >> 6;
                            const uint32_t st_o  = (tid >> 5) & 1u;
                            const uint32_t l_id  = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            s_dyn_smem[8192u + tid] = w11_build_a_scaled_e4(
                                s_cur_X, tb_l + w_l * 12u, cur_nt, q_idx, l_id, t_cuts);
                        } else if (tid >= 192u && tid < 240u) {
                            const uint32_t idx  = tid - 192u;
                            const uint32_t w_l  = idx >> 4;
                            const uint32_t st_o = (idx >> 3) & 1u;
                            const uint32_t g_i  = idx & 7u;
                            w12_build_b5_tail_shifts_pair<12u>(
                                reinterpret_cast<uint32_t*>(s_dyn_smem + 8384u),
                                s_cur_X, g_e2m6_mq[mq_in], tb_l + w_l * 12u, w_l * 12u, cur_nt,
                                (uint32_t)(t + s_cur_offset) & 63u,
                                (uint32_t)(t + 1 + s_cur_offset) & 63u,
                                t_rel, st_o, idx, 0u, g_i, t_cuts);
                        }
#else
                        if (tid < 192u) {
                            const uint32_t w_l   = tid >> 6;
                            const uint32_t st_o  = (tid >> 5) & 1u;
                            const uint32_t l_id  = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            g_a_cta[tid] = make_v13_a_e2m6<5>(
                                s_cur_X, g_e2m6_mq[mq_in], tb_l + w_l * 12u, w_l * 12u,
                                cur_nt, q_idx, t_rel, l_id, (st_o == 0u), false, t_cuts);
                        }
#endif
                        if (tid < 3u) {
                            const uint32_t tb_s = tb_l + tid * 12u;
                            uint8_t* const bp_b = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES;
                            constexpr size_t str = v16_b5_tail_step_stride<12u>();
                            s_bp_sp[0][tid] = bp_b + (size_t)t * str;
                            s_bp_sp[1][tid] = bp_b + (size_t)(t + 1) * str;
                        }
                        if (blockIdx.x == 0u && tid < 36u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                        w12_b5_36t_qmma_fwd_2s(
                            reinterpret_cast<const uint16_t*>(bank_ptr(dp_bk)),
                            reinterpret_cast<uint16_t*>(bank_ptr(dp_bk ^ 1u)),
                            s_dyn_smem, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u);
#else
                        v16_b5_36t_fwd_2s(
                            reinterpret_cast<const uint16_t*>(bank_ptr(dp_bk)),
                            reinterpret_cast<uint16_t*>(bank_ptr(dp_bk ^ 1u)),
                            s_dyn_smem, g_a_cta, s_c7, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u, pol_el, pol_ef);
#endif
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 8 || s_wave_dp_mode == 9) {
                    // --- V16.1b B=5 12t/8t runs Fwd+Bwd concurrently in Phase B block (32+16 CTAs!) ---
                } else if (s_wave_dp_mode == 5) {
                    // --- V14 B=5 W=3 x M=48 (144t) Xpose-48 3-Slice QMMA.16816 (isolated __noinline__, 8M-LUT, 0 CSE bug!) ---
                    constexpr bool  USE_B2_B5 = (V14_B5_B2 != 0);
                    uint32_t* const g_b5      = reinterpret_cast<uint32_t*>(g_a_cta); // 1152 u32 = 4608 B!
                    uint32_t dp_bk = s_dp_bank;
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const uint32_t tb_l    = s_tile_base;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        #pragma unroll 1
                        for (uint32_t i = tid; i < 1152u; i += 1024u) {
                            const uint32_t w_l   = i / 384u;
                            const uint32_t rem_w = i - w_l * 384u;
                            const uint32_t st_o  = (rem_w >= 192u) ? 1u : 0u;
                            const uint32_t rem_s = rem_w - st_o * 192u;
                            const uint32_t tg    = rem_s >> 5;
                            const uint32_t l_id  = rem_s & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            const uint8_t* t_cuts = (s_wave_is_biwava != 0u) ? g_wava_cache[s_active_slot_idx].tile_cut : nullptr;
                            g_b5[i] = make_v14_b_frag<USE_B2_B5>(
                                s_cur_X, g_e2m6_mq[mq_in], tb_l + w_l * 48u + (tg << 3), w_l * 48u + (tg << 3),
                                cur_nt, q_idx, t_rel, l_id, (st_o == 0u), t_cuts);
                        }
                        if (tid < 3u) {
                            const uint32_t tb_s = tb_l + tid * 48u;
                            uint8_t* const bp_b = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES;
                            s_bp_sp[0][tid] = (t >= bp_t0_l)     ? (bp_b + (size_t)(t - bp_t0_l)     * (size_t)N_STATES * 32u) : nullptr;
                            s_bp_sp[1][tid] = (t + 1 >= bp_t0_l) ? (bp_b + (size_t)(t + 1 - bp_t0_l) * (size_t)N_STATES * 32u) : nullptr;
                        }
                        if (blockIdx.x == 0u && tid < 144u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                        __syncthreads();

                        v14_b5_sweep_2s<USE_B2_B5>(
                            bank_ptr(dp_bk), bank_ptr(dp_bk ^ 1u), reinterpret_cast<uint4*>(s_dyn_smem),
                            g_b5, s_b5_tiles, s_bp_sp, g_e2m6_mq[mq_out], pol_el, pol_ef);

                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                        const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                    }
                    if (tid == 0u) { s_dp_bank = dp_bk; s_mq_final = mq_in; }
                    __syncthreads();
                } else if (s_wave_dp_mode == 4) {
                    uint2*    const s_mid_lo = s_dyn_smem;                                         // 64 KiB
                    uint32_t* const s_mid_hi = reinterpret_cast<uint32_t*>(s_dyn_smem + 8192u);    // 32 KiB
                    const uint32_t s_lo_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid_lo[(warp_id << 3) | (g ^ (warp_id & 7u))]);
                    const uint32_t s_hi_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid_hi[(warp_id << 3) | (g ^ (warp_id & 7u))]);

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const uint32_t tb_l    = s_tile_base;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        if (tid < 576u) {
                            const uint2*    din_lo_b = bank_ptr(s_dp_bank);
                            const uint32_t* din_hi_b = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(din_lo_b) + 6u * 1024u * 1024u);
                            const uint32_t w_l   = tid / 192u;
                            const uint32_t r0    = tid - w_l * 192u;
                            const uint32_t st_o  = (r0 >= 96u) ? 1u : 0u;
                            const uint32_t r1    = r0 - st_o * 96u;
                            const uint32_t sub_m = r1 >> 5;
                            const uint32_t l_id  = r1 & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            const uint32_t tb_w  = tb_l + w_l * 48u;
                            if (sub_m < 2u) {
                                g_a_cta[tid] = make_v13_h2_a_frag_lane<5, 0>(
                                    s_cur_X, din_lo_b + (size_t)w_l * (size_t)N_STATES * 8u, nullptr,
                                    tb_w + (sub_m << 4), sub_m, cur_nt, q_idx, t_rel, s_cur_mode, l_id, (st_o == 0u));
                            } else {
                                g_a_cta[tid] = make_v13_h2_a_frag_lane<5, 1>(
                                    s_cur_X, din_hi_b + (size_t)w_l * (size_t)N_STATES * 8u, nullptr,
                                    tb_w + 32u, 0u, cur_nt, q_idx, t_rel, s_cur_mode, l_id, (st_o == 0u));
                            }
                        }
                        if (tid < 3u) {
                            const uint32_t tb_s  = tb_l + tid * 48u;
                            const uint32_t bt_s  = (tb_s < cur_nt) ? ((tb_s + 48u <= cur_nt) ? 48u : (cur_nt - tb_s)) : 0u;
                            const uint32_t as_w  = s_cur_alloc_steps;
                            const uint32_t mpb_w = s_cur_min_pack_bt;
                            s_bp_bt[tid]    = bt_s;
                            s_bp_sp[0][tid] = (bt_s && t >= bp_t0_l)
                                ? v13_batch_step_ptr<5>(args.bp, tb_s, bt_s, as_w, mpb_w, (uint32_t)(t - bp_t0_l), false, true) : nullptr;
                            s_bp_sp[1][tid] = (bt_s && t + 1 >= bp_t0_l)
                                ? v13_batch_step_ptr<5>(args.bp, tb_s, bt_s, as_w, mpb_w, (uint32_t)(t + 1 - bp_t0_l), false, true) : nullptr;
                        }
                        __syncthreads();

                        #pragma unroll 1
                        for (uint32_t item = blockIdx.x; item < 96u; item += gridDim.x) {
                            const uint32_t w_l  = item >> 5;
                            const uint32_t x_lo = item & 31u;

                            #pragma unroll
                            for (int st = 0; st < 2; ++st) {
                                const uint32_t a_off = w_l * 192u + (uint32_t)st * 96u;
                                const uint2 af0 = g_a_cta[a_off +        lane_id];
                                const uint2 af1 = g_a_cta[a_off + 32u + lane_id];
                                const uint2 af2 = g_a_cta[a_off + 64u + lane_id];

                                #pragma unroll 1
                                for (uint32_t sub = 0u; sub < 4u; ++sub) {
                                    const uint32_t db0 = (st == 0) ? ((warp_id << 10) | (x_lo << 5) | (sub << 3))
                                                                   : ((x_lo << 10) | (warp_id << 5) | (sub << 3));
                                    const uint32_t* lut_p    = g_q7x_lut_pre4 + (db0 | g);
                                    const uint2*    din_lo_b = bank_ptr(s_dp_bank);
                                    const uint32_t* din_hi_b = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(din_lo_b) + 6u * 1024u * 1024u);
                                    const size_t    dp_off0  = (size_t)w_l * (size_t)N_STATES * 8u + (size_t)(((warp_id << 5) | x_lo) * 8u + g);
                                    const uint2*    dlo_p    = din_lo_b + dp_off0;
                                    const uint32_t* dhi_p    = din_hi_b + dp_off0;
                                    uint32_t slo_off = s_lo_st1_base;
                                    uint32_t shi_off = s_hi_st1_base;

                                    uint2 dlo; uint32_t dhi;
                                    if (st == 0) {
                                        dlo = ld_dp_na_el_u64(dlo_p, pol_el); dlo_p += DP_STEP;
                                        dhi = ld_dp_na_el_u32(dhi_p, pol_el); dhi_p += DP_STEP;
                                    } else {
                                        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                                        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                                    }
                                    uint32_t pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                                    lut_p += LUT_STEP;

                                    uint32_t b01_0 = HMAX2, b23_0 = HMAX2, k01_0 = 0u, k23_0 = 0u;
                                    uint32_t b01_1 = HMAX2, b23_1 = HMAX2, k01_1 = 0u, k23_1 = 0u;
                                    uint32_t b01_2 = HMAX2, b23_2 = HMAX2, k01_2 = 0u, k23_2 = 0u;

                                    #pragma unroll 1
                                    for (uint32_t ks = 0u; ks < KS_LAST1; ks += 0x00010001u) {
                                        uint32_t b0 = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                        pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u; lut_p += LUT_STEP;
                                        uint32_t dx = dlo.x, dy = dlo.y, dz = dhi;
                                        if (st == 0) {
                                            dlo = ld_dp_na_el_u64(dlo_p, pol_el); dlo_p += DP_STEP;
                                            dhi = ld_dp_na_el_u32(dhi_p, pol_el); dhi_p += DP_STEP;
                                        } else {
                                            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
                                            asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
                                        }
                                        uint32_t d0, d1, c0, c1;
                                        c0 = __byte_perm(dx, dx, 0x1010); c1 = __byte_perm(dx, dx, 0x3232);
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                                        h2_argmin_update(d0, b01_0, k01_0, ks); h2_argmin_update(d1, b23_0, k23_0, ks);
                                        c0 = __byte_perm(dy, dy, 0x1010); c1 = __byte_perm(dy, dy, 0x3232);
                                        mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1);
                                        h2_argmin_update(d0, b01_1, k01_1, ks); h2_argmin_update(d1, b23_1, k23_1, ks);
                                        c0 = __byte_perm(dz, dz, 0x1010); c1 = __byte_perm(dz, dz, 0x3232);
                                        mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1);
                                        h2_argmin_update(d0, b01_2, k01_2, ks); h2_argmin_update(d1, b23_2, k23_2, ks);
                                    }
                                    {
                                        uint32_t b0 = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                        uint32_t d0, d1, c0, c1;
                                        c0 = __byte_perm(dlo.x, dlo.x, 0x1010); c1 = __byte_perm(dlo.x, dlo.x, 0x3232);
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0, c0, c1);
                                        h2_argmin_update(d0, b01_0, k01_0, KS_LAST1); h2_argmin_update(d1, b23_0, k23_0, KS_LAST1);
                                        c0 = __byte_perm(dlo.y, dlo.y, 0x1010); c1 = __byte_perm(dlo.y, dlo.y, 0x3232);
                                        mma_m16n8k8_f16_f16(d0, d1, af1.x, af1.y, b0, c0, c1);
                                        h2_argmin_update(d0, b01_1, k01_1, KS_LAST1); h2_argmin_update(d1, b23_1, k23_1, KS_LAST1);
                                        c0 = __byte_perm(dhi, dhi, 0x1010); c1 = __byte_perm(dhi, dhi, 0x3232);
                                        mma_m16n8k8_f16_f16(d0, d1, af2.x, af2.y, b0, c0, c1);
                                        h2_argmin_update(d0, b01_2, k01_2, KS_LAST1); h2_argmin_update(d1, b23_2, k23_2, KS_LAST1);
                                    }

                                    const uint2 r0 = make_uint2(__byte_perm(b01_0, b23_0, 0x5410), __byte_perm(b01_1, b23_1, 0x5410));
                                    const uint2 r1 = make_uint2(__byte_perm(b01_0, b23_0, 0x7632), __byte_perm(b01_1, b23_1, 0x7632));
                                    const uint32_t h0 = __byte_perm(b01_2, b23_2, 0x5410), h1 = __byte_perm(b01_2, b23_2, 0x7632);
                                    if (st == 0) {
                                        const uint32_t mb = (warp_id << 5) | (sub << 3);
                                        s_mid_lo[swiz_col(mb + n0, g)] = r0; s_mid_lo[swiz_col(mb + n1, g)] = r1;
                                        s_mid_hi[swiz_col(mb + n0, g)] = h0; s_mid_hi[swiz_col(mb + n1, g)] = h1;
                                    } else {
                                        uint2*    dout_lo_b = bank_ptr(s_dp_bank ^ 1u);
                                        uint32_t* dout_hi_b = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(dout_lo_b) + 6u * 1024u * 1024u);
                                        const size_t w_off  = (size_t)w_l * (size_t)N_STATES * 8u;
                                        st_dp_na_el_u64(&dout_lo_b[w_off + (size_t)(db0 + n0) * 8u + g], r0, pol_el);
                                        st_dp_na_el_u64(&dout_lo_b[w_off + (size_t)(db0 + n1) * 8u + g], r1, pol_el);
                                        st_dp_na_el_u32(&dout_hi_b[w_off + (size_t)(db0 + n0) * 8u + g], h0, pol_el);
                                        st_dp_na_el_u32(&dout_hi_b[w_off + (size_t)(db0 + n1) * 8u + g], h1, pol_el);
                                    }

                                    uint8_t* const sp = s_bp_sp[st][w_l];
                                    if (sp != nullptr) {
                                        flush_bp_v13_pack40_n8_b5_cs(sp, db0 >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pol_ef);
                                        flush_bp_v13_pack20_n8_b5_ef(sp + 655360u, db0 >> 3, k01_2, k23_2, g, t_in, lane_id, pol_ef);
                                    }
                                }
                                __syncthreads();
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        if (tid == 0u) s_dp_bank = s_dp_bank ^ 1u;
                        __syncthreads();
                    }
                } else if (s_wave_dp_mode == 0 && s_W_wave >= 2) {
                    // --- B=5 2-step W<=4 x M=32 FULL FP16 (Zero-Remat Pointer-Inc + s_bp_sp + L2 Policy!) ---
                    uint2* const s_mid = s_dyn_smem; // 8192 uint2 = 65,536 B EXACT!
                    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid[(warp_id << 3) | (g ^ (warp_id & 7u))]);
                    uint32_t dp_bk = s_dp_bank;

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const uint32_t W_loc   = (uint32_t)s_W_wave;
                        const uint32_t tb_l    = s_tile_base;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        const uint2*   din_b   = bank_ptr(dp_bk);
                        uint2*         dout_b  = bank_ptr(dp_bk ^ 1u);

                        if (tid < W_loc * 128u) {
                            const uint32_t w_l   = tid >> 7;
                            const uint32_t st_o  = (tid >> 6) & 1u;
                            const uint32_t sub_m = (tid >> 5) & 1u;
                            const uint32_t l_id  = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            g_a_cta[tid] = make_v13_h2_a_frag_lane<5, 0>(
                                s_cur_X, din_b + (size_t)w_l * (size_t)N_STATES * 8u, nullptr,
                                tb_l + (w_l << 5) + (sub_m << 4), sub_m, cur_nt, q_idx, t_rel, s_cur_mode, l_id, (st_o == 0u));
                        }
                        if (tid < W_loc) {
                            const uint32_t tb_s  = tb_l + (tid << 5);
                            const uint32_t bt_s  = (tb_s < cur_nt) ? ((tb_s + 32u <= cur_nt) ? 32u : (cur_nt - tb_s)) : 0u;
                            const uint32_t mpb_w = s_cur_min_pack_bt;
                            const uint32_t as_w  = s_cur_alloc_steps;
                            s_bp_bt[tid]    = bt_s;
                            s_bp_pack[tid]  = (bt_s >= mpb_w) ? 1u : 0u;
                            s_bp_sp[0][tid] = (bt_s && t >= bp_t0_l)
                                ? v13_batch_step_ptr<5>(args.bp, tb_s, bt_s, as_w, mpb_w, (uint32_t)(t - bp_t0_l), false) : nullptr;
                            s_bp_sp[1][tid] = (bt_s && t + 1 >= bp_t0_l)
                                ? v13_batch_step_ptr<5>(args.bp, tb_s, bt_s, as_w, mpb_w, (uint32_t)(t + 1 - bp_t0_l), false) : nullptr;
                        }
                        __syncthreads();

                        const uint32_t total_items = W_loc * 32u;

                        #pragma unroll 1
                        for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
                            const uint32_t w_l  = item >> 5;
                            const uint32_t x_lo = item & 31u;
                            const uint2* din_w  = din_b  + (size_t)w_l * (size_t)N_STATES * 8u;
                            uint2*       dout_w = dout_b + (size_t)w_l * (size_t)N_STATES * 8u;

                            #pragma unroll
                            for (int st = 0; st < 2; ++st) {
                                const uint2 af0 = g_a_cta[(w_l << 7) | (st << 6) | lane_id];
                                const uint2 af1 = g_a_cta[(w_l << 7) | (st << 6) | 32u | lane_id];
                                uint8_t* const sp = s_bp_sp[st][w_l];

                                #pragma unroll 1
                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                    const uint32_t db0 = (st == 0) ? ((warp_id << 10) | (x_lo << 5) | (sub << 4))
                                                                   : ((x_lo << 10) | (warp_id << 5) | (sub << 4));
                                    const uint32_t db1 = db0 | 8u;
                                    const uint32_t* lut_p = g_q7x_lut_pre4 + (db0 | g);
                                    const uint2*    dp_p  = din_w + (size_t)(((warp_id << 5) | x_lo) * 8u + g);
                                    uint32_t sdp_off = s_mid_st1_base;

                                    uint2 dp;
                                    if (st == 0) { dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP; }
                                    else         { asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off)); sdp_off += 2048u; }
                                    uint32_t pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                                    uint32_t pb = load_b ? ld_lut_el_u32(lut_p + 8u, pol_el) : 0u;
                                    lut_p += LUT_STEP;
                                    uint32_t b01_0a = HMAX2, b23_0a = HMAX2, k01_0a = 0u, k23_0a = 0u;
                                    uint32_t b01_1a = HMAX2, b23_1a = HMAX2, k01_1a = 0u, k23_1a = 0u;
                                    uint32_t b01_0b = HMAX2, b23_0b = HMAX2, k01_0b = 0u, k23_0b = 0u;
                                    uint32_t b01_1b = HMAX2, b23_1b = HMAX2, k01_1b = 0u, k23_1b = 0u;

                                    #pragma unroll 1
                                    for (uint32_t ks = 0u; ks < KS_LAST1; ks += 0x00010001u) {
                                        uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                        pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                                        uint32_t c01_0 = __byte_perm(dp.x, dp.x, 0x1010), c23_0 = __byte_perm(dp.x, dp.x, 0x3232);
                                        uint32_t c01_1 = __byte_perm(dp.y, dp.y, 0x1010), c23_1 = __byte_perm(dp.y, dp.y, 0x3232);
                                        if (st == 0) { dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP; }
                                        else         { asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off)); sdp_off += 2048u; }
                                        uint32_t d0, d1, d2, d3;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01_0, c23_0);
                                        mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0a, c01_1, c23_1);
                                        uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                        pb = load_b ? ld_lut_el_u32(lut_p + 8u, pol_el) : 0u; lut_p += LUT_STEP;
                                        h2_argmin_update(d0, b01_0a, k01_0a, ks); h2_argmin_update(d1, b23_0a, k23_0a, ks);
                                        h2_argmin_update(d2, b01_1a, k01_1a, ks); h2_argmin_update(d3, b23_1a, k23_1a, ks);
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01_0, c23_0);
                                        mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0b, c01_1, c23_1);
                                        h2_argmin_update(d0, b01_0b, k01_0b, ks); h2_argmin_update(d1, b23_0b, k23_0b, ks);
                                        h2_argmin_update(d2, b01_1b, k01_1b, ks); h2_argmin_update(d3, b23_1b, k23_1b, ks);
                                    }
                                    {
                                        uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                        uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                        uint32_t c01_0 = __byte_perm(dp.x, dp.x, 0x1010), c23_0 = __byte_perm(dp.x, dp.x, 0x3232);
                                        uint32_t c01_1 = __byte_perm(dp.y, dp.y, 0x1010), c23_1 = __byte_perm(dp.y, dp.y, 0x3232);
                                        uint32_t d0, d1, d2, d3;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01_0, c23_0);
                                        mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0a, c01_1, c23_1);
                                        h2_argmin_update(d0, b01_0a, k01_0a, KS_LAST1); h2_argmin_update(d1, b23_0a, k23_0a, KS_LAST1);
                                        h2_argmin_update(d2, b01_1a, k01_1a, KS_LAST1); h2_argmin_update(d3, b23_1a, k23_1a, KS_LAST1);
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01_0, c23_0);
                                        mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0b, c01_1, c23_1);
                                        h2_argmin_update(d0, b01_0b, k01_0b, KS_LAST1); h2_argmin_update(d1, b23_0b, k23_0b, KS_LAST1);
                                        h2_argmin_update(d2, b01_1b, k01_1b, KS_LAST1); h2_argmin_update(d3, b23_1b, k23_1b, KS_LAST1);
                                    }

                                    uint2 r0a = make_uint2(__byte_perm(b01_0a, b23_0a, 0x5410), __byte_perm(b01_1a, b23_1a, 0x5410));
                                    uint2 r1a = make_uint2(__byte_perm(b01_0a, b23_0a, 0x7632), __byte_perm(b01_1a, b23_1a, 0x7632));
                                    uint2 r0b = make_uint2(__byte_perm(b01_0b, b23_0b, 0x5410), __byte_perm(b01_1b, b23_1b, 0x5410));
                                    uint2 r1b = make_uint2(__byte_perm(b01_0b, b23_0b, 0x7632), __byte_perm(b01_1b, b23_1b, 0x7632));
                                    if (st == 0) {
                                        const uint32_t mb = (warp_id << 5) | (sub << 4);
                                        s_mid[swiz_col(mb + n0, g)]      = r0a; s_mid[swiz_col(mb + n1, g)]      = r1a;
                                        s_mid[swiz_col(mb + 8u + n0, g)] = r0b; s_mid[swiz_col(mb + 8u + n1, g)] = r1b;
                                    } else {
                                        st_dp_na_el_u64(&dout_w[(size_t)(db0 + n0) * 8u + g], r0a, pol_el);
                                        st_dp_na_el_u64(&dout_w[(size_t)(db0 + n1) * 8u + g], r1a, pol_el);
                                        st_dp_na_el_u64(&dout_w[(size_t)(db1 + n0) * 8u + g], r0b, pol_el);
                                        st_dp_na_el_u64(&dout_w[(size_t)(db1 + n1) * 8u + g], r1b, pol_el);
                                    }

                                    if (sp != nullptr) {
                                        if (s_bp_pack[w_l]) {
                                            flush_bp_v13_pack40_n8_b5_cs(sp, db0 >> 3, k01_0a, k23_0a, k01_1a, k23_1a, lane_id, pol_ef);
                                            flush_bp_v13_pack40_n8_b5_cs(sp, db1 >> 3, k01_0b, k23_0b, k01_1b, k23_1b, lane_id, pol_ef);
                                        } else {
                                            const uint32_t bt32 = s_bp_bt[w_l];
                                            flush_bp_v13_planar_tail_n8<5>(sp, bt32, db0 >> 3, k01_0a, k23_0a, k01_1a, k23_1a, g, t_in, pol_ef);
                                            flush_bp_v13_planar_tail_n8<5>(sp, bt32, db1 >> 3, k01_0b, k23_0b, k01_1b, k23_1b, g, t_in, pol_ef);
                                        }
                                    }
                                }
                                __syncthreads();
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                    }
                    if (tid == 0u) s_dp_bank = dp_bk;
                    __syncthreads();
                } else if (s_wave_dp_mode == 1 && s_W_wave >= 2) {
                    // --- B=5 2-step W<=3 x M=16 FULL FP16 (36t in 1 WAVE! 96/48=2.00 SM bal, 32 KiB SMEM, 3 MiB/bank DP!) ---
                    uint32_t* const s_mid_u1 = reinterpret_cast<uint32_t*>(s_dyn_smem); // 8192 u32 = 32 KiB
                    const uint32_t s_mid_st1_base = (uint32_t)__cvta_generic_to_shared(&s_mid_u1[(warp_id << 3) | (g ^ (warp_id & 7u))]);
                    uint32_t dp_bk = s_dp_bank;

                    #pragma unroll 1
                    for (; t + 1 < s_cur_t_lim; t += 2) {
                        const uint32_t W_loc   = (uint32_t)s_W_wave;
                        const uint32_t tb_l    = s_tile_base;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        const uint32_t* din_b  = reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk));
                        uint32_t*       dout_b = reinterpret_cast<uint32_t*>(bank_ptr(dp_bk ^ 1u));

                        if (tid < W_loc * 64u) {
                            const uint32_t w_l   = tid >> 6;
                            const uint32_t st_o  = (tid >> 5) & 1u;
                            const uint32_t l_id  = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + (int)st_o + s_cur_offset) & 63u;
                            g_a_cta[tid] = make_v13_h2_a_frag_lane<5, 1>(
                                s_cur_X, din_b + (size_t)w_l * (size_t)N_STATES * 8u, nullptr,
                                tb_l + (w_l << 4), 0u, cur_nt, q_idx, t_rel, s_cur_mode, l_id, (st_o == 0u));
                        }
                        if (tid < W_loc) {
                            const uint32_t tb_s  = tb_l + (tid << 4);
                            const uint32_t bt_s  = (tb_s < cur_nt) ? ((tb_s + 16u <= cur_nt) ? 16u : (cur_nt - tb_s)) : 0u;
                            const uint32_t mpb_w = s_cur_min_pack_bt;
                            const uint32_t as_w  = s_cur_alloc_steps;
                            s_bp_bt[tid]    = bt_s;
                            s_bp_pack[tid]  = (bt_s >= mpb_w) ? 1u : 0u;
                            s_bp_sp[0][tid] = (bt_s && t >= bp_t0_l)
                                ? v13_batch_step_ptr<5>(args.bp, tb_s, bt_s, as_w, mpb_w, (uint32_t)(t - bp_t0_l), true) : nullptr;
                            s_bp_sp[1][tid] = (bt_s && t + 1 >= bp_t0_l)
                                ? v13_batch_step_ptr<5>(args.bp, tb_s, bt_s, as_w, mpb_w, (uint32_t)(t + 1 - bp_t0_l), true) : nullptr;
                        }
                        __syncthreads();

                        const uint32_t total_items = W_loc * 32u;

                        #pragma unroll 1
                        for (uint32_t item = blockIdx.x; item < total_items; item += gridDim.x) {
                            const uint32_t w_l  = item >> 5;
                            const uint32_t x_lo = item & 31u;
                            const uint32_t* din_w  = din_b  + (size_t)w_l * (size_t)N_STATES * 8u;
                            uint32_t*       dout_w = dout_b + (size_t)w_l * (size_t)N_STATES * 8u;

                            #pragma unroll
                            for (int st = 0; st < 2; ++st) {
                                const uint2 af0 = g_a_cta[(w_l << 6) | ((uint32_t)st << 5) | lane_id];
                                uint8_t* const sp = s_bp_sp[st][w_l];

                                #pragma unroll 1
                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                    const uint32_t db0 = (st == 0) ? ((warp_id << 10) | (x_lo << 5) | (sub << 4))
                                                                   : ((x_lo << 10) | (warp_id << 5) | (sub << 4));
                                    const uint32_t db1 = db0 | 8u;
                                    const uint32_t* lut_p = g_q7x_lut_pre4 + (db0 | g);
                                    const uint32_t* dp_p  = din_w + (size_t)(((warp_id << 5) | x_lo) * 8u + g);
                                    uint32_t sdp_off = s_mid_st1_base;

                                    uint32_t dp;
                                    if (st == 0) { dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP; }
                                    else         { asm("ld.shared.u32 %0, [%1];" : "=r"(dp) : "r"(sdp_off)); sdp_off += 1024u; }
                                    uint32_t pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                                    uint32_t pb = load_b ? ld_lut_el_u32(lut_p + 8u, pol_el) : 0u;
                                    lut_p += LUT_STEP;
                                    uint32_t b01a = HMAX2, b23a = HMAX2, k01a = 0u, k23a = 0u;
                                    uint32_t b01b = HMAX2, b23b = HMAX2, k01b = 0u, k23b = 0u;

                                    #pragma unroll 1
                                    for (uint32_t ks = 0u; ks < KS_LAST1; ks += 0x00010001u) {
                                        uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                        pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                                        uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                                        if (st == 0) { dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP; }
                                        else         { asm("ld.shared.u32 %0, [%1];" : "=r"(dp) : "r"(sdp_off)); sdp_off += 1024u; }
                                        uint32_t d0, d1;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                                        uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                        pb = load_b ? ld_lut_el_u32(lut_p + 8u, pol_el) : 0u; lut_p += LUT_STEP;
                                        h2_argmin_update(d0, b01a, k01a, ks); h2_argmin_update(d1, b23a, k23a, ks);
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                                        h2_argmin_update(d0, b01b, k01b, ks); h2_argmin_update(d1, b23b, k23b, ks);
                                    }
                                    {
                                        uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                        uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                        uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                                        uint32_t d0, d1;
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                                        h2_argmin_update(d0, b01a, k01a, KS_LAST1); h2_argmin_update(d1, b23a, k23a, KS_LAST1);
                                        mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                                        h2_argmin_update(d0, b01b, k01b, KS_LAST1); h2_argmin_update(d1, b23b, k23b, KS_LAST1);
                                    }

                                    const uint32_t r0a = __byte_perm(b01a, b23a, 0x5410), r1a = __byte_perm(b01a, b23a, 0x7632);
                                    const uint32_t r0b = __byte_perm(b01b, b23b, 0x5410), r1b = __byte_perm(b01b, b23b, 0x7632);
                                    if (st == 0) {
                                        const uint32_t mb = (warp_id << 5) | (sub << 4);
                                        s_mid_u1[swiz_col(mb + n0, g)]      = r0a; s_mid_u1[swiz_col(mb + n1, g)]      = r1a;
                                        s_mid_u1[swiz_col(mb + 8u + n0, g)] = r0b; s_mid_u1[swiz_col(mb + 8u + n1, g)] = r1b;
                                    } else {
                                        st_dp_na_el_u32(&dout_w[(size_t)(db0 + n0) * 8u + g], r0a, pol_el);
                                        st_dp_na_el_u32(&dout_w[(size_t)(db0 + n1) * 8u + g], r1a, pol_el);
                                        st_dp_na_el_u32(&dout_w[(size_t)(db1 + n0) * 8u + g], r0b, pol_el);
                                        st_dp_na_el_u32(&dout_w[(size_t)(db1 + n1) * 8u + g], r1b, pol_el);
                                    }

                                    if (sp != nullptr) {
                                        if (s_bp_pack[w_l]) {
                                            flush_bp_v13_pack20_n8_b5_ef(sp, db0 >> 3, k01a, k23a, g, t_in, lane_id, pol_ef);
                                            flush_bp_v13_pack20_n8_b5_ef(sp, db1 >> 3, k01b, k23b, g, t_in, lane_id, pol_ef);
                                        } else {
                                            const uint32_t bt16 = s_bp_bt[w_l];
                                            flush_bp_v13_planar_m16_n8<5>(sp, bt16, db0 >> 3, k01a, k23a, g, t_in, pol_ef);
                                            flush_bp_v13_planar_m16_n8<5>(sp, bt16, db1 >> 3, k01b, k23b, g, t_in, pol_ef);
                                        }
                                    }
                                }
                                __syncthreads();
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                    }
                    if (tid == 0u) s_dp_bank = dp_bk;
                    __syncthreads();
                } else if (M_cur == 32) {
                    // --- B=5 M=32 x N=16 1-step (Phase C / Normal fallback, warp-uniform BRA.U + pointer-inc!) ---
                    const uint32_t g16_base = __shfl_sync(0xFFFFFFFFu, warp_id * gridDim.x + blockIdx.x, 0);
                    const uint32_t tw = 32u * gridDim.x;
                    uint32_t dp_bk = s_dp_bank;
                    #pragma unroll 1
                    for (; t < s_cur_t_lim; ++t) {
                        const uint32_t tb_l    = s_tile_base;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        const uint2* dp_in     = bank_ptr(dp_bk);
                        uint2*       dp_out    = bank_ptr(dp_bk ^ 1u);

                        if (tid < 64u) {
                            const uint32_t sub_m = tid >> 5, l_id = tid & 31u;
                            const uint32_t q_idx = (uint32_t)(t + s_cur_offset) & 63u;
                            g_a_cta[(sub_m << 5) | l_id] = make_v13_h2_a_frag_lane<5, 0>(
                                s_cur_X, dp_in, s_init_p[0],
                                tb_l + (sub_m << 4), sub_m, cur_nt, q_idx, t_rel, s_cur_mode, l_id, true);
                        }
                        if (tid == 0u) {
                            const uint32_t bt32  = (tb_l + 32u <= cur_nt) ? 32u : (cur_nt - tb_l);
                            const uint32_t mpb_w = s_cur_min_pack_bt;
                            s_bp_bt[0]   = bt32;
                            s_bp_pack[0] = (bt32 >= mpb_w) ? 1u : 0u;
                            s_bp_sp[0][0] = (t >= bp_t0_l)
                                ? v13_batch_step_ptr<5>(args.bp, tb_l, bt32, s_cur_alloc_steps, mpb_w, (uint32_t)(t - bp_t0_l), false) : nullptr;
                        }
                        __syncthreads();

                        const uint2 af0 = g_a_cta[lane_id];
                        const uint2 af1 = g_a_cta[32u | lane_id];
                        uint8_t* const sp = s_bp_sp[0][0];

                        #pragma unroll 1
                        for (uint32_t g16 = g16_base; g16 < (N_STATES >> 4); g16 += tw) {
                            const uint32_t db0 = g16 << 4, db1 = db0 | 8u, s0_b = g16 >> 1;
                            const uint32_t* lut_p = g_q7x_lut_pre4 + (db0 | g);
                            const uint2*    dp_p  = dp_in + (size_t)(s0_b * 8u + g);
                            uint2 dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
                            uint32_t pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                            uint32_t pb = load_b ? ld_lut_el_u32(lut_p + 8u, pol_el) : 0u;
                            lut_p += LUT_STEP;
                            uint32_t b01_0a = HMAX2, b23_0a = HMAX2, k01_0a = 0u, k23_0a = 0u;
                            uint32_t b01_1a = HMAX2, b23_1a = HMAX2, k01_1a = 0u, k23_1a = 0u;
                            uint32_t b01_0b = HMAX2, b23_0b = HMAX2, k01_0b = 0u, k23_0b = 0u;
                            uint32_t b01_1b = HMAX2, b23_1b = HMAX2, k01_1b = 0u, k23_1b = 0u;

                            #pragma unroll 1
                            for (uint32_t ks = 0u; ks < KS_LAST1; ks += 0x00010001u) {
                                uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                                uint32_t c01_0 = __byte_perm(dp.x, dp.x, 0x1010), c23_0 = __byte_perm(dp.x, dp.x, 0x3232);
                                uint32_t c01_1 = __byte_perm(dp.y, dp.y, 0x1010), c23_1 = __byte_perm(dp.y, dp.y, 0x3232);
                                dp = ld_dp_na_el_u64(dp_p, pol_el); dp_p += DP_STEP;
                                uint32_t d0, d1, d2, d3;
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01_0, c23_0);
                                mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0a, c01_1, c23_1);
                                uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                pb = load_b ? ld_lut_el_u32(lut_p + 8u, pol_el) : 0u; lut_p += LUT_STEP;
                                h2_argmin_update(d0, b01_0a, k01_0a, ks); h2_argmin_update(d1, b23_0a, k23_0a, ks);
                                h2_argmin_update(d2, b01_1a, k01_1a, ks); h2_argmin_update(d3, b23_1a, k23_1a, ks);
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01_0, c23_0);
                                mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0b, c01_1, c23_1);
                                h2_argmin_update(d0, b01_0b, k01_0b, ks); h2_argmin_update(d1, b23_0b, k23_0b, ks);
                                h2_argmin_update(d2, b01_1b, k01_1b, ks); h2_argmin_update(d3, b23_1b, k23_1b, ks);
                            }
                            {
                                uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                uint32_t c01_0 = __byte_perm(dp.x, dp.x, 0x1010), c23_0 = __byte_perm(dp.x, dp.x, 0x3232);
                                uint32_t c01_1 = __byte_perm(dp.y, dp.y, 0x1010), c23_1 = __byte_perm(dp.y, dp.y, 0x3232);
                                uint32_t d0, d1, d2, d3;
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01_0, c23_0);
                                mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0a, c01_1, c23_1);
                                h2_argmin_update(d0, b01_0a, k01_0a, KS_LAST1); h2_argmin_update(d1, b23_0a, k23_0a, KS_LAST1);
                                h2_argmin_update(d2, b01_1a, k01_1a, KS_LAST1); h2_argmin_update(d3, b23_1a, k23_1a, KS_LAST1);
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01_0, c23_0);
                                mma_m16n8k8_f16_f16(d2, d3, af1.x, af1.y, b0b, c01_1, c23_1);
                                h2_argmin_update(d0, b01_0b, k01_0b, KS_LAST1); h2_argmin_update(d1, b23_0b, k23_0b, KS_LAST1);
                                h2_argmin_update(d2, b01_1b, k01_1b, KS_LAST1); h2_argmin_update(d3, b23_1b, k23_1b, KS_LAST1);
                            }

                            st_dp_na_el_u64(&dp_out[(size_t)(db0 + n0) * 8u + g], make_uint2(__byte_perm(b01_0a, b23_0a, 0x5410), __byte_perm(b01_1a, b23_1a, 0x5410)), pol_el);
                            st_dp_na_el_u64(&dp_out[(size_t)(db0 + n1) * 8u + g], make_uint2(__byte_perm(b01_0a, b23_0a, 0x7632), __byte_perm(b01_1a, b23_1a, 0x7632)), pol_el);
                            st_dp_na_el_u64(&dp_out[(size_t)(db1 + n0) * 8u + g], make_uint2(__byte_perm(b01_0b, b23_0b, 0x5410), __byte_perm(b01_1b, b23_1b, 0x5410)), pol_el);
                            st_dp_na_el_u64(&dp_out[(size_t)(db1 + n1) * 8u + g], make_uint2(__byte_perm(b01_0b, b23_0b, 0x7632), __byte_perm(b01_1b, b23_1b, 0x7632)), pol_el);

                            if (sp != nullptr) {
                                if (s_bp_pack[0]) {
                                    flush_bp_v13_pack40_n8_b5_cs(sp, db0 >> 3, k01_0a, k23_0a, k01_1a, k23_1a, lane_id, pol_ef);
                                    flush_bp_v13_pack40_n8_b5_cs(sp, db1 >> 3, k01_0b, k23_0b, k01_1b, k23_1b, lane_id, pol_ef);
                                } else {
                                    const uint32_t bt32 = s_bp_bt[0];
                                    flush_bp_v13_planar_tail_n8<5>(sp, bt32, db0 >> 3, k01_0a, k23_0a, k01_1a, k23_1a, g, t_in, pol_ef);
                                    flush_bp_v13_planar_tail_n8<5>(sp, bt32, db1 >> 3, k01_0b, k23_0b, k01_1b, k23_1b, g, t_in, pol_ef);
                                }
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                    }
                    if (tid == 0u) s_dp_bank = dp_bk;
                    __syncthreads();
                } else {
                    // --- B=5 M=16 x N=16 1-step (12t/8t & Phase C: 1 DP read per 2 N=8 tiles, warp-uniform BRA.U!) ---
                    const uint32_t g16_base = __shfl_sync(0xFFFFFFFFu, warp_id * gridDim.x + blockIdx.x, 0);
                    const uint32_t tw = 32u * gridDim.x;
                    uint32_t dp_bk = s_dp_bank;
                    #pragma unroll 1
                    for (; t < s_cur_t_lim; ++t) {
                        const uint32_t tb_l    = s_tile_base;
                        const uint32_t cur_nt  = s_cur_n_tiles;
                        const int      t_rel   = t - s_cur_t_start;
                        const int      bp_t0_l = s_cur_bp_t0;
                        const uint32_t* dp_in  = reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk));
                        uint32_t*       dp_out = reinterpret_cast<uint32_t*>(bank_ptr(dp_bk ^ 1u));

                        if (tid < 32u) {
                            const uint32_t q_idx = (uint32_t)(t + s_cur_offset) & 63u;
                            g_a_cta[tid] = make_v13_h2_a_frag_lane<5, 1>(
                                s_cur_X, dp_in, s_init_p[0],
                                tb_l, 0u, cur_nt, q_idx, t_rel, s_cur_mode, tid, true);
                        }
                        if (tid == 0u) {
                            const uint32_t bt32 = cur_nt - tb_l;
                            s_bp_bt[0] = bt32;
                            s_bp_sp[0][0] = (t >= bp_t0_l)
                                ? v13_batch_step_ptr<5>(args.bp, tb_l, bt32, s_cur_alloc_steps, s_cur_min_pack_bt, (uint32_t)(t - bp_t0_l), false) : nullptr;
                        }
                        __syncthreads();

                        const uint2 af0 = g_a_cta[lane_id];
                        uint8_t* const sp = s_bp_sp[0][0];
                        const uint32_t bt32 = s_bp_bt[0];

                        #pragma unroll 1
                        for (uint32_t g16 = g16_base; g16 < (N_STATES >> 4); g16 += tw) {
                            const uint32_t db0 = g16 << 4, db1 = db0 | 8u, s0_b = g16 >> 1;
                            const uint32_t* lut_p = g_q7x_lut_pre4 + (db0 | g);
                            const uint32_t* dp_p  = dp_in + (size_t)(s0_b * 8u + g);
                            uint32_t dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP;
                            uint32_t pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                            uint32_t pb = load_b ? ld_lut_el_u32(lut_p + 8u, pol_el) : 0u;
                            lut_p += LUT_STEP;
                            uint32_t b01a = HMAX2, b23a = HMAX2, k01a = 0u, k23a = 0u;
                            uint32_t b01b = HMAX2, b23b = HMAX2, k01b = 0u, k23b = 0u;

                            #pragma unroll 1
                            for (uint32_t ks = 0u; ks < KS_LAST1; ks += 0x00010001u) {
                                uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                pa = load_b ? ld_lut_el_u32(lut_p, pol_el) : 0u;
                                uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                                dp = ld_dp_na_el_u32(dp_p, pol_el); dp_p += DP_STEP;
                                uint32_t d0, d1;
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                                uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                pb = load_b ? ld_lut_el_u32(lut_p + 8u, pol_el) : 0u; lut_p += LUT_STEP;
                                h2_argmin_update(d0, b01a, k01a, ks); h2_argmin_update(d1, b23a, k23a, ks);
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                                h2_argmin_update(d0, b01b, k01b, ks); h2_argmin_update(d1, b23b, k23b, ks);
                            }
                            {
                                uint32_t b0a = decode_pre4_b0(pa, load_b, perm_sel, s_b0_off);
                                uint32_t b0b = decode_pre4_b0(pb, load_b, perm_sel, s_b0_off);
                                uint32_t c01 = __byte_perm(dp, dp, 0x1010), c23 = __byte_perm(dp, dp, 0x3232);
                                uint32_t d0, d1;
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0a, c01, c23);
                                h2_argmin_update(d0, b01a, k01a, KS_LAST1); h2_argmin_update(d1, b23a, k23a, KS_LAST1);
                                mma_m16n8k8_f16_f16(d0, d1, af0.x, af0.y, b0b, c01, c23);
                                h2_argmin_update(d0, b01b, k01b, KS_LAST1); h2_argmin_update(d1, b23b, k23b, KS_LAST1);
                            }

                            st_dp_na_el_u32(&dp_out[(size_t)(db0 + n0) * 8u + g], __byte_perm(b01a, b23a, 0x5410), pol_el);
                            st_dp_na_el_u32(&dp_out[(size_t)(db0 + n1) * 8u + g], __byte_perm(b01a, b23a, 0x7632), pol_el);
                            st_dp_na_el_u32(&dp_out[(size_t)(db1 + n0) * 8u + g], __byte_perm(b01b, b23b, 0x5410), pol_el);
                            st_dp_na_el_u32(&dp_out[(size_t)(db1 + n1) * 8u + g], __byte_perm(b01b, b23b, 0x7632), pol_el);

                            if (sp != nullptr) {
                                flush_bp_v13_planar_m16_n8<5>(sp, bt32, db0 >> 3, k01a, k23a, g, t_in, pol_ef);
                                flush_bp_v13_planar_m16_n8<5>(sp, bt32, db1 >> 3, k01b, k23b, g, t_in, pol_ef);
                            }
                        }
                        grid_barrier_v13(args.barrier, s_barrier_exp);
                        dp_bk ^= 1u;
                    }
                    if (tid == 0u) s_dp_bank = dp_bk;
                    __syncthreads();
                }
            }

            // Phase B WAVA Checkpoint Evaluation (runs ONCE at end of wave in Phase A!)
            if (s_cur_is_wava != 0u) {
                const uint32_t tb  = s_tile_base;
                const uint32_t rem = s_cur_n_tiles - tb;
                const uint32_t wn  = ((uint32_t)s_wave_M < rem) ? (uint32_t)s_wave_M : rem;
                if (s_wave_is_biwava != 0u) {
                    const uint8_t* const t_cuts = g_wava_cache[s_active_slot_idx].tile_cut;
                    const bool is_gss_l = (s_cur_is_gss != 0u);
                    const int  dp_m_bi  = s_wave_dp_mode;
                    bool b5_tail_done = false;
                    if constexpr (B == 5) {
                        if (dp_m_bi == 8 || dp_m_bi == 9) {
                            // --- V16.1b B=5 12t/8t Concurrent 32+16 CTA Fwd+Bwd + Tail Eval ---
                            const void* dpf_c = nullptr;
                            const void* dpb_c = nullptr;
                            if (dp_m_bi == 8) {
                                if (is_gss_l) {
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                                    w12_b5_12t8t_conc_qmma_2s<false, true>(
                                        g_dp_buf, s_dyn_smem, s_cur_X, t_cuts, s_n2_e4, &s_b5_tiles[0][0],
                                        args.bp, args.barrier, s_barrier_exp, tb, s_cur_n_tiles, dpf_c, dpb_c);
#else
                                    v16_b5_12t8t_conc_2s<false, true>(
                                        g_dp_buf, s_dyn_smem, s_cur_X, t_cuts, s_c7, &s_b5_tiles[0][0],
                                        args.bp, args.barrier, s_barrier_exp, tb, s_cur_n_tiles, dpf_c, dpb_c);
#endif
                                    w11_b5_tail_collect_and_eval<12u, true>(
                                        dpf_c, dpb_c, s_cur_X, args.bp, s_dyn_smem, &g_wava_cache[s_active_slot_idx],
                                        args.barrier, s_barrier_exp, tb, wn, s_cur_n_tiles);
                                } else {
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                                    w12_b5_12t8t_conc_qmma_2s<false, false>(
                                        g_dp_buf, s_dyn_smem, s_cur_X, t_cuts, s_n2_e4, &s_b5_tiles[0][0],
                                        args.bp, args.barrier, s_barrier_exp, tb, s_cur_n_tiles, dpf_c, dpb_c);
#else
                                    v16_b5_12t8t_conc_2s<false, false>(
                                        g_dp_buf, s_dyn_smem, s_cur_X, t_cuts, s_c7, &s_b5_tiles[0][0],
                                        args.bp, args.barrier, s_barrier_exp, tb, s_cur_n_tiles, dpf_c, dpb_c);
#endif
                                    w11_b5_tail_collect_and_eval<12u, false>(
                                        dpf_c, dpb_c, s_cur_X, args.bp, s_dyn_smem, &g_wava_cache[s_active_slot_idx],
                                        args.barrier, s_barrier_exp, tb, wn, s_cur_n_tiles);
                                }
                            } else {
                                if (is_gss_l) {
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                                    w12_b5_12t8t_conc_qmma_2s<true, true>(
                                        g_dp_buf, s_dyn_smem, s_cur_X, t_cuts, s_n2_e4, &s_b5_tiles[0][0],
                                        args.bp, args.barrier, s_barrier_exp, tb, s_cur_n_tiles, dpf_c, dpb_c);
#else
                                    v16_b5_12t8t_conc_2s<true, true>(
                                        g_dp_buf, s_dyn_smem, s_cur_X, t_cuts, s_c7, &s_b5_tiles[0][0],
                                        args.bp, args.barrier, s_barrier_exp, tb, s_cur_n_tiles, dpf_c, dpb_c);
#endif
                                    w11_b5_tail_collect_and_eval<8u, true>(
                                        dpf_c, dpb_c, s_cur_X, args.bp, s_dyn_smem, &g_wava_cache[s_active_slot_idx],
                                        args.barrier, s_barrier_exp, tb, wn, s_cur_n_tiles);
                                } else {
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                                    w12_b5_12t8t_conc_qmma_2s<true, false>(
                                        g_dp_buf, s_dyn_smem, s_cur_X, t_cuts, s_n2_e4, &s_b5_tiles[0][0],
                                        args.bp, args.barrier, s_barrier_exp, tb, s_cur_n_tiles, dpf_c, dpb_c);
#else
                                    v16_b5_12t8t_conc_2s<true, false>(
                                        g_dp_buf, s_dyn_smem, s_cur_X, t_cuts, s_c7, &s_b5_tiles[0][0],
                                        args.bp, args.barrier, s_barrier_exp, tb, s_cur_n_tiles, dpf_c, dpb_c);
#endif
                                    w11_b5_tail_collect_and_eval<8u, false>(
                                        dpf_c, dpb_c, s_cur_X, args.bp, s_dyn_smem, &g_wava_cache[s_active_slot_idx],
                                        args.barrier, s_barrier_exp, tb, wn, s_cur_n_tiles);
                                }
                            }
                            b5_tail_done = true;
                        } else if (dp_m_bi == 6 || dp_m_bi == 7) {
                            // --- V16.1b B=5 72t/36t Tail Backward DP + Tail Eval ---
                            const uint32_t dp_bk_f  = s_dp_bank;
                            const uint32_t bwd_bk0  = (dp_bk_f == 0u) ? 1u : 0u;
                            const uint32_t bwd_xor  = bwd_bk0 ^ 2u;
                            uint32_t       bwd_bk   = bwd_bk0;
                            const uint32_t gtid     = blockIdx.x * blockDim.x + tid;
                            const uint32_t gstride  = gridDim.x * blockDim.x;
                            const uint32_t total_u2 = (dp_m_bi == 6) ? (3u * N_STATES * 4u) : (3u * N_STATES * 2u);
                            uint2* const   bwd_init = bank_ptr(bwd_bk0);
                            w12_zero_dp_u64(bwd_init, total_u2, gtid, gstride);
                            if (blockIdx.x == 0u && tid < ((dp_m_bi == 6) ? 72u : 36u)) {
                                st_cg_u32(&g_e2m6_mq[0][tid], 255u);
                                st_cg_u32(&g_e2m6_mq[1][tid], 255u);
                                st_cg_u32(&g_e2m6_mq[2][tid], 255u);
                            }
                            grid_barrier_v13(args.barrier, s_barrier_exp);
                            const int    ov_cur  = is_gss_l ? v16_gss_ov<5>() : v15_ov<5>();
                            const int    tb_n    = is_gss_l ? (32 + ov_cur) : v15_tb<5>();
                            const size_t bwd_off = (dp_m_bi == 6)
                                ? (is_gss_l ? v16_b5_tail_bwd_off<24u, true>() : v16_b5_tail_bwd_off<24u, false>())
                                : (is_gss_l ? v16_b5_tail_bwd_off<12u, true>() : v16_b5_tail_bwd_off<12u, false>());
                            const size_t str_t   = (dp_m_bi == 6) ? v16_b5_tail_step_stride<24u>() : v16_b5_tail_step_stride<12u>();
                            uint2* const g_a_cta = g_a_b5[blockIdx.x & 63u];
                            uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;
                            #pragma unroll 1
                            for (int kb = 0; kb < tb_n; kb += 2) {
                                const uint32_t cur_nt = s_cur_n_tiles;
                                const uint32_t q0_log = (uint32_t)(64 + ov_cur - 1 - kb) & 63u;
                                const uint32_t q1_log = (uint32_t)(64 + ov_cur - 2 - kb) & 63u;
                                if (dp_m_bi == 6) {
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                                    if (tid < 384u) {
                                        const uint32_t w_l   = tid >> 7;
                                        const uint32_t st_o  = (tid >> 6) & 1u;
                                        const uint32_t sub_m = (tid >> 5) & 1u;
                                        const uint32_t l_id  = tid & 31u;
                                        g_a_cta[tid] = (W13_PHA_TURBO != 0)
                                            ? w13_build_a_scaled_e4(s_cur_X, tb + w_l * 24u + (sub_m << 4), cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts)
                                            : w11_build_a_scaled_e4(s_cur_X, tb + w_l * 24u + (sub_m << 4), cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts);
                                    } else if (tid >= 384u && tid < 480u) {
                                        const uint32_t idx   = tid - 384u;
                                        const uint32_t w_l   = idx >> 5;
                                        const uint32_t st_o  = (idx >> 4) & 1u;
                                        const uint32_t sub_m = (idx >> 3) & 1u;
                                        const uint32_t g_i   = idx & 7u;
                                        w12_build_b5_tail_shifts_pair<24u>(
                                            &s_b5_tiles[0][0] + 24u, s_cur_X, g_e2m6_mq[mq_in],
                                            tb + w_l * 24u, w_l * 24u, cur_nt, q0_log, q1_log,
                                            kb, st_o, idx, sub_m, g_i, t_cuts);
                                    }
#else
                                    if (tid < 384u) {
                                        const uint32_t w_l   = tid >> 7;
                                        const uint32_t st_o  = (tid >> 6) & 1u;
                                        const uint32_t sub_m = (tid >> 5) & 1u;
                                        const uint32_t l_id  = tid & 31u;
                                        g_a_cta[tid] = make_v13_a_e2m6<5>(
                                            s_cur_X, g_e2m6_mq[mq_in], tb + w_l * 24u + (sub_m << 4), w_l * 24u + (sub_m << 4),
                                            cur_nt, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), false, t_cuts);
                                    }
#endif
                                    if (tid < 3u) {
                                        uint8_t* const bp_b = args.bp + (size_t)(tb + tid * 24u) * 64u * (size_t)N_STATES + bwd_off;
                                        s_bp_sp[0][tid] = bp_b + (size_t)kb * str_t;
                                        s_bp_sp[1][tid] = bp_b + (size_t)(kb + 1) * str_t;
                                    }
                                    if (blockIdx.x == 0u && tid < 72u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                                    __syncthreads();
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                                    if constexpr (W13_PHA_TURBO != 0) {
                                        w13_b5_72t_qmma_bwd_2s(
                                            reinterpret_cast<const uint32_t*>(bank_ptr(bwd_bk)),
                                            reinterpret_cast<uint32_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                            s_dyn_smem, g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u);
                                    } else {
                                        w12_b5_72t_qmma_bwd_2s(
                                            reinterpret_cast<const uint32_t*>(bank_ptr(bwd_bk)),
                                            reinterpret_cast<uint32_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                            s_dyn_smem, g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u);
                                    }
#else
                                    v16_b5_72t_bwd_2s(
                                        reinterpret_cast<const uint32_t*>(bank_ptr(bwd_bk)),
                                        reinterpret_cast<uint32_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                        s_dyn_smem, g_a_cta, s_c7, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u, pol_el, pol_ef);
#endif
                                } else {
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                                    if (tid < 192u) {
                                        const uint32_t w_l  = tid >> 6;
                                        const uint32_t st_o = (tid >> 5) & 1u;
                                        const uint32_t l_id = tid & 31u;
                                        s_dyn_smem[8192u + tid] = w11_build_a_scaled_e4(
                                            s_cur_X, tb + w_l * 12u, cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts);
                                    } else if (tid >= 192u && tid < 240u) {
                                        const uint32_t idx  = tid - 192u;
                                        const uint32_t w_l  = idx >> 4;
                                        const uint32_t st_o = (idx >> 3) & 1u;
                                        const uint32_t g_i  = idx & 7u;
                                        w12_build_b5_tail_shifts_pair<12u>(
                                            reinterpret_cast<uint32_t*>(s_dyn_smem + 8384u),
                                            s_cur_X, g_e2m6_mq[mq_in], tb + w_l * 12u, w_l * 12u, cur_nt,
                                            q0_log, q1_log, kb, st_o, idx, 0u, g_i, t_cuts);
                                    }
#else
                                    if (tid < 192u) {
                                        const uint32_t w_l  = tid >> 6;
                                        const uint32_t st_o = (tid >> 5) & 1u;
                                        const uint32_t l_id = tid & 31u;
                                        g_a_cta[tid] = make_v13_a_e2m6<5>(
                                            s_cur_X, g_e2m6_mq[mq_in], tb + w_l * 12u, w_l * 12u,
                                            cur_nt, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), false, t_cuts);
                                    }
#endif
                                    if (tid < 3u) {
                                        uint8_t* const bp_b = args.bp + (size_t)(tb + tid * 12u) * 64u * (size_t)N_STATES + bwd_off;
                                        s_bp_sp[0][tid] = bp_b + (size_t)kb * str_t;
                                        s_bp_sp[1][tid] = bp_b + (size_t)(kb + 1) * str_t;
                                    }
                                    if (blockIdx.x == 0u && tid < 36u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                                    __syncthreads();
#if W12_B5_TAIL_QMMA && W11_MMA_B5
                                    w12_b5_36t_qmma_bwd_2s(
                                        reinterpret_cast<const uint16_t*>(bank_ptr(bwd_bk)),
                                        reinterpret_cast<uint16_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                        s_dyn_smem, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u);
#else
                                    v16_b5_36t_bwd_2s(
                                        reinterpret_cast<const uint16_t*>(bank_ptr(bwd_bk)),
                                        reinterpret_cast<uint16_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                        s_dyn_smem, g_a_cta, s_c7, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], 3u, pol_el, pol_ef);
#endif
                                }
                                grid_barrier_v13(args.barrier, s_barrier_exp);
                                bwd_bk ^= bwd_xor;
                                const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                            }
                            if (dp_m_bi == 6) {
                                if (is_gss_l) w11_b5_tail_collect_and_eval<24u, true>(bank_ptr(dp_bk_f), bank_ptr(bwd_bk), s_cur_X, args.bp, s_dyn_smem, &g_wava_cache[s_active_slot_idx], args.barrier, s_barrier_exp, tb, wn, s_cur_n_tiles);
                                else          w11_b5_tail_collect_and_eval<24u, false>(bank_ptr(dp_bk_f), bank_ptr(bwd_bk), s_cur_X, args.bp, s_dyn_smem, &g_wava_cache[s_active_slot_idx], args.barrier, s_barrier_exp, tb, wn, s_cur_n_tiles);
                            } else {
                                if (is_gss_l) w11_b5_tail_collect_and_eval<12u, true>(bank_ptr(dp_bk_f), bank_ptr(bwd_bk), s_cur_X, args.bp, s_dyn_smem, &g_wava_cache[s_active_slot_idx], args.barrier, s_barrier_exp, tb, wn, s_cur_n_tiles);
                                else          w11_b5_tail_collect_and_eval<12u, false>(bank_ptr(dp_bk_f), bank_ptr(bwd_bk), s_cur_X, args.bp, s_dyn_smem, &g_wava_cache[s_active_slot_idx], args.barrier, s_barrier_exp, tb, wn, s_cur_n_tiles);
                            }
                            grid_barrier_v13(args.barrier, s_barrier_exp);
                            b5_tail_done = true;
                        }
                    }
                    if (!b5_tail_done) {
                    // --- V15 BI-WAVA Backward DP Pass (Banks {bwd_bk0, 2}; leaves DP_f in dp_bk_f untouched!) ---
                    const uint32_t dp_bk_f  = s_dp_bank;
                    const uint32_t bwd_bk0  = (dp_bk_f == 0u) ? 1u : 0u;
                    const uint32_t bwd_xor  = bwd_bk0 ^ 2u;
                    uint32_t       bwd_bk   = bwd_bk0;
                    const uint32_t gtid     = blockIdx.x * blockDim.x + tid;
                    const uint32_t gstride  = gridDim.x * blockDim.x;
                    const uint32_t total_u2 = (dp_m_bi == 10) ? (N_STATES * 4u) : ((uint32_t)s_W_wave * N_STATES * 8u);
                    uint2* const   bwd_init = bank_ptr(bwd_bk0);
                    w12_zero_dp_u64(bwd_init, total_u2, gtid, gstride);
                    if (blockIdx.x == 0u && tid < 144u) {
                        st_cg_u32(&g_e2m6_mq[0][tid], 255u);
                        st_cg_u32(&g_e2m6_mq[1][tid], 255u);
                        st_cg_u32(&g_e2m6_mq[2][tid], 255u);
                    }
                    v16_biwava_zero_bkt_cnt(wn);
                    grid_barrier_v13(args.barrier, s_barrier_exp);

                    const int  ov_cur     = is_gss_l ? v16_gss_ov<B>() : v15_ov<B>();
                    const int  tb_n       = is_gss_l ? (32 + ov_cur) : v15_tb<B>();
                    const size_t bwd_off  = is_gss_l ? v15_bwd_bp_off<B, true>() : v15_bwd_bp_off<B, false>();
                    const uint32_t k_use  = is_gss_l ? v16_gss_k<B>() : ((B == 3) ? V15_K_B3 : ((B == 4) ? V15_K_B4 : V15_K_B5));
                    uint32_t mq_in = 2u, mq_out = 0u, mq_clr = 1u;

                    if constexpr (B == 3) {
                        if (dp_m_bi == 10) {
                            uint2* const s_a_3s   = s_dyn_smem + 8192u;
                            uint8_t** const s_bp3 = &s_bp_sp[0][0];
                            #pragma unroll 1
                            for (int kb = 0; kb < tb_n; kb += 3) {
                                const uint32_t cur_nt = s_cur_n_tiles;
                                if (tid < 192u) {
                                    const uint32_t st_o  = tid >> 6;
                                    const uint32_t sub_m = (tid >> 5) & 1u;
                                    const uint32_t l_id  = tid & 31u;
                                    const uint32_t q_log = (uint32_t)(64 + ov_cur - 1 - kb - (int)st_o) & 63u;
                                    s_a_3s[tid] = w11_build_a_scaled_e4(
                                        s_cur_X, tb + (sub_m << 4), cur_nt, q_log, l_id, t_cuts);
                                } else if (tid >= 256u && tid < 272u) {
                                    w12_build_b3_m32_3s_shifts(
                                        reinterpret_cast<uint32_t*>(s_a_3s + 192u),
                                        s_cur_X, g_e2m6_mq[mq_in], tb, cur_nt,
                                        (uint32_t)(64 + ov_cur - 1 - kb) & 63u,
                                        (uint32_t)(64 + ov_cur - 2 - kb) & 63u,
                                        (uint32_t)(64 + ov_cur - 3 - kb) & 63u,
                                        kb, tid - 256u, t_cuts);
                                }
                                if (tid < 3u) {
                                    uint8_t* const bp_b = args.bp + (size_t)tb * 64u * (size_t)N_STATES + bwd_off;
                                    const size_t   str  = (size_t)N_STATES * 12u;
                                    s_bp3[tid] = (tb < cur_nt) ? (bp_b + (size_t)(kb + (int)tid) * str) : nullptr;
                                }
                                if (tid < 32u) s_lm_mq[tid] = 255u;
                                if (blockIdx.x == 0u && tid < 32u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                                __syncthreads();
#if W11_MMA_B3 && (W12_L2_PIN_B3 != 0)
                                const bool is_last = (kb + 3 >= tb_n);
                                if (is_last) {
                                    w12_b3_m32_bwd_3s<true>(
                                        reinterpret_cast<const uint32_t*>(bank_ptr(bwd_bk)),
                                        reinterpret_cast<uint32_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                        reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 192u), s_n2_e4, s_lm_mq, s_bp3,
                                        reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk_f)));
                                } else {
                                    w12_b3_m32_bwd_3s<false>(
                                        reinterpret_cast<const uint32_t*>(bank_ptr(bwd_bk)),
                                        reinterpret_cast<uint32_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                        reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 192u), s_n2_e4, s_lm_mq, s_bp3, nullptr);
                                }
#endif
                                __syncthreads();
                                if (tid < 32u) atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                                grid_barrier_v13(args.barrier, s_barrier_exp);
                                bwd_bk ^= bwd_xor;
                                const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                            }
                        } else if (V16_B3_3S != 0 && ((tb_n % 3) == 0)) {
                            uint2* const s_a_3s   = s_dyn_smem + 8192u;
                            uint8_t** const s_bp6 = &s_bp_sp[0][0];
                            #pragma unroll 1
                            for (int kb = 0; kb < tb_n; kb += 3) {
                                const uint32_t cur_nt = s_cur_n_tiles;
                                const bool is_last    = (kb + 3 >= tb_n);
                                if (tid < 384u) {
                                    const uint32_t st_o  = tid >> 7;
                                    const uint32_t sub_m = (tid >> 5) & 3u;
                                    const uint32_t l_id  = tid & 31u;
                                    const uint32_t q_log = (uint32_t)(64 + ov_cur - 1 - kb - (int)st_o) & 63u;
#if W11_MMA_B3
                                    s_a_3s[tid] = (W13_PHA_TURBO != 0)
                                        ? w13_build_a_scaled_e4(s_cur_X, tb + (sub_m << 4), cur_nt, q_log, l_id, t_cuts)
                                        : w11_build_a_scaled_e4(s_cur_X, tb + (sub_m << 4), cur_nt, q_log, l_id, t_cuts);
#elif V18_QMMA_B3
                                    s_a_3s[tid] = v18_build_a_e4_nt<3>(
                                        s_cur_X, g_e2m6_mq[mq_in], tb + (sub_m << 4), (sub_m << 4),
                                        cur_nt, q_log, kb, l_id, (st_o == 0u), 0.5f, 0.5f, t_cuts);
#else
                                    s_a_3s[tid] = v16_make_a_e2m6_3s<3>(
                                        s_cur_X, g_e2m6_mq[mq_in], tb + (sub_m << 4), (sub_m << 4),
                                        cur_nt, q_log, kb, l_id, st_o, t_cuts);
#endif
                                }
#if W11_MMA_B3
                                else if (tid >= 512u && tid < 544u) {
                                    if constexpr (W13_PHA_TURBO != 0 && W13_ST0_STAMP_B3 != 0) {
                                        w13_build_b3_3s_shifts_stamp(
                                            reinterpret_cast<uint32_t*>(s_a_3s + 384u),
                                            s_cur_X, g_e2m6_mq[mq_in], tb, cur_nt,
                                            (uint32_t)(64 + ov_cur - 1 - kb) & 63u,
                                            (uint32_t)(64 + ov_cur - 2 - kb) & 63u,
                                            (uint32_t)(64 + ov_cur - 3 - kb) & 63u,
                                            kb, tid - 512u, t_cuts);
                                    } else {
                                        w11_build_b3_3s_shifts(
                                            reinterpret_cast<uint32_t*>(s_a_3s + 384u),
                                            s_cur_X, g_e2m6_mq[mq_in], tb, cur_nt,
                                            (uint32_t)(64 + ov_cur - 1 - kb) & 63u,
                                            (uint32_t)(64 + ov_cur - 2 - kb) & 63u,
                                            (uint32_t)(64 + ov_cur - 3 - kb) & 63u,
                                            kb, tid - 512u, t_cuts);
                                    }
                                }
#endif
                                if (tid < 6u) {
                                    const uint32_t st_o  = tid >> 1;
                                    const uint32_t half  = tid & 1u;
                                    const uint32_t tb_s  = tb + (half << 5);
                                    const bool     has_s = (tb_s < cur_nt);
                                    uint8_t* const bp_b  = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES + bwd_off;
                                    const size_t   str   = (size_t)N_STATES * 12u;
                                    s_bp6[tid] = has_s ? (bp_b + (size_t)(kb + (int)st_o) * str) : nullptr;
                                }
                                if (tid < 64u) s_lm_mq[tid] = 255u;
                                if (blockIdx.x == 0u && tid < 64u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                                __syncthreads();

#if W11_MMA_B3
                                if constexpr (W13_PHA_TURBO != 0) {
                                    if (is_last) {
                                        w13_b3_qmma_bwd_3s<true>(
                                            bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                            s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, bank_ptr(dp_bk_f));
                                    } else {
                                        w13_b3_qmma_bwd_3s<false>(
                                            bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                            s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, nullptr);
                                    }
                                } else if constexpr (W12_DP_LD_POLICY != 0 || W12_B5_ST1_OPT != 0) {
                                    if (is_last) {
                                        w12_b3_qmma_bwd_3s<true>(
                                            bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                            s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, bank_ptr(dp_bk_f));
                                    } else {
                                        w12_b3_qmma_bwd_3s<false>(
                                            bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                            s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, nullptr);
                                    }
                                } else {
                                    if (is_last) {
                                        w11_b3_qmma_bwd_3s<true>(
                                            bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                            s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, bank_ptr(dp_bk_f));
                                    } else {
                                        w11_b3_qmma_bwd_3s<false>(
                                            bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                            s_a_3s, reinterpret_cast<uint32_t*>(s_a_3s + 384u), s_n2_e4, s_lm_mq, s_bp6, nullptr);
                                    }
                                }
#elif V18_QMMA_B3
                                if (is_last) {
                                    v18_nt_b3_qmma_bwd_3s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_3s, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp6, bank_ptr(dp_bk_f));
                                } else {
                                    v18_nt_b3_qmma_bwd_3s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_3s, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp6, nullptr);
                                }
#else
                                if (is_last) {
                                    v16_b3_hmma_bwd_3s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_3s, s_c7, s_lm_mq, s_bp6, pol_el, pol_ef, bank_ptr(dp_bk_f));
                                } else {
                                    v16_b3_hmma_bwd_3s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_3s, s_c7, s_lm_mq, s_bp6, pol_el, pol_ef, nullptr);
                                }
#endif
                                if constexpr (!(W11_MMA_B3 != 0 && W13_PHA_TURBO != 0 && W13_FAST_BARRIER != 0)) {
                                    __syncthreads();
                                }
                                if (tid < 64u) {
                                    if constexpr (W13_PHA_TURBO != 0) w13_red_min_global(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                                    else                              atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                                }
                                if constexpr (W13_PHA_TURBO != 0) w13_grid_barrier(args.barrier, s_barrier_exp);
                                else                              grid_barrier_v13(args.barrier, s_barrier_exp);
                                bwd_bk ^= bwd_xor;
                                const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                            }
                        } else {
                            #pragma unroll 1
                            for (int kb = 0; kb < tb_n; kb += 2) {
                                const uint32_t cur_nt = s_cur_n_tiles;
                                const uint32_t q0_log = (uint32_t)(64 + ov_cur - 1 - kb) & 63u;
                                const uint32_t q1_log = (uint32_t)(64 + ov_cur - 2 - kb) & 63u;
                                const bool is_last    = (kb + 2 >= tb_n);
                                if (tid < 256u) {
                                    const uint32_t st_o  = tid >> 7;
                                    const uint32_t sub_m = (tid >> 5) & 3u;
                                    const uint32_t l_id  = tid & 31u;
#if W11_MMA_B3
                                    s_a_flat[tid] = w11_build_a_scaled_e4(
                                        s_cur_X, tb + (sub_m << 4), cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts);
#elif V18_QMMA_B3
                                    s_a_flat[tid] = v18_build_a_e4_nt<3>(
                                        s_cur_X, g_e2m6_mq[mq_in], tb + (sub_m << 4), (sub_m << 4),
                                        cur_nt, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), 0.5f, 0.5f, t_cuts);
#else
                                    s_a_flat[tid] = make_v13_a_e2m6<3>(
                                        s_cur_X, g_e2m6_mq[mq_in], tb + (sub_m << 4), (sub_m << 4),
                                        cur_nt, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), false, t_cuts);
#endif
                                }
#if W11_MMA_B3
                                else if (tid >= 512u && tid < 544u) {
                                    w11_build_b3_2s_shifts(
                                        &s_n2_e4[8], s_cur_X, g_e2m6_mq[mq_in], tb, cur_nt,
                                        q0_log, q1_log, kb, tid - 512u, t_cuts);
                                }
#endif
                                if (tid < 2u) {
                                    const uint32_t tb_s = tb + (tid << 5);
                                    const bool     has_s = (tb_s < cur_nt);
                                    uint8_t* const bp_b  = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES + bwd_off;
                                    const size_t   str   = (size_t)N_STATES * 12u;
                                    s_bp_sp[0][tid] = has_s ? (bp_b + (size_t)kb * str) : nullptr;
                                    s_bp_sp[1][tid] = has_s ? (bp_b + (size_t)(kb + 1) * str) : nullptr;
                                }
                                if (tid < 64u) s_lm_mq[tid] = 255u;
                                if (blockIdx.x == 0u && tid < 64u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                                __syncthreads();

#if W11_MMA_B3
                                if (is_last) {
                                    w11_b3_qmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, &s_n2_e4[8], s_n2_e4, s_lm_mq, s_bp_sp, bank_ptr(dp_bk_f));
                                } else {
                                    w11_b3_qmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, &s_n2_e4[8], s_n2_e4, s_lm_mq, s_bp_sp, nullptr);
                                }
#elif V18_QMMA_B3
                                if (is_last) {
                                    v18_nt_b3_qmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp_sp, bank_ptr(dp_bk_f));
                                } else {
                                    v18_nt_b3_qmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp_sp, nullptr);
                                }
#else
                                if (is_last) {
                                    v16_b3_hmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_c7, s_lm_mq, s_bp_sp, pol_el, pol_ef, bank_ptr(dp_bk_f));
                                } else {
                                    v16_b3_hmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_c7, s_lm_mq, s_bp_sp, pol_el, pol_ef, nullptr);
                                }
#endif
                                __syncthreads();
                                if (tid < 64u) atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                                grid_barrier_v13(args.barrier, s_barrier_exp);
                                bwd_bk ^= bwd_xor;
                                const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                            }
                        }
                    } else if constexpr (B == 4) {
                        if (dp_m_bi == 10) {
                            #pragma unroll 1
                            for (int kb = 0; kb < tb_n; kb += 2) {
                                const uint32_t cur_nt = s_cur_n_tiles;
                                const uint32_t q0_log = (uint32_t)(64 + ov_cur - 1 - kb) & 63u;
                                const uint32_t q1_log = (uint32_t)(64 + ov_cur - 2 - kb) & 63u;
                                if (tid < 128u) {
                                    const uint32_t st_o  = tid >> 6;
                                    const uint32_t sub_m = (tid >> 5) & 1u;
                                    const uint32_t l_id  = tid & 31u;
                                    s_a_flat[(st_o << 7) | (sub_m << 5) | l_id] = w11_build_a_scaled_e4(
                                        s_cur_X, tb + (sub_m << 4), cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts);
                                } else if (tid >= 512u && tid < 544u) {
                                    const uint32_t idx   = tid - 512u;
                                    const uint32_t st_o  = idx >> 4;
                                    const uint32_t sub_m = (idx >> 3) & 1u;
                                    const uint32_t g_i   = idx & 7u;
                                    w11_build_2s_shifts_pair<4, (W11_B4_ST1_STAMP != 0)>(
                                        s_w11_sh_b4, s_cur_X, g_e2m6_mq[mq_in],
                                        tb, 0u, cur_nt, q0_log, q1_log,
                                        kb, st_o, (st_o << 5) | (sub_m << 3) | g_i, sub_m, g_i, t_cuts);
                                }
                                if (tid == 0u) {
                                    const bool     has_s = (tb < cur_nt);
                                    uint8_t* const bp_b  = args.bp + (size_t)tb * 64u * (size_t)N_STATES + bwd_off;
                                    const size_t   str   = (size_t)N_STATES * 16u;
                                    s_bp_sp[0][0] = has_s ? (bp_b + (size_t)kb * str) : nullptr;
                                    s_bp_sp[1][0] = has_s ? (bp_b + (size_t)(kb + 1) * str) : nullptr;
                                }
                                if (tid < 32u) s_lm_mq[tid] = 255u;
                                if (blockIdx.x == 0u && tid < 32u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                                __syncthreads();
#if W11_MMA_B4 && (W12_L2_PIN_B4 != 0)
                                const bool is_last = (kb + 2 >= tb_n);
                                if (is_last) {
                                    w12_b4_m32_bwd_2s<true>(
                                        reinterpret_cast<const uint32_t*>(bank_ptr(bwd_bk)),
                                        reinterpret_cast<uint32_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                        reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp,
                                        reinterpret_cast<const uint32_t*>(bank_ptr(dp_bk_f)));
                                } else {
                                    w12_b4_m32_bwd_2s<false>(
                                        reinterpret_cast<const uint32_t*>(bank_ptr(bwd_bk)),
                                        reinterpret_cast<uint32_t*>(bank_ptr(bwd_bk ^ bwd_xor)),
                                        reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, nullptr);
                                }
#endif
                                __syncthreads();
                                if (tid < 32u) atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                                grid_barrier_v13(args.barrier, s_barrier_exp);
                                bwd_bk ^= bwd_xor;
                                const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                            }
                        } else
                        #pragma unroll 1
                        for (int kb = 0; kb < tb_n; kb += 2) {
                            const uint32_t cur_nt = s_cur_n_tiles;
                            const uint32_t q0_log = (uint32_t)(64 + ov_cur - 1 - kb) & 63u;
                            const uint32_t q1_log = (uint32_t)(64 + ov_cur - 2 - kb) & 63u;
                            const bool is_last    = (kb + 2 >= tb_n);
                            const uint32_t W_loc  = (uint32_t)s_W_wave;
                            if (tid < W_loc * 256u) {
                                const uint32_t w_l   = tid >> 8;
                                const uint32_t st_o  = (tid >> 7) & 1u;
                                const uint32_t sub_m = (tid >> 5) & 3u;
                                const uint32_t l_id  = tid & 31u;
#if W11_MMA_B4
                                s_a_flat[tid] = (W13_PHA_TURBO != 0)
                                    ? w13_build_a_scaled_e4(s_cur_X, tb + (w_l << 6) + (sub_m << 4), cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts)
                                    : w11_build_a_scaled_e4(s_cur_X, tb + (w_l << 6) + (sub_m << 4), cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts);
#elif V18_QMMA_B4
                                s_a_flat[tid] = v18_build_a_e4_nt<4>(
                                    s_cur_X, g_e2m6_mq[mq_in], tb + (w_l << 6) + (sub_m << 4), (w_l << 6) + (sub_m << 4),
                                    cur_nt, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), 0.0f, (st_o == 0u) ? 0.0f : 0.5f, t_cuts);
#else
                                s_a_flat[tid] = make_v13_a_e2m6<4>(
                                    s_cur_X, g_e2m6_mq[mq_in], tb + (w_l << 6) + (sub_m << 4), (w_l << 6) + (sub_m << 4),
                                    cur_nt, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), false, t_cuts);
#endif
                            }
#if W11_MMA_B4
                            else if (tid >= 512u && tid < 512u + W_loc * 64u) {
                                const uint32_t idx   = tid - 512u;
                                const uint32_t w_l   = idx >> 6;
                                const uint32_t st_o  = (idx >> 5) & 1u;
                                const uint32_t sub_m = (idx >> 3) & 3u;
                                const uint32_t g_i   = idx & 7u;
                                w11_build_2s_shifts_pair<4, (W11_B4_ST1_STAMP != 0)>(
                                    s_w11_sh_b4, s_cur_X, g_e2m6_mq[mq_in],
                                    tb + (w_l << 6), (w_l << 6), cur_nt,
                                    q0_log, q1_log, kb, st_o, idx, sub_m, g_i, t_cuts);
                            }
#endif
                            if (tid < W_loc * 2u) {
                                const uint32_t tb_s  = tb + (tid << 5);
                                const bool     has_s = (tb_s < cur_nt);
                                uint8_t* const bp_b  = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES + bwd_off;
                                const size_t   str   = (size_t)N_STATES * 16u;
                                s_bp_sp[0][tid] = has_s ? (bp_b + (size_t)kb * str) : nullptr;
                                s_bp_sp[1][tid] = has_s ? (bp_b + (size_t)(kb + 1) * str) : nullptr;
                            }
                            if (tid < 128u) s_lm_mq[tid] = 255u;
                            if (blockIdx.x == 0u && tid < 128u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                            __syncthreads();

#if W11_MMA_B4
                            if constexpr (W13_PHA_TURBO != 0) {
                                if (is_last) {
                                    w13_b4_qmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, W_loc, bank_ptr(dp_bk_f));
                                } else {
                                    w13_b4_qmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, W_loc, nullptr);
                                }
                            } else if constexpr (W12_L2_PIN_B4 != 0 || W12_DP_LD_POLICY != 0) {
                                if (is_last) {
                                    w12_b4_qmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, W_loc, bank_ptr(dp_bk_f));
                                } else {
                                    w12_b4_qmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, W_loc, nullptr);
                                }
                            } else {
                                if (is_last) {
                                    w11_b4_qmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, W_loc, bank_ptr(dp_bk_f));
                                } else {
                                    w11_b4_qmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                        s_a_flat, s_w11_sh_b4, s_n2_e4, s_lm_mq, s_bp_sp, W_loc, nullptr);
                                }
                            }
#elif V18_QMMA_B4
                            if (is_last) {
                                v18_nt_b4_qmma_bwd_2s<true>(
                                    bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                    s_a_flat, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp_sp, W_loc, bank_ptr(dp_bk_f));
                            } else {
                                v18_nt_b4_qmma_bwd_2s<false>(
                                    bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                    s_a_flat, g_q7x_lut_e4, s_n2_e4, s_lm_mq, s_bp_sp, W_loc, nullptr);
                            }
#else
                            if (is_last) {
                                v16_b4_hmma_bwd_2s<true>(
                                    bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                    s_a_flat, s_c7, s_lm_mq, s_bp_sp, W_loc, pol_el, pol_ef, bank_ptr(dp_bk_f));
                            } else {
                                v16_b4_hmma_bwd_2s<false>(
                                    bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), reinterpret_cast<uint4*>(s_dyn_smem),
                                    s_a_flat, s_c7, s_lm_mq, s_bp_sp, W_loc, pol_el, pol_ef, nullptr);
                            }
#endif
                            if constexpr (!(W11_MMA_B4 != 0 && W13_PHA_TURBO != 0 && W13_FAST_BARRIER != 0)) {
                                __syncthreads();
                            }
                            if (tid < W_loc * 64u) {
                                if constexpr (W13_PHA_TURBO != 0) w13_red_min_global(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                                else                              atomicMin(&g_e2m6_mq[mq_out][tid], s_lm_mq[tid]);
                            }
                            if constexpr (W13_PHA_TURBO != 0) w13_grid_barrier(args.barrier, s_barrier_exp);
                            else                              grid_barrier_v13(args.barrier, s_barrier_exp);
                            bwd_bk ^= bwd_xor;
                            const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                        }
                    } else { // B == 5
                        #pragma unroll 1
                        for (int kb = 0; kb < tb_n; kb += 2) {
                            const uint32_t cur_nt = s_cur_n_tiles;
                            const uint32_t q0_log = (uint32_t)(64 + ov_cur - 1 - kb) & 63u;
                            const uint32_t q1_log = (uint32_t)(64 + ov_cur - 2 - kb) & 63u;
                            const bool is_last    = (kb + 2 >= tb_n);
                            const uint32_t W_loc  = (uint32_t)s_W_wave;
                            uint2* const g_a_cta  = g_a_b5[blockIdx.x & 63u];
                            if (tid < W_loc * 192u) {
                                const uint32_t w_l   = tid / 192u;
                                const uint32_t r     = tid - w_l * 192u;
                                const uint32_t st_o  = (r >= 96u) ? 1u : 0u;
                                const uint32_t rs    = r - st_o * 96u;
                                const uint32_t sub_m = rs >> 5;
                                const uint32_t l_id  = rs & 31u;
#if W11_MMA_B5
                                g_a_cta[tid] = (W13_PHA_TURBO != 0)
                                    ? w13_build_a_scaled_e4(s_cur_X, tb + w_l * 48u + (sub_m << 4), cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts)
                                    : w11_build_a_scaled_e4(s_cur_X, tb + w_l * 48u + (sub_m << 4), cur_nt, (st_o == 0u) ? q0_log : q1_log, l_id, t_cuts);
#elif V18_QMMA_B5
                                g_a_cta[tid] = v18_build_a_e4_nt<5>(
                                    s_cur_X, g_e2m6_mq[mq_in], tb + w_l * 48u + (sub_m << 4), w_l * 48u + (sub_m << 4),
                                    cur_nt, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), 0.0f, 0.0f, t_cuts);
#else
                                g_a_cta[tid] = make_v13_a_e2m6<5>(
                                    s_cur_X, g_e2m6_mq[mq_in], tb + w_l * 48u + (sub_m << 4), w_l * 48u + (sub_m << 4),
                                    cur_nt, (st_o == 0u) ? q0_log : q1_log, kb, l_id, (st_o == 0u), false, t_cuts);
#endif
                            }
#if W11_MMA_B5
                            else if (tid >= 576u && tid < 576u + W_loc * 48u) {
                                const uint32_t idx   = tid - 576u;
                                const uint32_t w_l   = idx / 48u;
                                const uint32_t r     = idx - w_l * 48u;
                                const uint32_t st_o  = (r >= 24u) ? 1u : 0u;
                                const uint32_t rs    = r - st_o * 24u;
                                const uint32_t sub_m = rs >> 3;
                                const uint32_t g_i   = rs & 7u;
                                if constexpr (W13_PHA_TURBO != 0 && W13_B5_ST1_STAMP_OCT != 0) {
                                    w13_build_b5_shifts_oct(
                                        &s_b5_tiles[0][0] + 48u, s_cur_X, g_e2m6_mq[mq_in],
                                        tb + w_l * 48u, w_l * 48u, cur_nt,
                                        q0_log, q1_log, kb, st_o, idx, sub_m, g_i, t_cuts);
                                } else {
                                    w11_build_2s_shifts_pair<5, (W11_B5_ST1_STAMP != 0)>(
                                        &s_b5_tiles[0][0] + 48u, s_cur_X, g_e2m6_mq[mq_in],
                                        tb + w_l * 48u, w_l * 48u, cur_nt,
                                        q0_log, q1_log, kb, st_o, idx, sub_m, g_i, t_cuts);
                                }
                            }
#endif
                            if (tid < W_loc) {
                                const uint32_t tb_s = tb + tid * 48u;
                                uint8_t* const bp_b = args.bp + (size_t)tb_s * 64u * (size_t)N_STATES + bwd_off;
                                const size_t   str  = (size_t)N_STATES * 30u;
                                s_bp_sp[0][tid] = bp_b + (size_t)kb * str;
                                s_bp_sp[1][tid] = bp_b + (size_t)(kb + 1) * str;
                            }
                            if (blockIdx.x == 0u && tid < 144u) st_cg_u32(&g_e2m6_mq[mq_clr][tid], 255u);
                            __syncthreads();

#if W11_MMA_B5
                            if constexpr (W13_PHA_TURBO != 0) {
                                if (is_last) {
                                    w13_b5_qmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                        g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, bank_ptr(dp_bk_f));
                                } else {
                                    w13_b5_qmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                        g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, nullptr);
                                }
                            } else if constexpr (W12_DP_LD_POLICY != 0 || W12_B5_ST1_OPT != 0) {
                                if (is_last) {
                                    w12_b5_qmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                        g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, bank_ptr(dp_bk_f));
                                } else {
                                    w12_b5_qmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                        g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, nullptr);
                                }
                            } else {
                                if (is_last) {
                                    w11_b5_qmma_bwd_2s<true>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                        g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, bank_ptr(dp_bk_f));
                                } else {
                                    w11_b5_qmma_bwd_2s<false>(
                                        bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                        g_a_cta, s_n2_e4, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, nullptr);
                                }
                            }
#elif V18_QMMA_B5
                            if (is_last) {
                                v18_nt_b5_qmma_bwd_2s<true>(
                                    bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                    g_a_cta, g_q7x_lut_e4n2, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, bank_ptr(dp_bk_f));
                            } else {
                                v18_nt_b5_qmma_bwd_2s<false>(
                                    bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                    g_a_cta, g_q7x_lut_e4n2, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, nullptr);
                            }
#else
                            if (is_last) {
                                v16_b5_hmma_bwd_2s<true>(
                                    bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                    g_a_cta, s_c7, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, pol_el, pol_ef, bank_ptr(dp_bk_f));
                            } else {
                                v16_b5_hmma_bwd_2s<false>(
                                    bank_ptr(bwd_bk), bank_ptr(bwd_bk ^ bwd_xor), s_dyn_smem,
                                    g_a_cta, s_c7, &s_b5_tiles[0][0], s_bp_sp, g_e2m6_mq[mq_out], W_loc, pol_el, pol_ef, nullptr);
                            }
#endif
                            if constexpr (W13_PHA_TURBO != 0) w13_grid_barrier(args.barrier, s_barrier_exp);
                            else                              grid_barrier_v13(args.barrier, s_barrier_exp);
                            bwd_bk ^= bwd_xor;
                            const uint32_t tmp_mq = mq_in; mq_in = mq_out; mq_out = mq_clr; mq_clr = tmp_mq;
                        }
                    }

#ifdef V13_INSTRUMENT
                    if (blockIdx.x == 0u && tid == 0u) {
                        const uint64_t now = v13_ns();
                        g_v13_inst[B - 3][5] += (now - inst_t0);
                        g_v13_inst[B - 3][9]++;
                        inst_t2 = now;
                    }
#endif
                    if constexpr (B != 5) {
                        if (dp_m_bi == 10) {
                            w12_biwava_collect_cands_u32<B>(
                                bank_ptr(bwd_bk), g_e2m6_mq[mq_in], s_dyn_smem,
                                args.barrier, s_barrier_exp, wn, k_use);
                        } else {
                            w11_biwava_collect_cands<B>(
                                bank_ptr(bwd_bk), g_e2m6_mq[mq_in], s_dyn_smem,
                                args.barrier, s_barrier_exp, wn, k_use, pol_el, true);
                        }
                    } else {
                        w11_biwava_collect_cands<B>(
                            bank_ptr(bwd_bk), g_e2m6_mq[mq_in], s_dyn_smem,
                            args.barrier, s_barrier_exp, wn, k_use, pol_el, true);
                    }
#ifdef V13_INSTRUMENT
                    if (blockIdx.x == 0u && tid == 0u) {
                        const uint64_t now_c = v13_ns();
                        g_v13_inst[B - 3][14] += (now_c - inst_t2);
                    }
#endif
                    if (is_gss_l) {
                        w11_biwava_eval_dedup<B, true>(
                            s_cur_X, args.bp, bank_ptr(bwd_bk), g_e2m6_mq[mq_in], s_dyn_smem,
                            &g_wava_cache[s_active_slot_idx], tb, wn, s_cur_n_tiles,
                            args.barrier, &s_barrier_exp);
                    } else {
                        w11_biwava_eval_dedup<B, false>(
                            s_cur_X, args.bp, bank_ptr(bwd_bk), g_e2m6_mq[mq_in], s_dyn_smem,
                            &g_wava_cache[s_active_slot_idx], tb, wn, s_cur_n_tiles,
                            args.barrier, &s_barrier_exp);
                    }
                    grid_barrier_v13(args.barrier, s_barrier_exp);
#ifdef V13_INSTRUMENT
                    if (blockIdx.x == 0u && tid == 0u) {
                        const uint64_t now = v13_ns();
                        g_v13_inst[B - 3][6] += (now - inst_t2);
                        inst_t0 = now;
                    }
#endif
                    } else { // b5_tail_done
#ifdef V13_INSTRUMENT
                    if (blockIdx.x == 0u && tid == 0u) {
                        const uint64_t now = v13_ns();
                        g_v13_inst[B - 3][5] += (now - inst_t0);
                        inst_t0 = now;
                    }
#endif
                    }
                } else {
#ifdef V13_INSTRUMENT
                    if (blockIdx.x == 0u && tid == 0u) {
                        const uint64_t now = v13_ns();
                        g_v13_inst[B - 3][5] += (now - inst_t0);
                        if (s_wave_dp_mode == 3) g_v13_inst[B - 3][9]++;
                        inst_t2 = now;
                    }
#endif
                    const bool is_m16_pk = ((B == 4) && (s_wave_dp_mode == 1))
                                        || ((B == 5) && (s_wave_dp_mode == 1) && (s_W_wave >= 2));
                    v13_wava_eval_checkpoint<B>(
                        s_cur_X, args.bp, bank_ptr(s_dp_bank), s_dyn_smem,
                        &g_wava_cache[s_active_slot_idx],
                        tb, wn, s_cur_n_tiles, s_wave_dp_mode, s_mq_final,
                        s_cur_bp_t0, s_cur_min_pack_bt, is_m16_pk, (s_cur_is_gss != 0u), w11_use_short_bridge(is_gss_req));
                    grid_barrier_v13(args.barrier, s_barrier_exp);
#ifdef V13_INSTRUMENT
                    if (blockIdx.x == 0u && tid == 0u) {
                        const uint64_t now = v13_ns();
                        g_v13_inst[B - 3][6] += (now - inst_t2);
                        inst_t0 = now;
                    }
#endif
                }
            }

            // Backward Cone (Phase C Short-Bridge OR Normal V10 mode==2)
#if V13_ENABLE_CONE
            if (s_cur_use_cone != 0u) {
                v13_cone_bwd<B, MAX_W_INIT>(
                    args.bp, args.barrier, s_cur_offset, s_cur_t_lim, s_cur_X, s_end_p,
                    bank_ptr(s_dp_bank),
                    reinterpret_cast<uint32_t*>(bank_ptr(s_dp_bank ^ 1u)),
                    s_dyn_smem, s_barrier_exp,
                    s_tile_base, s_W_wave, s_cur_n_tiles, s_cur_alloc_steps, s_cur_min_pack_bt,
                    (s_wave_dp_mode == 1), (s_cur_b4_m16 != 0u));
                if (s_tile_base + (uint32_t)s_wave_M < s_cur_n_tiles) {
                    grid_barrier_v13(args.barrier, s_barrier_exp);
                }
            }
#endif

            // Final Argmin (ONLY Normal V10 mode==1 fallback when n_tiles > 256!)
            if (s_cur_mode == 1) {
                const uint32_t tb     = s_tile_base;
                const uint32_t nt_end = s_cur_n_tiles;
                const uint32_t wn     = ((uint32_t)s_wave_M < (nt_end - tb)) ? (uint32_t)s_wave_M : (nt_end - tb);
                const int      dp_m   = s_wave_dp_mode;
                const void*    dp_cur = bank_ptr(s_dp_bank);
                #pragma unroll 1
                for (uint32_t t_slot = blockIdx.x; t_slot < wn; t_slot += gridDim.x) {
                    const uint32_t tile_idx = tb + t_slot;
                    const uint32_t g_m   = t_slot & 7u;
                    const uint32_t is_hi = (t_slot >> 3) & 1u;
                    float best_c    = FLT_MAX;
                    uint32_t best_s = 0u;
                    #pragma unroll 1
                    for (uint32_t s = tid; s < N_STATES; s += 1024u) {
                        uint32_t v2;
                        if (dp_m == 1) {
                            const uint32_t w_l = t_slot >> 4;
                            const uint32_t* p  = reinterpret_cast<const uint32_t*>(dp_cur) + (size_t)w_l * (size_t)N_STATES * 8u;
                            v2 = ld_cg_u32(&p[(size_t)s * 8u + g_m]);
                        } else if (dp_m == 2) {
                            const uint32_t w_l   = t_slot >> 6;
                            const uint32_t sub_m = (t_slot >> 4) & 3u;
                            const uint4* p  = reinterpret_cast<const uint4*>(dp_cur) + (size_t)w_l * (size_t)N_STATES * 8u;
                            const uint4 u4  = ld_cg_u128(&p[(size_t)s * 8u + g_m]);
                            v2 = (sub_m == 0u) ? u4.x : ((sub_m == 1u) ? u4.y : ((sub_m == 2u) ? u4.z : u4.w));
                        } else {
                            const uint32_t w_l = t_slot >> 5, sub_m = (t_slot >> 4) & 1u;
                            const uint2* p  = reinterpret_cast<const uint2*>(dp_cur) + (size_t)w_l * (size_t)N_STATES * 8u;
                            const uint2 u2  = ld_cg_u64(&p[(size_t)s * 8u + g_m]);
                            v2 = sub_m ? u2.y : u2.x;
                        }
                        const float v = __half2float(is_hi ? unpack_hi_h(v2) : unpack_lo_h(v2));
                        if (v < best_c) { best_c = v; best_s = s; }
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
                        #pragma unroll 1
                        for (int w = 1; w < 32; ++w) {
                            if (s_mc[w] < fc || (s_mc[w] == fc && s_ms[w] < fs)) { fc = s_mc[w]; fs = s_ms[w]; }
                        }
                        const float pos_c     = fmaxf(fc + 65536.0f, 0.0009765625f);
                        const uint64_t packed = ((uint64_t)__float_as_uint(pos_c) << 32) | (uint64_t)fs;
                        args.best[tile_idx]   = packed;
                    }
                    __syncthreads();
                }
                if (tb + (uint32_t)s_wave_M < nt_end) {
                    grid_barrier_v13(args.barrier, s_barrier_exp);
                }
            }

            __syncthreads();
            if (tid == 0u) s_tile_base = s_tile_base + (uint32_t)s_wave_M;
            __syncthreads();
        }

        // Phase C Backtrack: splice PHASEC_LEN bridge edges with kept optimal trunk into active_slot!
        //   MUST use USE_CG=true (ld_cg_*) because Phase B previously cached args.bp in L1!
        if (run_phase == 1 && s_action == 1u && s_n_unclosed > 0u) {
            grid_barrier_v13(args.barrier, s_barrier_exp);
            const uint32_t n_unc  = s_n_unclosed;
            const bool     b4_m16 = (B == 4) && v13_use_b4_m16(n_unc);
            const uint32_t min_pk = b4_m16 ? 8u : v13_min_pack32<B>(64);
            const int pc_len = w11_phasec_len<B>(is_gss_req);
            const int pc_fb  = w11_phasec_fb_off<B>(is_gss_req);
            const int T_BWD0 = pc_len - T_CONE_START;
            if (tid == 0u) {
                WavaCacheSlot* sl_bt = &g_wava_cache[s_active_slot_idx];
                #pragma unroll 1
                for (uint32_t ui = blockIdx.x; ui < n_unc; ui += gridDim.x) {
                    const uint32_t real_ti   = (uint32_t)ld_cg_u16(&g_wava_unclosed_idx[ui]);
                    const uint32_t psh       = (uint32_t)ld_cg_u8(&sl_bt->pin_shift[real_ti]);
                    const uint32_t slice_tb  = b4_m16 ? (ui & ~15u) : (ui & ~31u);
                    const uint32_t slice_max = b4_m16 ? 16u : 32u;
                    const uint32_t slice_bt  = (slice_tb + slice_max <= n_unc) ? slice_max : (n_unc - slice_tb);
                    const uint32_t ml        = ui - slice_tb;
                    const uint32_t s_start   = (uint32_t)ld_cg_i32(&g_wava_pin_compact[ui]);
                    const uint32_t s_end     = (uint32_t)ld_cg_i32(&g_wava_pin_end_compact[ui]);
                    uint32_t       st        = s_end;
                    #pragma unroll 1
                    for (int t_b = pc_len - 1; t_b >= 0; --t_b) {
                        const bool is_fwd_cone = (V13_ENABLE_CONE != 0) && (t_b < T_CONE_START);
                        const bool is_bwd_cone = (V13_ENABLE_CONE != 0) && (t_b >= T_BWD0);
                        uint32_t pred;
                        if (is_fwd_cone || is_bwd_cone) {
                            const int t_cone = is_fwd_cone ? t_b : (64 - pc_len + t_b);
                            const uint8_t* sp = v13_batch_step_ptr_const<B>(args.bp, slice_tb, slice_bt, 64u, min_pk, (uint32_t)t_b, b4_m16);
                            pred = v13_read_cone_bp_step<B>(sp, slice_bt, ml, t_cone, s_start, st);
                        } else {
                            const bool use_planar = (slice_bt < min_pk);
                            const uint8_t* sp = v13_batch_step_ptr_const<B>(args.bp, slice_tb, slice_bt, 64u, min_pk, (uint32_t)t_b, b4_m16);
                            pred = v13_read_bp_step<B, true>(sp, slice_bt, use_planar, b4_m16, ml, st);
                        }
                        const uint32_t edge = (pred << Ws) | st;
                        st_cg_i32(&sl_bt->edges[real_ti][(uint32_t)((t_b + pc_fb + (int)psh) & 63)], (int32_t)edge);
                        st = edge >> B;
                    }
                    st_cg_u8(&sl_bt->closed[real_ti], 1u);
                }
            }
        }
    }

    // Publish completed WAVA slot (`state = 2u` for search, `3u` GSS_ONE_SHOT for gss_fast!)
    if (s_action == 1u) {
        grid_barrier_v13(args.barrier, s_barrier_exp);
        if (blockIdx.x == 0u && tid == 0u) {
            __threadfence();
            st_release_gpu_u32(&g_wava_cache[s_active_slot_idx].state, (s_cur_is_gss != 0u) ? 3u : 2u);
#ifdef V13_INSTRUMENT
            const uint64_t now = v13_ns();
            if (s_cur_is_gss == 0u) g_v13_inst[B - 3][7] += (now - inst_t1);
            const uint64_t c = g_v13_inst[B - 3][0];
            if (c == 1 || c == 5 || (c % 200) == 0 || (B == 3 && c == 2112) || (B == 4 && c == 1280) || (B == 5 && c == 1920)) {
                printf("[V13_XRAY B=%d S=%d] wava=%llu norm=%llu fp2=%llu last_nt=%llu e2m6=%llu tot_t=%llu tot_unc=%llu (closed=%.1f%% unc>32=%llu) | PhA=%.1fms PhB=%.1fms(col=%.1fms ovf_b=%llu ovf_d=%llu) PhC=%.1fms norm=%.1fms\n",
                    B, S, (unsigned long long)c, (unsigned long long)g_v13_inst[B - 3][1], (unsigned long long)g_v13_inst[B - 3][2],
                    (unsigned long long)g_v13_inst[B - 3][11], (unsigned long long)g_v13_inst[B - 3][9],
                    (unsigned long long)g_v13_inst[B - 3][3], (unsigned long long)g_v13_inst[B - 3][4],
                    100.0 * (double)(g_v13_inst[B - 3][3] - g_v13_inst[B - 3][4]) / (double)(g_v13_inst[B - 3][3] ? g_v13_inst[B - 3][3] : 1),
                    (unsigned long long)g_v13_inst[B - 3][10],
                    (double)g_v13_inst[B - 3][5] * 1e-6, (double)g_v13_inst[B - 3][6] * 1e-6,
                    (double)g_v13_inst[B - 3][14] * 1e-6, (unsigned long long)g_v13_inst[B - 3][12], (unsigned long long)g_v13_inst[B - 3][13],
                    (double)g_v13_inst[B - 3][7] * 1e-6, (double)g_v13_inst[B - 3][8] * 1e-6);
            }
#endif
        }
    }
#ifdef V13_INSTRUMENT
    else if (blockIdx.x == 0u && tid == 0u) {
        g_v13_inst[B - 3][1]++;
        g_v13_inst[B - 3][8] += (v13_ns() - inst_t0);
    }
#endif
}

// ============================================================================
// Unified Backtrack Kernel: k_pair_back<B, QUAD>
// Exact mangled symbol & 14-parameter ABI match to exlr8enc 0.1.24/25/26.
// ============================================================================

template <int B, bool QUAD>
__global__ __launch_bounds__(256, 4)
void k_pair_back(
    const float*    X,          // Ord  0, +0x00
    int32_t         n_tiles,    // Ord  1, +0x08
    int32_t         mode,       // Ord  2, +0x0c
    int32_t         offset,     // Ord  3, +0x10
    int32_t         bp_t0,      // Ord  4, +0x14
    int32_t         t_start,    // Ord  5, +0x18
    int32_t         t_end,      // Ord  6, +0x1c (inclusive!)
    int32_t         S_group,    // Ord  7, +0x20
    const int32_t*  end_state,  // Ord  8, +0x28
    const float*    cb,         // Ord  9, +0x30
    const uint8_t*  bp,         // Ord 10, +0x38
    int32_t*        out_p,      // Ord 11, +0x40
    int32_t*        out_edges,  // Ord 12, +0x48
    float*          out_q)      // Ord 13, +0x50
{
    static_assert(QUAD && (B == 3 || B == 4 || B == 5), "q7x backtrack instantiation");
    (void)cb;
    (void)S_group;

    constexpr int      EDGE_SHIFT   = 20 - B;
    constexpr uint32_t N_STATES     = 1u << (20 - B);
    constexpr int      T_CONE_START = (B == 3) ? 6 : ((B == 4) ? 4 : 3);
    constexpr int      T_CONE_END   = 64 - T_CONE_START;

    const int tid  = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int tile = tid >> 5;
    const int lane = tid & 31;

    // Fast Path 1: Pass 1 skipped by WAVA -> write out_p[tile] = 0 in ~1 us!
    if (mode == 1 && n_tiles > 0 && n_tiles <= WAVA_MAX_TILES &&
        bp_t0 == 32 && t_start == 32 && t_end == 63)
    {
        if (tile < n_tiles && lane == 0 && out_p != nullptr) {
            out_p[tile] = 0;
        }
        return;
    }

    // Fast Path 2: Check g_wava_cache for verified DONE slot on mode==2!
    __shared__ int32_t  s_cache_slot;
    __shared__ uint32_t s_cone_ok;
    if (threadIdx.x == 0u) {
        int32_t found = -1;
        if (mode == 2 && n_tiles > 0 && n_tiles <= WAVA_MAX_TILES &&
            bp_t0 == 0 && t_start == 0 && t_end == 63)
        {
#if W13_BACK_OPT
            found = w13_find_wava_slot_fast<B, true>(X, bp, n_tiles);
#else
            const uintptr_t kx  = (uintptr_t)X;
            const uintptr_t kbp = (uintptr_t)bp;
            for (int si = 0; si < WAVA_CACHE_SLOTS; ++si) {
                const uint32_t st_si = ld_acquire_gpu_u32(&g_wava_cache[si].state);
                if ((st_si == 2u || st_si == 3u) &&
                    ld_cg_i32(&g_wava_cache[si].key_n_tiles) == n_tiles &&
                    ld_cg_i32(&g_wava_cache[si].key_B) == B &&
                    ((X != nullptr)
                     ? (ld_cg_u64_s(reinterpret_cast<const uint64_t*>(&g_wava_cache[si].key_X)) == (uint64_t)kx)
                     : (ld_cg_u64_s(reinterpret_cast<const uint64_t*>(&g_wava_cache[si].key_bp)) == (uint64_t)kbp)))
                {
                    found = si;
                    break;
                }
            }
#endif
        }
        s_cache_slot = found;

        uint32_t ok = 0u;
#if V13_ENABLE_CONE
        if (found < 0 && mode == 2 && t_start == 0 && t_end == 63 &&
            bp_t0 == 0 && n_tiles > 0 && end_state != nullptr)
        {
            ok = 1u;
            for (int ti = 0; ti < n_tiles; ++ti) {
                const int32_t es = ld_cg_i32(&end_state[ti]);
                if (es < 0 || es >= (int32_t)N_STATES) { ok = 0u; break; }
            }
        }
#endif
        s_cone_ok = ok;
    }
    __syncthreads();

    if (tile >= n_tiles || t_end < t_start) return;

    // Warp-parallel WAVA cache emit (32 lanes/tile -> 2 iterations for all 64 quads!)
    if (s_cache_slot >= 0) {
        const WavaCacheSlot* sl = &g_wava_cache[s_cache_slot];
#if W13_BACK_OPT
        if (w13_k_pair_back_emit_warp<B>(sl, X, offset, end_state, out_edges, out_q, tile, lane)) {
            return;
        }
#else
        uint32_t tile_ok = (ld_cg_u8(&sl->closed[tile]) != 0u) ? 1u : 0u;
        if (X != nullptr) {
            const uint32_t h = v13_tile_x_hash_warp(X, (uint32_t)tile, (uint32_t)lane);
            if (h != ld_cg_u32(&sl->x_hash[tile])) tile_ok = 0u;
        }
        if (offset != 0 && end_state != nullptr) {
            const int32_t exp_st = (int32_t)((uint32_t)ld_cg_i32(&sl->edges[tile][offset & 63]) >> B);
            if (ld_cg_i32(&end_state[tile]) != exp_st) tile_ok = 0u;
        }
        if (tile_ok != 0u) {
            float4* q4_dst = reinterpret_cast<float4*>(out_q + (size_t)tile * 256u);
            #pragma unroll
            for (int rep = 0; rep < 2; ++rep) {
                const int q_idx = (rep << 5) | lane;
                const int edge  = ld_cg_i32(&sl->edges[tile][q_idx]);
                out_edges[(size_t)tile * 64u + (uint32_t)q_idx] = edge;

                const uint32_t x  = (uint32_t)edge << 12;
                const uint32_t u0 = __umulhi(x, 0x13755EC1u);
                const uint32_t u1 = __umulhi(x, 0xF8D9B559u);
                const float c0 = (float)((int)__popc( u0       & 0x3Fu) - 3);
                const float c1 = (float)((int)__popc((u0 >> 8) & 0x3Fu) - 3);
                const float c2 = (float)((int)__popc( u1       & 0x3Fu) - 3);
                const float c3 = (float)((int)__popc((u1 >> 8) & 0x3Fu) - 3);
                q4_dst[q_idx] = make_float4(c0, c1, c2, c3);
            }
            return;
        }
#endif
    }

    // Normal stateless backtrack fallback (only lane 0 per tile; USE_CG=true!)
    if (lane != 0) return;

    const bool     is_cone   = (s_cone_ok != 0u);
    const uint32_t u_tile    = (uint32_t)tile;
    const uint32_t u_n_tiles = (uint32_t)n_tiles;
    const bool     b4_m16    = (B == 4) && v13_use_b4_m16(u_n_tiles);
    const uint32_t slice_tb  = b4_m16 ? (u_tile & ~15u) : (u_tile & ~31u);
    const uint32_t slice_max = b4_m16 ? 16u : 32u;
    const uint32_t slice_bt  = (slice_tb + slice_max <= u_n_tiles) ? slice_max : (u_n_tiles - slice_tb);
    const uint32_t ml        = u_tile - slice_tb;
    const uint32_t bp_steps  = (uint32_t)(64 - bp_t0);
    const uint32_t min_pk    = b4_m16 ? 8u : v13_min_pack32<B>(64);

    const uint32_t s0 = (uint32_t)end_state[tile];
    int state = (int)s0;

    for (int t = t_end; t >= t_start; --t) {
        const uint32_t step_rel = (uint32_t)(t - bp_t0);
        const uint32_t u_state  = (uint32_t)state;
        const bool is_cone_step = is_cone && (t < T_CONE_START || t >= T_CONE_END);
        uint32_t pred;
        if (is_cone_step) {
            const uint8_t* step_u8 = v13_batch_step_ptr_const<B>(bp, slice_tb, slice_bt, bp_steps, min_pk, step_rel, b4_m16);
            pred = v13_read_cone_bp_step<B>(step_u8, slice_bt, ml, t, s0, u_state);
        } else {
            const bool use_planar  = (slice_bt < min_pk);
            const uint8_t* step_u8 = v13_batch_step_ptr_const<B>(bp, slice_tb, slice_bt, bp_steps, min_pk, step_rel, b4_m16);
            pred = v13_read_bp_step<B, true>(step_u8, slice_bt, use_planar, b4_m16, ml, u_state);
        }
        const int edge = ((int)pred << EDGE_SHIFT) | state;

        if (mode == 2) {
            const int q_idx = (t + offset) & 63;
            out_edges[(size_t)tile * 64u + (uint32_t)q_idx] = edge;

            const uint32_t x  = (uint32_t)edge << 12;
            const uint32_t u0 = __umulhi(x, 0x13755EC1u);
            const uint32_t u1 = __umulhi(x, 0xF8D9B559u);
            const float c0 = (float)((int)__popc( u0       & 0x3Fu) - 3);
            const float c1 = (float)((int)__popc((u0 >> 8) & 0x3Fu) - 3);
            const float c2 = (float)((int)__popc( u1       & 0x3Fu) - 3);
            const float c3 = (float)((int)__popc((u1 >> 8) & 0x3Fu) - 3);

            float* __restrict__ qdst = out_q + (size_t)tile * 256u + (size_t)q_idx * 4u;
            qdst[0] = c0;
            qdst[1] = c1;
            qdst[2] = c2;
            qdst[3] = c3;
        }

        state = (int)((uint32_t)edge >> B);
    }

    if (mode == 1) {
        out_p[tile] = state;
    }
}

// ============================================================================
// Explicit Template Instantiations (All 39 q7x Kernels in exlr8enc 0.1.24/25/26)
// ============================================================================

#define INST_B3(S) template __global__ void k_pair_fwd_g_w<3, 48, S, true, true, 4, 704>(FwdArgs);
INST_B3(1) INST_B3(2) INST_B3(3) INST_B3(4)
INST_B3(5) INST_B3(6) INST_B3(7) INST_B3(8)
#undef INST_B3

#define INST_B4(S) template __global__ void k_pair_fwd_g_w<4, 48, S, true, true, 4, 352>(FwdArgs);
INST_B4(1)  INST_B4(2)  INST_B4(3)  INST_B4(4)
INST_B4(5)  INST_B4(6)  INST_B4(7)  INST_B4(8)
INST_B4(9)  INST_B4(10) INST_B4(11) INST_B4(12)
INST_B4(13) INST_B4(14) INST_B4(15) INST_B4(16)
#undef INST_B4

#define INST_B5(S) template __global__ void k_pair_fwd_g_w<5, 16, S, true, true, 4, 512>(FwdArgs);
INST_B5(1)  INST_B5(2)  INST_B5(3)  INST_B5(4)
INST_B5(5)  INST_B5(6)  INST_B5(7)  INST_B5(8)
INST_B5(9)  INST_B5(10) INST_B5(11) INST_B5(12)
#undef INST_B5

template __global__ void k_pair_back<3, true>(
    const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    const int32_t*, const float*, const uint8_t*, int32_t*, int32_t*, float*);
template __global__ void k_pair_back<4, true>(
    const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    const int32_t*, const float*, const uint8_t*, int32_t*, int32_t*, float*);
template __global__ void k_pair_back<5, true>(
    const float*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,
    const int32_t*, const float*, const uint8_t*, int32_t*, int32_t*, float*);
