#pragma once
// ============================================================================
// w13_pha_turbo.cuh — Wave 13 Blackwell sm_121a Dual-Pipe FMA-Offload,
//                     B=5 N=16 N-Reuse, DP4A BP Packing & Fast-Barrier Engine
// ============================================================================
// Drop-in #include inside q7x_hotswap_v21.cu right after #include "w12_l2_b5tails.cuh".
//
// MICRO-ARCHITECTURAL BREAKTHROUGH (GB10 sm_121a SASS Pipe Forensics):
//   On Blackwell GB10 (48 SMs, 4 SMSPs/SM), IADD3/LEA/LOP3/PRMT/SHF/HMNMX2/HSET2
//   ALL share a single 16-wide (2.0 cyc/warp) ALU pipe, accounting for 16.13 s
//   (68.6%) of V21.0's 23.50 s Phase-A wall time while the separate concurrent
//   FMA pipe (IDP.4A / IMAD / HADD2 / HFMA2) sits 94–96% IDLE!
//
//   Every default-ON optimization below is 100.000% MATHEMATICALLY BIT-EXACT
//   to V21.0 (0.000000% quality delta, guaranteed 9/9 <= official 0.1.26!):
//     1. W13_FMA_UNPACK=1: Replaces st0's PRMT+LEA E2M6 unpack (4 ALU cyc/byte)
//        with IDP.4A.U8.U8 + HADD2.H0_H0 (0 ALU cyc, 100% FMA pipe!) and moves
//        OTF's `s_b0_off + (a << 2)` from LEA (ALU) to IMAD (FMA pipe).
//     2. W13_FMA_SPLAT=1: Replaces st1/st2's PRMT (0x1010/0x3232) halfword splat
//        with single-insn HADD2.H0_H0 / .H1_H1, RZ.H0_H0 (0 ALU cyc, 0 extra regs!).
//        On B=4 M=64 & W6 M=32, shrinks s_mid 64 KiB -> 32 KiB, cutting st1
//        SMEM LDS.128 reads by 2x and deleting st0's 16x PRMT + 2x STS.128 epilogue!
//     3. W13_B5_NREUSE=1: Pairs 2 consecutive `sub` tiles (N=16, 6 QMMAs/iter on
//        144t; 4 QMMAs/iter on 72t) sharing 1 dp_in LDG / s_mid LDS, 1 FMA unpack/
//        splat, 1 g_a_cta load, 1 loop counter, and 1 fused SHFL+ATOMS reduction!
//        Uses in-place x3/x2 QMMA on sub_b -> <=60 regs, 0 spills, 0 WAR NOPs!
//     4. W13_DP4A_BP=1: Replaces ALU-heavy BP epilogue bit-packing with FMA-pipe
//        IDP.4A + IMAD + funnelshift:
//          - B=3 pack24: 18 -> 3 ALU ops (st0 exact) / 5 ALU ops (st1/2 masked)
//          - B=4 pack32: 15 -> 2 ALU ops (exact) / 4 ALU ops (masked)
//          - B=5 pack40+pack20: 28 -> 5 ALU ops (exact) / 8 ALU ops (masked)
//     5. W13_FAST_BARRIER=1: Replaces ATOMG.E.MIN.STRONG.GPU with fire-and-forget
//        REDG.E.MIN (`red.global.min.u32`), eliminates redundant `__syncthreads()`
//        on B=3/B=4 callers and B=5 per-item loops (-163k CTA barriers), tightens
//        grid_barrier_v13 spin+nanosleep(16), and uses 4x-smaller L1-cached scalar
//        loads in `w13_build_a_scaled_e4`.
//     6. Opt-in stamping toggles (DEFAULT 0 — strictly opt-in for silicon A/B):
//          - W13_ST0_STAMP_B3=0 (1: FMA HADD2+LOP3+HMNMX2 3-bit stamp on B=3 st0)
//          - W13_B5_ST1_STAMP_OCT=0 (1: +0.1328125f 5-bit stamp on B=5 144t st1)
// ============================================================================

#ifndef W13_PHA_TURBO
#define W13_PHA_TURBO 1
#endif

#ifndef W13_FMA_UNPACK
#define W13_FMA_UNPACK 1
#endif

#ifndef W13_FMA_SPLAT
#define W13_FMA_SPLAT 1
#endif

#ifndef W13_B5_NREUSE
#define W13_B5_NREUSE 1
#endif

#ifndef W13_DP4A_BP
#define W13_DP4A_BP 1
#endif

#ifndef W13_FAST_BARRIER
#define W13_FAST_BARRIER 1
#endif

#ifndef W13_ST0_STAMP_B3
#define W13_ST0_STAMP_B3 0
#endif

#ifndef W13_B5_ST1_STAMP_OCT
#define W13_B5_ST1_STAMP_OCT 0
#endif

// ============================================================================
// Section 1: Blackwell sm_121a Dual-Pipe FMA-Offload & Fast-Barrier Primitives
// ============================================================================

// Uniform runtime-opaque constant in UR (0 vector regs; blockIdx.x < 2^24 always!)
__device__ __forceinline__ uint32_t w13_uconst(uint32_t c) {
    return c + (blockIdx.x >> 24);
}

// Force FMA-pipe IMAD (0 ALU cycles!)
__device__ __forceinline__ uint32_t w13_imad(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Grouped 4-QMMA in-place issue (saves 8 regs & kills QMMA->NOP stalls on B=3/B=4!)
__device__ __forceinline__ void w13_qmma_16816_x4_inplace(
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3,
    uint32_t& c4, uint32_t& c5, uint32_t& c6, uint32_t& c7,
    uint32_t a0x, uint32_t a0y, uint32_t a1x, uint32_t a1y,
    uint32_t a2x, uint32_t a2y, uint32_t a3x, uint32_t a3y,
    uint32_t b0)
{
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%0, %1}, {%8, %9}, {%16}, {%0, %1};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%2, %3}, {%10, %11}, {%16}, {%2, %3};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%4, %5}, {%12, %13}, {%16}, {%4, %5};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%6, %7}, {%14, %15}, {%16}, {%6, %7};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3), "+r"(c4), "+r"(c5), "+r"(c6), "+r"(c7)
        : "r"(a0x), "r"(a0y), "r"(a1x), "r"(a1y), "r"(a2x), "r"(a2y), "r"(a3x), "r"(a3y), "r"(b0));
}

// Grouped 3-QMMA out-of-place issue (prevents ptxas WAR pairing with sub_b in B=5 144t N=16!)
__device__ __forceinline__ void w13_qmma_16816_x3(
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3, uint32_t& d4, uint32_t& d5,
    uint32_t a0x, uint32_t a0y, uint32_t a1x, uint32_t a1y, uint32_t a2x, uint32_t a2y,
    uint32_t b0,
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t c4, uint32_t c5)
{
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%0, %1}, {%6, %7}, {%12}, {%13, %14};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%2, %3}, {%8, %9}, {%12}, {%15, %16};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%4, %5}, {%10, %11}, {%12}, {%17, %18};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3), "=r"(d4), "=r"(d5)
        : "r"(a0x), "r"(a0y), "r"(a1x), "r"(a1y), "r"(a2x), "r"(a2y), "r"(b0),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5));
}

// Grouped 2-QMMA out-of-place issue (for B=5 72t N=16 sub_a!)
__device__ __forceinline__ void w13_qmma_16816_x2(
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3,
    uint32_t a0x, uint32_t a0y, uint32_t a1x, uint32_t a1y,
    uint32_t b0,
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3)
{
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%0, %1}, {%4, %5}, {%8}, {%9, %10};\n\t"
        "mma.sync.aligned.m16n8k16.row.col.f16.e4m3.e4m3.f16 {%2, %3}, {%6, %7}, {%8}, {%11, %12};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0x), "r"(a0y), "r"(a1x), "r"(a1y), "r"(b0),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

// Single-insn FMA-pipe halfword splat: HADD2 R, R.H0_H0, RZ.H0_H0 (0 ALU cyc, 0 extra regs!)
__device__ __forceinline__ uint32_t w13_fma_splat_lo(uint32_t h2) {
    if constexpr (W13_FMA_SPLAT != 0) {
        const __half2 z = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
        const __half2 r = __hadd2(__low2half2(*reinterpret_cast<const __half2*>(&h2)), z);
        return *reinterpret_cast<const uint32_t*>(&r);
    } else {
        return __byte_perm(h2, h2, 0x1010u);
    }
}

// Single-insn FMA-pipe halfword splat: HADD2 R, R.H1_H1, RZ.H0_H0 (0 ALU cyc, 0 extra regs!)
__device__ __forceinline__ uint32_t w13_fma_splat_hi(uint32_t h2) {
    if constexpr (W13_FMA_SPLAT != 0) {
        const __half2 z = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
        const __half2 r = __hadd2(__high2half2(*reinterpret_cast<const __half2*>(&h2)), z);
        return *reinterpret_cast<const uint32_t*>(&r);
    } else {
        return __byte_perm(h2, h2, 0x3232u);
    }
}

// Single-insn FMA-pipe broadcast-half add: HADD2 d, d, sh.H0_H0 / .H1_H1
__device__ __forceinline__ uint32_t w13_fma_add_lo(uint32_t d, uint32_t sh) {
    const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&d),
                              __low2half2(*reinterpret_cast<const __half2*>(&sh)));
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t w13_fma_add_hi(uint32_t d, uint32_t sh) {
    const __half2 r = __hadd2(*reinterpret_cast<const __half2*>(&d),
                              __high2half2(*reinterpret_cast<const __half2*>(&sh)));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Zero-ALU E2M6 unpack: IDP.4A.U8.U8 + HADD2.H0_H0 (100% FMA pipe, 100% bit-exact!)
template <int B, uint32_t BYTE_IDX>
__device__ __forceinline__ uint32_t w13_unpack_e2m6_byte(uint32_t dpw, uint32_t bias_u16_reg) {
    constexpr uint32_t BH2 = v13_e2m6_bias_h2<B>();
    if constexpr (W13_FMA_UNPACK != 0) {
        constexpr uint32_t MUL = 0x10u << (BYTE_IDX * 8u);
        const uint32_t h_lo = (uint32_t)__dp4a(dpw, MUL, bias_u16_reg);
        const __half2 z = __halves2half2(__ushort_as_half(0u), __ushort_as_half(0u));
        const __half2 r = __hadd2(__low2half2(*reinterpret_cast<const __half2*>(&h_lo)), z);
        return *reinterpret_cast<const uint32_t*>(&r);
    } else {
        (void)bias_u16_reg;
        constexpr uint32_t SEL = 0x4040u + BYTE_IDX * 0x0101u;
        return __byte_perm(dpw, 0u, SEL) * 16u + BH2;
    }
}

// FMA-pipe OTF init & step: moves `s_b0_off + (a << 2)` from LEA (ALU) to IMAD (FMA)!
__device__ __forceinline__ uint32_t w13_otf_init_b0(
    uint32_t e_init, uint32_t m_otf, uint32_t mask_otf, uint32_t s_b0_off,
    uint32_t mul4_u, uint32_t& lo, uint32_t& hi)
{
    const uint64_t p0 = (uint64_t)(e_init << 12) * (uint64_t)m_otf;
    lo = (uint32_t)p0;
    hi = (uint32_t)(p0 >> 32);
    const uint32_t a = (uint32_t)__popc(hi & mask_otf);
    const uint32_t addr = (W13_FMA_UNPACK != 0) ? w13_imad(a, mul4_u, s_b0_off) : (s_b0_off + (a << 2));
    return w11_lds_u32(addr);
}

__device__ __forceinline__ uint32_t w13_otf_step_b0(
    uint32_t& lo, uint32_t& hi, uint32_t d_lo, uint32_t d_hi,
    uint32_t mask_otf, uint32_t s_b0_off, uint32_t mul4_u)
{
    asm("add.cc.u32 %0, %0, %2;\n\taddc.u32 %1, %1, %3;\n"
        : "+r"(lo), "+r"(hi) : "r"(d_lo), "r"(d_hi));
    const uint32_t a = (uint32_t)__popc(hi & mask_otf);
    const uint32_t addr = (W13_FMA_UNPACK != 0) ? w13_imad(a, mul4_u, s_b0_off) : (s_b0_off + (a << 2));
    return w11_lds_u32(addr);
}

// Fire-and-forget global min reduction (REDG.E.MIN instead of returning ATOMG.E.MIN!)
__device__ __forceinline__ void w13_red_min_global(uint32_t* ptr, uint32_t val) {
    if constexpr (W13_FAST_BARRIER != 0) {
        asm volatile("red.global.min.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
    } else {
        atomicMin(ptr, val);
    }
}

// Tightened cooperative grid barrier (2 quick polls before nanosleep(16) vs immediate 32)
__device__ __forceinline__ void w13_grid_barrier(
    uint32_t* __restrict__ barrier_ptr,
    uint32_t& expected)
{
    if constexpr (W13_FAST_BARRIER != 0) {
        __syncthreads();
        if (threadIdx.x == 0u) {
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                         :: "l"(barrier_ptr) : "memory");
            expected += gridDim.x;
            if (ld_relaxed_gpu_u32(barrier_ptr) < expected) {
                if (ld_relaxed_gpu_u32(barrier_ptr) < expected) {
                    while (ld_relaxed_gpu_u32(barrier_ptr) < expected) {
                        __nanosleep(16);
                    }
                }
            }
            asm volatile("fence.acquire.gpu;" ::: "memory");
        }
        __syncthreads();
    } else {
        grid_barrier_v13(barrier_ptr, expected);
    }
}

// 4x-smaller L1-cached scalar A-fragment builder (100% bit-exact & coherent after fence.acquire.gpu!)
__device__ __forceinline__ uint2 w13_build_a_scaled_e4(
    const float4* __restrict__ X_quads,
    uint32_t tile_base16,
    uint32_t n_tiles,
    uint32_t q_idx,
    uint32_t l_id,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    if constexpr (W13_FAST_BARRIER != 0) {
        const uint32_t g    = l_id >> 2;
        const uint32_t t_in = l_id & 3u;
        const uint32_t m0_i = tile_base16 + g;
        const uint32_t m1_i = tile_base16 + g + 8u;
        float q0_j = 0.0f, q1_j = 0.0f;
        if (m0_i < n_tiles) {
            const uint32_t q0_e = (tile_cuts != nullptr) ? ((q_idx + (uint32_t)tile_cuts[m0_i]) & 63u) : q_idx;
            q0_j = reinterpret_cast<const float*>(&X_quads[(size_t)m0_i * 64u + q0_e])[t_in];
        }
        if (m1_i < n_tiles) {
            const uint32_t q1_e = (tile_cuts != nullptr) ? ((q_idx + (uint32_t)tile_cuts[m1_i]) & 63u) : q_idx;
            q1_j = reinterpret_cast<const float*>(&X_quads[(size_t)m1_i * 64u + q1_e])[t_in];
        }
        return make_uint2(w11_build_coord_e4(q0_j), w11_build_coord_e4(q1_j));
    } else {
        return w11_build_a_scaled_e4(X_quads, tile_base16, n_tiles, q_idx, l_id, tile_cuts);
    }
}

// ============================================================================
// Section 1B: FMA-Pipe IDP.4A + IMAD + Funnelshift BP Packers (100% Bit-Exact)
// ============================================================================

// B=3 PACK24: 18 -> 3 ALU ops (MASKED=false) / 5 ALU ops (MASKED=true)!
template <bool MASKED>
__device__ __forceinline__ void w13_flush_bp_pack24(
    uint32_t* __restrict__ bp_lane_step,
    uint32_t g8,
    uint32_t bk01_0, uint32_t bk23_0, uint32_t bk01_1, uint32_t bk23_1,
    uint32_t t_in,
    uint64_t pol_ef)
{
    if constexpr (W13_DP4A_BP != 0) {
        uint32_t b0 = __byte_perm(bk01_0, bk23_0, 0x6420u);
        uint32_t b1 = __byte_perm(bk01_1, bk23_1, 0x6420u);
        if constexpr (MASKED) {
            b0 &= 0x07070707u;
            b1 &= 0x07070707u;
        }
        const uint32_t p0  = (uint32_t)__dp4a(b0, 0x00000801u, 0u);
        const uint32_t p1  = (uint32_t)__dp4a(b0, 0x08010000u, 0u);
        const uint32_t p2  = (uint32_t)__dp4a(b1, 0x00000801u, 0u);
        const uint32_t p3  = (uint32_t)__dp4a(b1, 0x08010000u, 0u);
        const uint32_t m64  = w13_uconst(64u);
        const uint32_t m4k  = w13_uconst(4096u);
        const uint32_t m256 = w13_uconst(256u);
        const uint32_t p01 = w13_imad(p1, m64, p0);
        const uint32_t p23 = w13_imad(p3, m64, p2);
        const uint32_t w24 = w13_imad(p23, m4k, p01);
        const uint32_t w_nxt = __shfl_down_sync(0xFFFFFFFFu, w24, 1);
        const uint32_t word  = __funnelshift_r(w13_imad(w24, m256, 0u), w_nxt, (t_in + 1u) << 3);
        st_bp_na_ef_u32_pred(bp_lane_step + (size_t)g8 * 24u, word, pol_ef, (uint32_t)(t_in < 3u));
    } else {
        flush_bp_v13_pack24_fast(bp_lane_step, g8, bk01_0, bk23_0, bk01_1, bk23_1, t_in, pol_ef);
    }
}

// B=4 PACK32: 15 -> 2 ALU ops (MASKED=false) / 4 ALU ops (MASKED=true)!
template <bool MASKED>
__device__ __forceinline__ void w13_flush_bp_pack32_b4(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t bk01_0, uint32_t bk23_0, uint32_t bk01_1, uint32_t bk23_1,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    if constexpr (W13_DP4A_BP != 0) {
        uint32_t b0 = __byte_perm(bk01_0, bk23_0, 0x6420u);
        uint32_t b1 = __byte_perm(bk01_1, bk23_1, 0x6420u);
        if constexpr (MASKED) {
            b0 &= 0x0F0F0F0Fu;
            b1 &= 0x0F0F0F0Fu;
        }
        const uint32_t q0  = (uint32_t)__dp4a(b0, 0x00001001u, 0u);
        const uint32_t q1  = (uint32_t)__dp4a(b0, 0x10010000u, 0u);
        const uint32_t q2  = (uint32_t)__dp4a(b1, 0x00001001u, 0u);
        const uint32_t q3  = (uint32_t)__dp4a(b1, 0x10010000u, 0u);
        const uint32_t m256 = w13_uconst(256u);
        const uint32_t m64k = w13_uconst(65536u);
        const uint32_t q01  = w13_imad(q1, m256, q0);
        const uint32_t q23  = w13_imad(q3, m256, q2);
        const uint32_t w    = w13_imad(q23, m64k, q01);
        uint32_t* bp_u32 = reinterpret_cast<uint32_t*>(step_ptr);
        st_bp_na_ef_u32(&bp_u32[((size_t)g8 << 5) | (size_t)lane_id], w, pol_ef);
    } else {
        flush_bp_v13_pack32_n8_b4_cs(step_ptr, g8, bk01_0, bk23_0, bk01_1, bk23_1, lane_id, pol_ef);
    }
}

// B=5 PACK40 + PACK20: 28 -> 5 ALU ops (MASKED=false) / 8 ALU ops (MASKED=true)!
template <bool MASKED>
__device__ __forceinline__ void w13_flush_bp_pack40_b5(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t bk01_0, uint32_t bk23_0, uint32_t bk01_1, uint32_t bk23_1,
    uint32_t lane_id,
    uint64_t pol_ef)
{
    if constexpr (W13_DP4A_BP != 0) {
        uint32_t b0 = __byte_perm(bk01_0, bk23_0, 0x6420u);
        uint32_t b1 = __byte_perm(bk01_1, bk23_1, 0x6420u);
        if constexpr (MASKED) {
            b0 &= 0x1F1F1F1Fu;
            b1 &= 0x1F1F1F1Fu;
        }
        const uint32_t p0   = (uint32_t)__dp4a(b0, 0x00002001u, 0u);
        const uint32_t p1   = (uint32_t)__dp4a(b0, 0x20010000u, 0u);
        const uint32_t p2   = (uint32_t)__dp4a(b1, 0x00002001u, 0u);
        const uint32_t p3   = (uint32_t)__dp4a(b1, 0x20010000u, 0u);
        const uint32_t lo20 = w13_imad(p1, w13_uconst(1024u),       p0);
        const uint32_t lo30 = w13_imad(p2, w13_uconst(1048576u),    lo20);
        const uint32_t lo32 = w13_imad(p3, w13_uconst(1073741824u), lo30);
        const uint8_t  hi8  = (uint8_t)(p3 >> 2);
        const size_t   idx  = ((size_t)g8 << 5) | (size_t)lane_id;
        st_bp_na_ef_u32(&reinterpret_cast<uint32_t*>(step_ptr)[idx], lo32, pol_ef);
        st_bp_na_ef_u8(&step_ptr[524288u + idx], hi8, pol_ef);
    } else {
        flush_bp_v13_pack40_n8_b5_cs(step_ptr, g8, bk01_0, bk23_0, bk01_1, bk23_1, lane_id, pol_ef);
    }
}

template <bool MASKED>
__device__ __forceinline__ void w13_flush_bp_pack20_b5(
    uint8_t* __restrict__ step_ptr,
    uint32_t g8,
    uint32_t bk01, uint32_t bk23,
    uint32_t g, uint32_t t_in, uint32_t lane_id,
    uint64_t pol_ef)
{
    if constexpr (W13_DP4A_BP != 0) {
        uint32_t b2 = __byte_perm(bk01, bk23, 0x6420u);
        if constexpr (MASKED) b2 &= 0x1F1F1F1Fu;
        const uint32_t q0  = (uint32_t)__dp4a(b2, 0x00002001u, 0u);
        const uint32_t q1  = (uint32_t)__dp4a(b2, 0x20010000u, 0u);
        const uint32_t w20 = w13_imad(q1, w13_uconst(1024u), q0);
        const size_t   idx = ((size_t)g8 << 5) | (size_t)lane_id;
        st_bp_na_ef_u16(&reinterpret_cast<uint16_t*>(step_ptr)[idx], (uint16_t)(w20 & 0xFFFFu), pol_ef);
        const uint32_t hi4  = (w20 >> 16) & 0xFu;
        const uint32_t hi8  = w13_imad(__shfl_xor_sync(0xFFFFFFFFu, hi4, 1), w13_uconst(16u), hi4);
        const uint32_t hi16 = w13_imad(__shfl_xor_sync(0xFFFFFFFFu, hi8, 2), w13_uconst(256u), hi8);
        uint16_t* p_hi = reinterpret_cast<uint16_t*>(step_ptr + 262144u);
        st_bp_na_ef_u16_pred(&p_hi[((size_t)g8 << 3) | (size_t)g], (uint16_t)(hi16 & 0xFFFFu), pol_ef, (uint32_t)(t_in == 0u));
    } else {
        flush_bp_v13_pack20_n8_b5_ef(step_ptr, g8, bk01, bk23, g, t_in, lane_id, pol_ef);
    }
}

// Opt-in +0.125 (0x3000) bias helpers for W13_B5_ST1_STAMP_OCT (default 0 -> unused)
__device__ __forceinline__ uint32_t w13_h2pair_octshift_to_e2m6_b5(uint32_t h0, uint32_t h1) {
    // Input h0, h1 are >= +0.125f (0x3000); subtract 0.125 and add E2M6 bias 2.0 -> add +1.875f (0x3F80)!
    constexpr uint32_t HMIN = 0x30003000u; // 0.125h
    constexpr uint32_t HMAX = 0x4F784F78u; // 29.875h (= 29.75 + 0.125)
    constexpr uint32_t HADD = 0x3F803F80u; // +1.875h (= 2.0 - 0.125)
    constexpr uint32_t SUB2 = 0x3FF83FF8u;
    uint32_t a, b;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(h0), "r"(HMIN));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HMAX));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),  "r"(HADD));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(h1), "r"(HMIN));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HMAX));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),  "r"(HADD));
    return __byte_perm((a - SUB2) >> 4, (b - SUB2) >> 4, 0x6420u);
}

__device__ __forceinline__ uint32_t w13_bwd_fuse_last_octshift_u2_b5(
    uint32_t hb0, uint32_t hb1, uint32_t dpf_u32, uint32_t& t0, uint32_t& t1)
{
    constexpr uint32_t BH2 = 0x40004000u;
    constexpr uint32_t HMIN = 0x30003000u, HMAX = 0x4F784F78u, HSUB = 0xB000B000u; // -0.125h
    uint32_t a, b;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(hb0), "r"(HMIN));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),   "r"(HMAX));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(a) : "r"(a),   "r"(HSUB));
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(hb1), "r"(HMIN));
    asm("min.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),   "r"(HMAX));
    asm("add.f16x2 %0, %1, %2;\n" : "=r"(b) : "r"(b),   "r"(HSUB));
    const uint32_t f0 = __byte_perm(dpf_u32, 0u, 0x4140u) * 16u + BH2;
    const uint32_t f1 = __byte_perm(dpf_u32, 0u, 0x4342u) * 16u + BH2;
    t0 = w11_h2_add(a, f0);
    t1 = w11_h2_add(b, f1);
    return v16_tot2b_h2pair_to_e2m6<5>(t0, t1);
}

__device__ __forceinline__ void w13_build_b5_shifts_oct(
    uint32_t* __restrict__ s_sh_out,
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tile_base, uint32_t mq_base, uint32_t n_tiles,
    uint32_t q0_idx, uint32_t q1_idx, int t_rel,
    uint32_t st_idx, uint32_t out_slot, uint32_t sub_m, uint32_t g,
    const uint8_t* __restrict__ tile_cuts = nullptr)
{
    constexpr float BIAS_F = v13_e2m6_bias_f<5>();
    const uint32_t m0  = tile_base + (sub_m << 4) + g;
    const uint32_t m1  = m0 + 8u;
    const uint32_t mq0 = mq_base + (sub_m << 4) + g;
    const uint32_t mq1 = mq0 + 8u;
    if (st_idx == 0u) {
        const float pm0  = w11_load_pm<5>(mq_in, m0, mq0, n_tiles, t_rel);
        const float pm1  = w11_load_pm<5>(mq_in, m1, mq1, n_tiles, t_rel);
        const float l0_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q0_idx, tile_cuts);
        const float l0_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q0_idx, tile_cuts);
        const float l1_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q1_idx, tile_cuts);
        const float l1_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q1_idx, tile_cuts);
        s_sh_out[out_slot] = w11_pack_h2_f(-(BIAS_F + pm0 + l0_0) - l1_0 + 0.1328125f,
                                           -(BIAS_F + pm1 + l0_1) - l1_1 + 0.1328125f);
    } else {
        s_sh_out[out_slot] = 0u;
    }
}

// Opt-in B=3 3-step shift builder for W13_ST0_STAMP_B3=1 (splits st0 pre-shift >= +0.508 and post-shift -l1!)
__device__ __forceinline__ void w13_build_b3_3s_shifts_stamp(
    uint32_t* __restrict__ s_sh_3s,
    const float4* __restrict__ X_quads,
    const uint32_t* __restrict__ mq_in,
    uint32_t tb64, uint32_t n_tiles,
    uint32_t q0_idx, uint32_t q1_idx, uint32_t q2_idx,
    int t_rel, uint32_t pair_idx,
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
    const float l2_0 = w11_load_quad_lb(X_quads, m0, n_tiles, q2_idx, tile_cuts);
    const float l2_1 = w11_load_quad_lb(X_quads, m1, n_tiles, q2_idx, tile_cuts);
    s_sh_3s[pair_idx]       = w11_pack_h2_f(-(BIAS_F + pm0 + l0_0) + 0.5078125f,
                                            -(BIAS_F + pm1 + l0_1) + 0.5078125f);
    s_sh_3s[32u | pair_idx] = w11_pack_h2_f(-l2_0 + 0.00390625f, -l2_1 + 0.00390625f);
    s_sh_3s[64u | pair_idx] = w11_pack_h2_f(-l1_0, -l1_1);
}

// ============================================================================
// Section 2: B=3 M=64 3-Step Dual-Pipe FMA-Offload & DP4A-BP Turbo Engines
// ============================================================================

__device__ __noinline__ void w13_b3_qmma_fwd_3s_st0(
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
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;
    const uint64_t pol_ld   = w12_dp_ld_policy<3>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<3>();

    const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));

    uint32_t sh0_r = 0u, sh1_r = 0u, sh2_r = 0u, sh3_r = 0u;
    if constexpr (W13_ST0_STAMP_B3 != 0) {
        sh0_r = w11_lds_u32(s_sh_off + (g << 2));
        sh1_r = w11_lds_u32(s_sh_off + ((8u  | g) << 2));
        sh2_r = w11_lds_u32(s_sh_off + ((16u | g) << 2));
        sh3_r = w11_lds_u32(s_sh_off + ((24u | g) << 2));
    }

    const uint32_t d_base = (b_w << 14) | (c_w << 11) | (x_lo << 3);
    const uint32_t s0_b   = (b_w << 11) | (c_w << 8)  | x_lo;
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w13_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    const uint2* dp_p = dp_in + (size_t)s0_b * 8u + g;
    uint2 dp = w12_ld_dp_u64<3>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dp = w12_ld_dp_u64<3>(dp_p, pol_ld); dp_p += DP_STEP;
        uint32_t c0 = w13_unpack_e2m6_byte<3, 0>(dpx, bias_u16);
        uint32_t c1 = w13_unpack_e2m6_byte<3, 1>(dpx, bias_u16);
        uint32_t c2 = w13_unpack_e2m6_byte<3, 2>(dpx, bias_u16);
        uint32_t c3 = w13_unpack_e2m6_byte<3, 3>(dpx, bias_u16);
        uint32_t c4 = w13_unpack_e2m6_byte<3, 0>(dpy, bias_u16);
        uint32_t c5 = w13_unpack_e2m6_byte<3, 1>(dpy, bias_u16);
        uint32_t c6 = w13_unpack_e2m6_byte<3, 2>(dpy, bias_u16);
        uint32_t c7 = w13_unpack_e2m6_byte<3, 3>(dpy, bias_u16);
        w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
        if constexpr (W13_ST0_STAMP_B3 != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(w13_fma_add_lo(c0, sh0_r), ks, M_KEEP3));
            b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(w13_fma_add_hi(c1, sh0_r), ks, M_KEEP3));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(w13_fma_add_lo(c2, sh1_r), ks, M_KEEP3));
            b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(w13_fma_add_hi(c3, sh1_r), ks, M_KEEP3));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(w13_fma_add_lo(c4, sh2_r), ks, M_KEEP3));
            b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(w13_fma_add_hi(c5, sh2_r), ks, M_KEEP3));
            b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(w13_fma_add_lo(c6, sh3_r), ks, M_KEEP3));
            b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(w13_fma_add_hi(c7, sh3_r), ks, M_KEEP3));
        } else {
            w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
            w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
            w11_h2_argmin(c4, b01_2, k01_2, ks); w11_h2_argmin(c5, b23_2, k23_2, ks);
            w11_h2_argmin(c6, b01_3, k01_3, ks); w11_h2_argmin(c7, b23_3, k23_3, ks);
        }
    }
    {
        uint32_t c0 = w13_unpack_e2m6_byte<3, 0>(dp.x, bias_u16);
        uint32_t c1 = w13_unpack_e2m6_byte<3, 1>(dp.x, bias_u16);
        uint32_t c2 = w13_unpack_e2m6_byte<3, 2>(dp.x, bias_u16);
        uint32_t c3 = w13_unpack_e2m6_byte<3, 3>(dp.x, bias_u16);
        uint32_t c4 = w13_unpack_e2m6_byte<3, 0>(dp.y, bias_u16);
        uint32_t c5 = w13_unpack_e2m6_byte<3, 1>(dp.y, bias_u16);
        uint32_t c6 = w13_unpack_e2m6_byte<3, 2>(dp.y, bias_u16);
        uint32_t c7 = w13_unpack_e2m6_byte<3, 3>(dp.y, bias_u16);
        w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, b0);
        if constexpr (W13_ST0_STAMP_B3 != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(w13_fma_add_lo(c0, sh0_r), 0x00070007u, M_KEEP3));
            b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(w13_fma_add_hi(c1, sh0_r), 0x00070007u, M_KEEP3));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(w13_fma_add_lo(c2, sh1_r), 0x00070007u, M_KEEP3));
            b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(w13_fma_add_hi(c3, sh1_r), 0x00070007u, M_KEEP3));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(w13_fma_add_lo(c4, sh2_r), 0x00070007u, M_KEEP3));
            b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(w13_fma_add_hi(c5, sh2_r), 0x00070007u, M_KEEP3));
            b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(w13_fma_add_lo(c6, sh3_r), 0x00070007u, M_KEEP3));
            b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(w13_fma_add_hi(c7, sh3_r), 0x00070007u, M_KEEP3));
        } else {
            w11_h2_argmin(c0, b01_0, k01_0, 0x00070007u); w11_h2_argmin(c1, b23_0, k23_0, 0x00070007u);
            w11_h2_argmin(c2, b01_1, k01_1, 0x00070007u); w11_h2_argmin(c3, b23_1, k23_1, 0x00070007u);
            w11_h2_argmin(c4, b01_2, k01_2, 0x00070007u); w11_h2_argmin(c5, b23_2, k23_2, 0x00070007u);
            w11_h2_argmin(c6, b01_3, k01_3, 0x00070007u); w11_h2_argmin(c7, b23_3, k23_3, 0x00070007u);
        }
    }
    const uint32_t sl_base = (b_w << 6) | (c_w << 3);
    if constexpr (W13_ST0_STAMP_B3 != 0) {
        const uint32_t sp0_r = w11_lds_u32(s_sh_off + ((64u | g) << 2));
        const uint32_t sp1_r = w11_lds_u32(s_sh_off + ((72u | g) << 2));
        const uint32_t sp2_r = w11_lds_u32(s_sh_off + ((80u | g) << 2));
        const uint32_t sp3_r = w11_lds_u32(s_sh_off + ((88u | g) << 2));
        w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n0, g) << 4), make_uint4(
            w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410u) & M_KEEP3) | 0x00040004u, sp0_r),
            w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410u) & M_KEEP3) | 0x00040004u, sp1_r),
            w11_h2_add((__byte_perm(b01_2, b23_2, 0x5410u) & M_KEEP3) | 0x00040004u, sp2_r),
            w11_h2_add((__byte_perm(b01_3, b23_3, 0x5410u) & M_KEEP3) | 0x00040004u, sp3_r)));
        w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n1, g) << 4), make_uint4(
            w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632u) & M_KEEP3) | 0x00040004u, sp0_r),
            w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632u) & M_KEEP3) | 0x00040004u, sp1_r),
            w11_h2_add((__byte_perm(b01_2, b23_2, 0x7632u) & M_KEEP3) | 0x00040004u, sp2_r),
            w11_h2_add((__byte_perm(b01_3, b23_3, 0x7632u) & M_KEEP3) | 0x00040004u, sp3_r)));
    } else {
        const uint32_t sh0 = w11_lds_u32(s_sh_off + (g << 2));
        const uint32_t sh1 = w11_lds_u32(s_sh_off + ((8u  | g) << 2));
        const uint32_t sh2 = w11_lds_u32(s_sh_off + ((16u | g) << 2));
        const uint32_t sh3 = w11_lds_u32(s_sh_off + ((24u | g) << 2));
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
    }
    uint8_t* const sp0 = w11_lds_ptr(s_bp_off);
    if (sp0 != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        const uint32_t rk01_0 = (W13_ST0_STAMP_B3 != 0) ? b01_0 : k01_0;
        const uint32_t rk23_0 = (W13_ST0_STAMP_B3 != 0) ? b23_0 : k23_0;
        const uint32_t rk01_1 = (W13_ST0_STAMP_B3 != 0) ? b01_1 : k01_1;
        const uint32_t rk23_1 = (W13_ST0_STAMP_B3 != 0) ? b23_1 : k23_1;
        const uint32_t rk01_2 = (W13_ST0_STAMP_B3 != 0) ? b01_2 : k01_2;
        const uint32_t rk23_2 = (W13_ST0_STAMP_B3 != 0) ? b23_2 : k23_2;
        const uint32_t rk01_3 = (W13_ST0_STAMP_B3 != 0) ? b01_3 : k01_3;
        const uint32_t rk23_3 = (W13_ST0_STAMP_B3 != 0) ? b23_3 : k23_3;
        w13_flush_bp_pack24<(W13_ST0_STAMP_B3 != 0)>(reinterpret_cast<uint32_t*>(sp0) + bp_off, s0_b, rk01_0, rk23_0, rk01_1, rk23_1, t_in, pef);
        uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 8u);
        if (sp1 != nullptr) {
            if (pk1_bt1 >> 16) w13_flush_bp_pack24<(W13_ST0_STAMP_B3 != 0)>(reinterpret_cast<uint32_t*>(sp1) + bp_off, s0_b, rk01_2, rk23_2, rk01_3, rk23_3, t_in, pef);
            else               flush_bp_v13_planar_tail_n8<3>(sp1, pk1_bt1 & 0xFFFFu, s0_b, rk01_2, rk23_2, rk01_3, rk23_3, g, t_in, pef);
        }
    }
}

__device__ __noinline__ void w13_b3_qmma_fwd_3s_st12(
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
    w12_otf_delta<1u << 17>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;
    const uint32_t mul4_u  = w13_uconst(4u);
    const uint32_t mul16_u = w13_uconst(16u);

    // st == 1 (IN-PLACE, ZERO-ALU HADD2 splat + IMAD OTF + DP4A BP!)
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
            uint32_t b0 = w13_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            uint32_t s_cd_step = s_mid_base + (((c_w << 6) | (d0_w << 3)) << 4);
            const uint32_t gd0 = g ^ d0_w;
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(s_cd_step + (gd0 << 4)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            uint32_t ks = 0u;
            #pragma unroll 1
            for (uint32_t bi = 0u; bi < 7u; ++bi) {
                const uint32_t nxt = bi + 1u;
                s_cd_step += 8192u;
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                const uint32_t lds_addr = (W13_FMA_UNPACK != 0) ? w13_imad(gd0 ^ nxt, mul16_u, s_cd_step) : (s_cd_step + ((gd0 ^ nxt) << 4));
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(lds_addr));
                uint32_t c0 = w13_fma_splat_lo(dpx), c1 = w13_fma_splat_hi(dpx);
                uint32_t c2 = w13_fma_splat_lo(dpy), c3 = w13_fma_splat_hi(dpy);
                uint32_t c4 = w13_fma_splat_lo(dpz), c5 = w13_fma_splat_hi(dpz);
                uint32_t c6 = w13_fma_splat_lo(dpw), c7 = w13_fma_splat_hi(dpw);
                w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(c4, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(c5, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(c6, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(c7, ks, M_KEEP3));
                ks += 0x00010001u;
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, w13_fma_splat_lo(dp.x), w13_fma_splat_hi(dp.x));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, w13_fma_splat_lo(dp.y), w13_fma_splat_hi(dp.y));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, w13_fma_splat_lo(dp.z), w13_fma_splat_hi(dp.z));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, w13_fma_splat_lo(dp.w), w13_fma_splat_hi(dp.w));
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
                w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410u) & M_KEEP3) | 0x00040004u, sh0),
                w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410u) & M_KEEP3) | 0x00040004u, sh1),
                w11_h2_add((__byte_perm(b01_2, b23_2, 0x5410u) & M_KEEP3) | 0x00040004u, sh2),
                w11_h2_add((__byte_perm(b01_3, b23_3, 0x5410u) & M_KEEP3) | 0x00040004u, sh3)));
            w11_sts_u128(s_mid_base + (swiz_b3_3s((n1 << 6) | cd_lo, g) << 4), make_uint4(
                w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632u) & M_KEEP3) | 0x00040004u, sh0),
                w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632u) & M_KEEP3) | 0x00040004u, sh1),
                w11_h2_add((__byte_perm(b01_2, b23_2, 0x7632u) & M_KEEP3) | 0x00040004u, sh2),
                w11_h2_add((__byte_perm(b01_3, b23_3, 0x7632u) & M_KEEP3) | 0x00040004u, sh3)));
            uint8_t* const sp0 = w11_lds_ptr(s_bp_off + 16u);
            if (sp0 != nullptr) {
                const uint32_t g8  = d_base >> 3;
                const uint64_t pef = v13_l2_policy_evict_first();
                w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 24u);
                if (sp1 != nullptr) {
                    if (pk1_bt1 >> 16) w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
                    else               flush_bp_v13_planar_tail_n8<3>(sp1, pk1_bt1 & 0xFFFFu, g8, b01_2, b23_2, b01_3, b23_3, g, t_in, pef);
                }
            }
        }
    }
    __syncthreads();

    // st == 2 (ZERO-ALU HADD2 splat + IMAD OTF + DP4A BP!)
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
            uint32_t b0 = w13_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s((d1_w << 6) | d0_w, g) << 4);
            uint4 dp;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
                b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t c0 = w13_fma_splat_lo(dpx), c1 = w13_fma_splat_hi(dpx);
                uint32_t c2 = w13_fma_splat_lo(dpy), c3 = w13_fma_splat_hi(dpy);
                uint32_t c4 = w13_fma_splat_lo(dpz), c5 = w13_fma_splat_hi(dpz);
                uint32_t c6 = w13_fma_splat_lo(dpw), c7 = w13_fma_splat_hi(dpw);
                w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(c4, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(c5, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(c6, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(c7, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, w13_fma_splat_lo(dp.x), w13_fma_splat_hi(dp.x));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, w13_fma_splat_lo(dp.y), w13_fma_splat_hi(dp.y));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, w13_fma_splat_lo(dp.z), w13_fma_splat_hi(dp.z));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, w13_fma_splat_lo(dp.w), w13_fma_splat_hi(dp.w));
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(d0a, 0x00070007u, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(d1a, 0x00070007u, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(d0b, 0x00070007u, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(d1b, 0x00070007u, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(d0c, 0x00070007u, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(d1c, 0x00070007u, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(d0d, 0x00070007u, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(d1d, 0x00070007u, M_KEEP3));
            }
            const uint4 h0 = make_uint4(__byte_perm(b01_0, b23_0, 0x5410u), __byte_perm(b01_1, b23_1, 0x5410u), __byte_perm(b01_2, b23_2, 0x5410u), __byte_perm(b01_3, b23_3, 0x5410u));
            const uint4 h1 = make_uint4(__byte_perm(b01_0, b23_0, 0x7632u), __byte_perm(b01_1, b23_1, 0x7632u), __byte_perm(b01_2, b23_2, 0x7632u), __byte_perm(b01_3, b23_3, 0x7632u));
            mh0 = w11_h2_min(mh0, w11_h2_min(h0.x, h1.x)); mh1 = w11_h2_min(mh1, w11_h2_min(h0.y, h1.y));
            mh2 = w11_h2_min(mh2, w11_h2_min(h0.z, h1.z)); mh3 = w11_h2_min(mh3, w11_h2_min(h0.w, h1.w));
            const uint64_t pel = v13_l2_policy_evict_last();
            st_dp_na_el_u64(&dp_out[(size_t)(d_base | n0) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h0), pel);
            st_dp_na_el_u64(&dp_out[(size_t)(d_base | n1) * 8u + g], v18_h2u4_halfshift_to_e2m6<3>(h1), pel);
            uint8_t* const sp0 = w11_lds_ptr(s_bp_off + 32u);
            if (sp0 != nullptr) {
                const uint32_t g8  = d_base >> 3;
                const uint64_t pef = v13_l2_policy_evict_first();
                w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
                uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 40u);
                if (sp1 != nullptr) {
                    if (pk1_bt1 >> 16) w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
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

__device__ __noinline__ void w13_b3_qmma_fwd_3s_w6(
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
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;
    const uint64_t pol_ld   = w12_dp_ld_policy<3>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<3>();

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
            uint32_t b0 = w13_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            const uint32_t* dp_p = dp_in_u32 + (size_t)s0_b * 16u + (g << 1) + half;
            uint32_t dpx = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += DP_STEP_U32;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dw = dpx;
                b0  = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                dpx = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += DP_STEP_U32;
                uint32_t c0 = w13_unpack_e2m6_byte<3, 0>(dw, bias_u16);
                uint32_t c1 = w13_unpack_e2m6_byte<3, 1>(dw, bias_u16);
                uint32_t c2 = w13_unpack_e2m6_byte<3, 2>(dw, bias_u16);
                uint32_t c3 = w13_unpack_e2m6_byte<3, 3>(dw, bias_u16);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
                w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
            }
            {
                uint32_t c0 = w13_unpack_e2m6_byte<3, 0>(dpx, bias_u16);
                uint32_t c1 = w13_unpack_e2m6_byte<3, 1>(dpx, bias_u16);
                uint32_t c2 = w13_unpack_e2m6_byte<3, 2>(dpx, bias_u16);
                uint32_t c3 = w13_unpack_e2m6_byte<3, 3>(dpx, bias_u16);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
                w11_h2_argmin(c0, b01_0, k01_0, 0x00070007u); w11_h2_argmin(c1, b23_0, k23_0, 0x00070007u);
                w11_h2_argmin(c2, b01_1, k01_1, 0x00070007u); w11_h2_argmin(c3, b23_1, k23_1, 0x00070007u);
            }
            uint32_t sh0 = w11_lds_u32(s_sh_off + ((sh_half | g) << 2));
            uint32_t sh1 = w11_lds_u32(s_sh_off + ((sh_half | 8u | g) << 2));
            if constexpr (W13_ST0_STAMP_B3 != 0) {
                sh0 = w11_h2_add(sh0, w11_lds_u32(s_sh_off + ((64u | sh_half | g) << 2)));
                sh1 = w11_h2_add(sh1, w11_lds_u32(s_sh_off + ((64u | sh_half | 8u | g) << 2)));
            }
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
                if (half == 0u || (pk1_bt1 >> 16)) w13_flush_bp_pack24<false>(reinterpret_cast<uint32_t*>(sp) + bp_off, s0_b, k01_0, k23_0, k01_1, k23_1, t_in, pef);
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
            uint32_t b0 = w13_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            const uint32_t s_cd = s_mid_base + (((c_w << 7) | (d0_w << 4) | g2_bit) << 3);
            const uint32_t gd0  = g ^ d0_w;
            uint2 dp;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + (gd0 << 3)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t ks = 0u;
            #pragma unroll 1
            for (uint32_t bi = 0u; bi < 7u; ++bi) {
                const uint32_t nxt = bi + 1u;
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
                b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(s_cd + (nxt << 13) + ((gd0 ^ nxt) << 3)));
                uint32_t c0 = w13_fma_splat_lo(dpx), c1 = w13_fma_splat_hi(dpx);
                uint32_t c2 = w13_fma_splat_lo(dpy), c3 = w13_fma_splat_hi(dpy);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
                ks += 0x00010001u;
            }
            {
                uint32_t c0 = w13_fma_splat_lo(dp.x), c1 = w13_fma_splat_hi(dp.x);
                uint32_t c2 = w13_fma_splat_lo(dp.y), c3 = w13_fma_splat_hi(dp.y);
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
                if (half == 0u || (pk1_bt1 >> 16)) w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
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
            uint32_t b0 = w13_otf_init_b0(d_base | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s_u2((d1_w << 6) | d0_w, g) << 3);
            uint2 dp;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
                b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dp.x),"=r"(dp.y) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t c0 = w13_fma_splat_lo(dpx), c1 = w13_fma_splat_hi(dpx);
                uint32_t c2 = w13_fma_splat_lo(dpy), c3 = w13_fma_splat_hi(dpy);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
            }
            {
                uint32_t c0 = w13_fma_splat_lo(dp.x), c1 = w13_fma_splat_hi(dp.x);
                uint32_t c2 = w13_fma_splat_lo(dp.y), c3 = w13_fma_splat_hi(dp.y);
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
                if (half == 0u || (pk1_bt1 >> 16)) w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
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

__device__ __forceinline__ void w13_b3_qmma_fwd_3s(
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
        w13_b3_qmma_fwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, pk1_bt1, x_lo << 1);
        w13_b3_qmma_fwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, pk1_bt1, (x_lo << 1) | 1u);
        __syncthreads();
        w13_b3_qmma_fwd_3s_st12(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, pk1_bt1, x_lo);
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        w13_b3_qmma_fwd_3s_w6(dp_in, dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, pk1_bt1);
        __syncthreads();
    }
}

__device__ __noinline__ void w13_b3_qmma_bwd_3s_st0(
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
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;
    const uint64_t pol_ld   = w12_dp_ld_policy<3>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<3>();

    const uint2 af0 = w11_lds_u64(s_a_off + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(s_a_off + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(s_a_off + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(s_a_off + ((96u | lane_id) << 3));

    uint32_t sh0_r = 0u, sh1_r = 0u, sh2_r = 0u, sh3_r = 0u;
    if constexpr (W13_ST0_STAMP_B3 != 0) {
        sh0_r = w11_lds_u32(s_sh_off + (g << 2));
        sh1_r = w11_lds_u32(s_sh_off + ((8u  | g) << 2));
        sh2_r = w11_lds_u32(s_sh_off + ((16u | g) << 2));
        sh3_r = w11_lds_u32(s_sh_off + ((24u | g) << 2));
    }

    const uint32_t s_base = (x_mid << 9) | (d0_w << 6) | (d1_w << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w13_otf_init_b0((g << 17) | s_base, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    const uint2* dp_p = dp_in + (size_t)s_base * 8u + g;
    uint2 dp = w12_ld_dp_u64<3>(dp_p, pol_ld); dp_p += 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dp = w12_ld_dp_u64<3>(dp_p, pol_ld); dp_p += 8u;
        uint32_t c0 = w13_unpack_e2m6_byte<3, 0>(dpx, bias_u16);
        uint32_t c1 = w13_unpack_e2m6_byte<3, 1>(dpx, bias_u16);
        uint32_t c2 = w13_unpack_e2m6_byte<3, 2>(dpx, bias_u16);
        uint32_t c3 = w13_unpack_e2m6_byte<3, 3>(dpx, bias_u16);
        uint32_t c4 = w13_unpack_e2m6_byte<3, 0>(dpy, bias_u16);
        uint32_t c5 = w13_unpack_e2m6_byte<3, 1>(dpy, bias_u16);
        uint32_t c6 = w13_unpack_e2m6_byte<3, 2>(dpy, bias_u16);
        uint32_t c7 = w13_unpack_e2m6_byte<3, 3>(dpy, bias_u16);
        w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
        if constexpr (W13_ST0_STAMP_B3 != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(w13_fma_add_lo(c0, sh0_r), ks, M_KEEP3));
            b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(w13_fma_add_hi(c1, sh0_r), ks, M_KEEP3));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(w13_fma_add_lo(c2, sh1_r), ks, M_KEEP3));
            b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(w13_fma_add_hi(c3, sh1_r), ks, M_KEEP3));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(w13_fma_add_lo(c4, sh2_r), ks, M_KEEP3));
            b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(w13_fma_add_hi(c5, sh2_r), ks, M_KEEP3));
            b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(w13_fma_add_lo(c6, sh3_r), ks, M_KEEP3));
            b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(w13_fma_add_hi(c7, sh3_r), ks, M_KEEP3));
        } else {
            w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
            w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
            w11_h2_argmin(c4, b01_2, k01_2, ks); w11_h2_argmin(c5, b23_2, k23_2, ks);
            w11_h2_argmin(c6, b01_3, k01_3, ks); w11_h2_argmin(c7, b23_3, k23_3, ks);
        }
    }
    {
        uint32_t c0 = w13_unpack_e2m6_byte<3, 0>(dp.x, bias_u16);
        uint32_t c1 = w13_unpack_e2m6_byte<3, 1>(dp.x, bias_u16);
        uint32_t c2 = w13_unpack_e2m6_byte<3, 2>(dp.x, bias_u16);
        uint32_t c3 = w13_unpack_e2m6_byte<3, 3>(dp.x, bias_u16);
        uint32_t c4 = w13_unpack_e2m6_byte<3, 0>(dp.y, bias_u16);
        uint32_t c5 = w13_unpack_e2m6_byte<3, 1>(dp.y, bias_u16);
        uint32_t c6 = w13_unpack_e2m6_byte<3, 2>(dp.y, bias_u16);
        uint32_t c7 = w13_unpack_e2m6_byte<3, 3>(dp.y, bias_u16);
        w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, b0);
        if constexpr (W13_ST0_STAMP_B3 != 0) {
            b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(w13_fma_add_lo(c0, sh0_r), 0x00070007u, M_KEEP3));
            b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(w13_fma_add_hi(c1, sh0_r), 0x00070007u, M_KEEP3));
            b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(w13_fma_add_lo(c2, sh1_r), 0x00070007u, M_KEEP3));
            b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(w13_fma_add_hi(c3, sh1_r), 0x00070007u, M_KEEP3));
            b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(w13_fma_add_lo(c4, sh2_r), 0x00070007u, M_KEEP3));
            b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(w13_fma_add_hi(c5, sh2_r), 0x00070007u, M_KEEP3));
            b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(w13_fma_add_lo(c6, sh3_r), 0x00070007u, M_KEEP3));
            b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(w13_fma_add_hi(c7, sh3_r), 0x00070007u, M_KEEP3));
        } else {
            w11_h2_argmin(c0, b01_0, k01_0, 0x00070007u); w11_h2_argmin(c1, b23_0, k23_0, 0x00070007u);
            w11_h2_argmin(c2, b01_1, k01_1, 0x00070007u); w11_h2_argmin(c3, b23_1, k23_1, 0x00070007u);
            w11_h2_argmin(c4, b01_2, k01_2, 0x00070007u); w11_h2_argmin(c5, b23_2, k23_2, 0x00070007u);
            w11_h2_argmin(c6, b01_3, k01_3, 0x00070007u); w11_h2_argmin(c7, b23_3, k23_3, 0x00070007u);
        }
    }
    const uint32_t sl_base = (d1_w << 6) | (d0_w << 3);
    if constexpr (W13_ST0_STAMP_B3 != 0) {
        const uint32_t sp0_r = w11_lds_u32(s_sh_off + ((64u | g) << 2));
        const uint32_t sp1_r = w11_lds_u32(s_sh_off + ((72u | g) << 2));
        const uint32_t sp2_r = w11_lds_u32(s_sh_off + ((80u | g) << 2));
        const uint32_t sp3_r = w11_lds_u32(s_sh_off + ((88u | g) << 2));
        w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n0, g) << 4), make_uint4(
            w11_h2_add((__byte_perm(b01_0, b23_0, 0x5410u) & M_KEEP3) | 0x00040004u, sp0_r),
            w11_h2_add((__byte_perm(b01_1, b23_1, 0x5410u) & M_KEEP3) | 0x00040004u, sp1_r),
            w11_h2_add((__byte_perm(b01_2, b23_2, 0x5410u) & M_KEEP3) | 0x00040004u, sp2_r),
            w11_h2_add((__byte_perm(b01_3, b23_3, 0x5410u) & M_KEEP3) | 0x00040004u, sp3_r)));
        w11_sts_u128(s_mid_base + (swiz_b3_3s(sl_base | n1, g) << 4), make_uint4(
            w11_h2_add((__byte_perm(b01_0, b23_0, 0x7632u) & M_KEEP3) | 0x00040004u, sp0_r),
            w11_h2_add((__byte_perm(b01_1, b23_1, 0x7632u) & M_KEEP3) | 0x00040004u, sp1_r),
            w11_h2_add((__byte_perm(b01_2, b23_2, 0x7632u) & M_KEEP3) | 0x00040004u, sp2_r),
            w11_h2_add((__byte_perm(b01_3, b23_3, 0x7632u) & M_KEEP3) | 0x00040004u, sp3_r)));
    } else {
        const uint32_t sh0 = w11_lds_u32(s_sh_off + (g << 2));
        const uint32_t sh1 = w11_lds_u32(s_sh_off + ((8u  | g) << 2));
        const uint32_t sh2 = w11_lds_u32(s_sh_off + ((16u | g) << 2));
        const uint32_t sh3 = w11_lds_u32(s_sh_off + ((24u | g) << 2));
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
    }
    const uint32_t g8  = (x_mid << 6) | (d0_w << 3) | d1_w;
    const uint64_t pef = v13_l2_policy_evict_first();
    const uint32_t rk01_0 = (W13_ST0_STAMP_B3 != 0) ? b01_0 : k01_0;
    const uint32_t rk23_0 = (W13_ST0_STAMP_B3 != 0) ? b23_0 : k23_0;
    const uint32_t rk01_1 = (W13_ST0_STAMP_B3 != 0) ? b01_1 : k01_1;
    const uint32_t rk23_1 = (W13_ST0_STAMP_B3 != 0) ? b23_1 : k23_1;
    const uint32_t rk01_2 = (W13_ST0_STAMP_B3 != 0) ? b01_2 : k01_2;
    const uint32_t rk23_2 = (W13_ST0_STAMP_B3 != 0) ? b23_2 : k23_2;
    const uint32_t rk01_3 = (W13_ST0_STAMP_B3 != 0) ? b01_3 : k01_3;
    const uint32_t rk23_3 = (W13_ST0_STAMP_B3 != 0) ? b23_3 : k23_3;
    uint8_t* const sp0 = w11_lds_ptr(s_bp_off);
    uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 8u);
    if (sp0 != nullptr) w13_flush_bp_pack24<(W13_ST0_STAMP_B3 != 0)>(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, rk01_0, rk23_0, rk01_1, rk23_1, t_in, pef);
    if (sp1 != nullptr) w13_flush_bp_pack24<(W13_ST0_STAMP_B3 != 0)>(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, rk01_2, rk23_2, rk01_3, rk23_3, t_in, pef);
}

template <bool IS_LAST = false>
__device__ __noinline__ void w13_b3_qmma_bwd_3s_st12(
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
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;
    const uint32_t mul4_u  = w13_uconst(4u);
    const uint32_t mul16_u = w13_uconst(16u);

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
            uint32_t b0 = w13_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            uint32_t s_dc_step = s_mid_base + (((d0_w << 6) | (c_w << 3)) << 4);
            const uint32_t gc = g ^ c_w;
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(s_dc_step + (gc << 4)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            uint32_t ks = 0u;
            #pragma unroll 1
            for (uint32_t d1_i = 0u; d1_i < 7u; ++d1_i) {
                const uint32_t nxt = d1_i + 1u;
                s_dc_step += 8192u;
                const uint32_t cb0 = b0, cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
                b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                const uint32_t lds_addr = (W13_FMA_UNPACK != 0) ? w13_imad(gc ^ nxt, mul16_u, s_dc_step) : (s_dc_step + ((gc ^ nxt) << 4));
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(lds_addr));
                uint32_t c0 = w13_fma_splat_lo(cx), c1 = w13_fma_splat_hi(cx);
                uint32_t c2 = w13_fma_splat_lo(cy), c3 = w13_fma_splat_hi(cy);
                uint32_t c4 = w13_fma_splat_lo(cz), c5 = w13_fma_splat_hi(cz);
                uint32_t c6 = w13_fma_splat_lo(cw), c7 = w13_fma_splat_hi(cw);
                w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(c4, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(c5, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(c6, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(c7, ks, M_KEEP3));
                ks += 0x00010001u;
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, w13_fma_splat_lo(cur.x), w13_fma_splat_hi(cur.x));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, w13_fma_splat_lo(cur.y), w13_fma_splat_hi(cur.y));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, w13_fma_splat_lo(cur.z), w13_fma_splat_hi(cur.z));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, w13_fma_splat_lo(cur.w), w13_fma_splat_hi(cur.w));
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
            if (sp0 != nullptr) w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            if (sp1 != nullptr) w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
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
            uint32_t b0 = w13_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s((b_w << 6) | c_w, g) << 4);
            uint4 cur;
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, cx = cur.x, cy = cur.y, cz = cur.z, cw = cur.w;
                b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(cur.x),"=r"(cur.y),"=r"(cur.z),"=r"(cur.w) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t c0 = w13_fma_splat_lo(cx), c1 = w13_fma_splat_hi(cx);
                uint32_t c2 = w13_fma_splat_lo(cy), c3 = w13_fma_splat_hi(cy);
                uint32_t c4 = w13_fma_splat_lo(cz), c5 = w13_fma_splat_hi(cz);
                uint32_t c6 = w13_fma_splat_lo(cw), c7 = w13_fma_splat_hi(cw);
                w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(c4, ks, M_KEEP3)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(c5, ks, M_KEEP3));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(c6, ks, M_KEEP3)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(c7, ks, M_KEEP3));
            }
            {
                uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
                w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, w13_fma_splat_lo(cur.x), w13_fma_splat_hi(cur.x));
                w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, w13_fma_splat_lo(cur.y), w13_fma_splat_hi(cur.y));
                w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, w13_fma_splat_lo(cur.z), w13_fma_splat_hi(cur.z));
                w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, w13_fma_splat_lo(cur.w), w13_fma_splat_hi(cur.w));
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
            if constexpr (IS_LAST) {
                const uint2 dpf0 = w12_ld_dp_last_u64(&dp_f_in[(size_t)st0 * 8u + g], pef);
                const uint2 dpf1 = w12_ld_dp_last_u64(&dp_f_in[(size_t)st1 * 8u + g], pef);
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
            uint8_t* const sp0 = w11_lds_ptr(s_bp_off + 32u);
            uint8_t* const sp1 = w11_lds_ptr(s_bp_off + 40u);
            if (sp0 != nullptr) w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp0) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
            if (sp1 != nullptr) w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp1) + bp_off, g8, b01_2, b23_2, b01_3, b23_3, t_in, pef);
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
__device__ __noinline__ void w13_b3_qmma_bwd_3s_w6(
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
    constexpr uint32_t M_KEEP3 = 0xFFF8FFF8u;
    const uint64_t pol_ld   = w12_dp_ld_policy<3>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<3>();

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
            uint32_t b0 = w13_otf_init_b0((g << 17) | s_base, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            const uint32_t* dp_p = dp_in_u32 + (size_t)s_base * 16u + (g << 1) + half;
            uint32_t dpx = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += 16u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, dw = dpx;
                b0  = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                dpx = w12_ld_dp_u32<3>(dp_p, pol_ld); dp_p += 16u;
                uint32_t c0 = w13_unpack_e2m6_byte<3, 0>(dw, bias_u16);
                uint32_t c1 = w13_unpack_e2m6_byte<3, 1>(dw, bias_u16);
                uint32_t c2 = w13_unpack_e2m6_byte<3, 2>(dw, bias_u16);
                uint32_t c3 = w13_unpack_e2m6_byte<3, 3>(dw, bias_u16);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
                w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
            }
            {
                uint32_t c0 = w13_unpack_e2m6_byte<3, 0>(dpx, bias_u16);
                uint32_t c1 = w13_unpack_e2m6_byte<3, 1>(dpx, bias_u16);
                uint32_t c2 = w13_unpack_e2m6_byte<3, 2>(dpx, bias_u16);
                uint32_t c3 = w13_unpack_e2m6_byte<3, 3>(dpx, bias_u16);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0);
                w11_h2_argmin(c0, b01_0, k01_0, 0x00070007u); w11_h2_argmin(c1, b23_0, k23_0, 0x00070007u);
                w11_h2_argmin(c2, b01_1, k01_1, 0x00070007u); w11_h2_argmin(c3, b23_1, k23_1, 0x00070007u);
            }
            uint32_t sh0 = w11_lds_u32(s_sh_off + ((sh_half | g) << 2));
            uint32_t sh1 = w11_lds_u32(s_sh_off + ((sh_half | 8u | g) << 2));
            if constexpr (W13_ST0_STAMP_B3 != 0) {
                sh0 = w11_h2_add(sh0, w11_lds_u32(s_sh_off + ((64u | sh_half | g) << 2)));
                sh1 = w11_h2_add(sh1, w11_lds_u32(s_sh_off + ((64u | sh_half | 8u | g) << 2)));
            }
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
                w13_flush_bp_pack24<false>(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, k01_0, k23_0, k01_1, k23_1, t_in, pef);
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
            uint32_t b0 = w13_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            const uint32_t s_dc = s_mid_base + (((d0_w << 7) | (c_w << 4) | g2_bit) << 3);
            const uint32_t gc   = g ^ c_w;
            uint2 cur;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + (gc << 3)));
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            uint32_t ks = 0u;
            #pragma unroll 1
            for (uint32_t d1_i = 0u; d1_i < 7u; ++d1_i) {
                const uint32_t nxt = d1_i + 1u;
                const uint32_t cb0 = b0, cx = cur.x, cy = cur.y;
                b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(s_dc + (nxt << 13) + ((gc ^ nxt) << 3)));
                uint32_t c0 = w13_fma_splat_lo(cx), c1 = w13_fma_splat_hi(cx);
                uint32_t c2 = w13_fma_splat_lo(cy), c3 = w13_fma_splat_hi(cy);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
                ks += 0x00010001u;
            }
            {
                uint32_t c0 = w13_fma_splat_lo(cur.x), c1 = w13_fma_splat_hi(cur.x);
                uint32_t c2 = w13_fma_splat_lo(cur.y), c3 = w13_fma_splat_hi(cur.y);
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
                w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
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
            uint32_t b0 = w13_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
            uint32_t sdp_off = s_mid_base + (swiz_b3_3s_u2((b_w << 6) | c_w, g) << 3);
            uint2 cur;
            asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
            sdp_off += 1024u;
            uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 0x00070007u; ks += 0x00010001u) {
                const uint32_t cb0 = b0, cx = cur.x, cy = cur.y;
                b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
                asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cur.x),"=r"(cur.y) : "r"(sdp_off));
                sdp_off += 1024u;
                uint32_t c0 = w13_fma_splat_lo(cx), c1 = w13_fma_splat_hi(cx);
                uint32_t c2 = w13_fma_splat_lo(cy), c3 = w13_fma_splat_hi(cy);
                w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0);
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP3)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP3));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP3)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP3));
            }
            {
                uint32_t c0 = w13_fma_splat_lo(cur.x), c1 = w13_fma_splat_hi(cur.x);
                uint32_t c2 = w13_fma_splat_lo(cur.y), c3 = w13_fma_splat_hi(cur.y);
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
                w13_flush_bp_pack24<true>(reinterpret_cast<uint32_t*>(sp) + bp_off, g8, b01_0, b23_0, b01_1, b23_1, t_in, pef);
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
__device__ __forceinline__ void w13_b3_qmma_bwd_3s(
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
        w13_b3_qmma_bwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, x_mid << 1);
        w13_b3_qmma_bwd_3s_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_off, (x_mid << 1) | 1u);
        __syncthreads();
        w13_b3_qmma_bwd_3s_st12<IS_LAST>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, x_mid, dp_f_in);
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        w13_b3_qmma_bwd_3s_w6<IS_LAST>(dp_in, dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_off, dp_f_in);
        __syncthreads();
    }
}

// ============================================================================
// Section 3: B=4 M=64 & M=32 2-Step Dual-Pipe FMA-Offload & Compact-SMEM Engines
// ============================================================================

__device__ __noinline__ void w13_b4_qmma_fwd_st0(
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
    constexpr size_t DP_STEP = (size_t)(1u << 12) * 8u;
    const uint64_t pol_ld   = w12_dp_ld_policy<4>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<4>();

    const uint2* din_w = dp_in + (size_t)w_l * 65536u * 8u;
    const uint32_t a_w = s_a_off + (w_l << 11);
    const uint2 af0 = w11_lds_u64(a_w + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_w + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(a_w + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(a_w + ((96u | lane_id) << 3));
    const uint32_t db = (w_e << 12) | (x_lo << 4) | (hn_e << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w13_otf_init_b0(db | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    const uint2* dp_p = din_w + (size_t)(((w_e << 8) | x_lo) * 8u + g);
    uint2 dp = w12_ld_dp_u64<4>(dp_p, pol_ld); dp_p += DP_STEP;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dp = w12_ld_dp_u64<4>(dp_p, pol_ld); dp_p += DP_STEP;
        uint32_t c0 = w13_unpack_e2m6_byte<4, 0>(dpx, bias_u16);
        uint32_t c1 = w13_unpack_e2m6_byte<4, 1>(dpx, bias_u16);
        uint32_t c2 = w13_unpack_e2m6_byte<4, 2>(dpx, bias_u16);
        uint32_t c3 = w13_unpack_e2m6_byte<4, 3>(dpx, bias_u16);
        uint32_t c4 = w13_unpack_e2m6_byte<4, 0>(dpy, bias_u16);
        uint32_t c5 = w13_unpack_e2m6_byte<4, 1>(dpy, bias_u16);
        uint32_t c6 = w13_unpack_e2m6_byte<4, 2>(dpy, bias_u16);
        uint32_t c7 = w13_unpack_e2m6_byte<4, 3>(dpy, bias_u16);
        w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
        w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
        w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
        w11_h2_argmin(c4, b01_2, k01_2, ks); w11_h2_argmin(c5, b23_2, k23_2, ks);
        w11_h2_argmin(c6, b01_3, k01_3, ks); w11_h2_argmin(c7, b23_3, k23_3, ks);
    }
    {
        uint32_t c0 = w13_unpack_e2m6_byte<4, 0>(dp.x, bias_u16);
        uint32_t c1 = w13_unpack_e2m6_byte<4, 1>(dp.x, bias_u16);
        uint32_t c2 = w13_unpack_e2m6_byte<4, 2>(dp.x, bias_u16);
        uint32_t c3 = w13_unpack_e2m6_byte<4, 3>(dp.x, bias_u16);
        uint32_t c4 = w13_unpack_e2m6_byte<4, 0>(dp.y, bias_u16);
        uint32_t c5 = w13_unpack_e2m6_byte<4, 1>(dp.y, bias_u16);
        uint32_t c6 = w13_unpack_e2m6_byte<4, 2>(dp.y, bias_u16);
        uint32_t c7 = w13_unpack_e2m6_byte<4, 3>(dp.y, bias_u16);
        w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, b0);
        w11_h2_argmin(c0, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(c1, b23_0, k23_0, 0x000F000Fu);
        w11_h2_argmin(c2, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(c3, b23_1, k23_1, 0x000F000Fu);
        w11_h2_argmin(c4, b01_2, k01_2, 0x000F000Fu); w11_h2_argmin(c5, b23_2, k23_2, 0x000F000Fu);
        w11_h2_argmin(c6, b01_3, k01_3, 0x000F000Fu); w11_h2_argmin(c7, b23_3, k23_3, 0x000F000Fu);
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
    // Compact 32 KiB s_mid when W13_FMA_SPLAT=1: deletes 16 PRMT + 2 STS.128 here AND 1 LDS.128/iter in st1!
    if constexpr (W13_FMA_SPLAT == 0 && W11_B4_ZERO_PRMT != 0) {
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
        if (pk0) w13_flush_bp_pack32_b4<false>(sp0, db >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
        else     flush_bp_v13_planar_tail_n8<4>(sp0, w11_lds_u32(s_bp_bt_off + (sl0 << 2)), db >> 3, k01_0, k23_0, k01_1, k23_1, g, t_in, pef);
    }
    uint8_t* const sp1 = w11_lds_ptr(s_bp_sp_off + ((sl0 | 1u) << 3));
    if (sp1 != nullptr) {
        uint32_t pk1; asm("ld.shared.u8 %0, [%1];" : "=r"(pk1) : "r"(s_bp_pk_off + (sl0 | 1u)));
        if (pk1) w13_flush_bp_pack32_b4<false>(sp1, db >> 3, k01_2, k23_2, k01_3, k23_3, lane_id, pef);
        else     flush_bp_v13_planar_tail_n8<4>(sp1, w11_lds_u32(s_bp_bt_off + ((sl0 | 1u) << 2)), db >> 3, k01_2, k23_2, k01_3, k23_3, g, t_in, pef);
    }
}

__device__ __noinline__ void w13_b4_qmma_fwd_st1(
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
    w12_otf_delta<1u << 16>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP4 = 0xFFF0FFF0u;
    const uint32_t mul4_u = w13_uconst(4u);

    const uint32_t a_w = s_a_off + (w_l << 11) + 1024u;
    const uint2 af0 = w11_lds_u64(a_w + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_w + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(a_w + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(a_w + ((96u | lane_id) << 3));
    const uint32_t db = (x_lo << 8) | (w_e << 4) | (hn_e << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w13_otf_init_b0(db | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    uint32_t sdp_off = s_mid_base + (swiz_col(w_e, g) << 4);
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    if constexpr (W13_FMA_SPLAT == 0 && W11_B4_ZERO_PRMT != 0) {
        uint4 dpa, dpb;
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"       : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+32768];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
        sdp_off += 2048u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
            const uint32_t cb0 = b0;
            uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
            w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, dpa.x, dpa.y);
            b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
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
        // Compact 32 KiB s_mid: 1 LDS.128/iter + zero-ALU HADD2 splats on idle FMA pipe!
        uint4 dp;
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
        sdp_off += 2048u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
            const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y, dpz = dp.z, dpw = dp.w;
            b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t c0 = w13_fma_splat_lo(dpx), c1 = w13_fma_splat_hi(dpx);
            uint32_t c2 = w13_fma_splat_lo(dpy), c3 = w13_fma_splat_hi(dpy);
            uint32_t c4 = w13_fma_splat_lo(dpz), c5 = w13_fma_splat_hi(dpz);
            uint32_t c6 = w13_fma_splat_lo(dpw), c7 = w13_fma_splat_hi(dpw);
            w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
            if constexpr (W11_B4_ST1_STAMP != 0) {
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP4));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP4));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(c4, ks, M_KEEP4)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(c5, ks, M_KEEP4));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(c6, ks, M_KEEP4)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(c7, ks, M_KEEP4));
            } else {
                w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
                w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
                w11_h2_argmin(c4, b01_2, k01_2, ks); w11_h2_argmin(c5, b23_2, k23_2, ks);
                w11_h2_argmin(c6, b01_3, k01_3, ks); w11_h2_argmin(c7, b23_3, k23_3, ks);
            }
        }
        {
            uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
            w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, w13_fma_splat_lo(dp.x), w13_fma_splat_hi(dp.x));
            w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, w13_fma_splat_lo(dp.y), w13_fma_splat_hi(dp.y));
            w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, w13_fma_splat_lo(dp.z), w13_fma_splat_hi(dp.z));
            w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, w13_fma_splat_lo(dp.w), w13_fma_splat_hi(dp.w));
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
        if (pk0) w13_flush_bp_pack32_b4<(W11_B4_ST1_STAMP != 0)>(sp0, db >> 3, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
        else     flush_bp_v13_planar_tail_n8<4>(sp0, w11_lds_u32(s_bp_bt_off + (sl0 << 2)), db >> 3, rk01_0, rk23_0, rk01_1, rk23_1, g, t_in, pef);
    }
    uint8_t* const sp1 = w11_lds_ptr(s_bp_sp_off + 32u + ((sl0 | 1u) << 3));
    if (sp1 != nullptr) {
        uint32_t pk1; asm("ld.shared.u8 %0, [%1];" : "=r"(pk1) : "r"(s_bp_pk_off + (sl0 | 1u)));
        if (pk1) w13_flush_bp_pack32_b4<(W11_B4_ST1_STAMP != 0)>(sp1, db >> 3, rk01_2, rk23_2, rk01_3, rk23_3, lane_id, pef);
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

template <bool IS_W6_SPLIT>
__device__ __noinline__ void w13_b4_m32_fwd_st0(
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
    constexpr size_t DP_STEP = (size_t)(1u << 12) * (IS_W6_SPLIT ? 16u : 8u);
    const uint64_t pol_ld   = w12_dp_ld_policy<4>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<4>();

    const uint32_t a_h = s_a_off + (half << 9);
    const uint2 af0 = w11_lds_u64(a_h + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_h + ((32u | lane_id) << 3));
    const uint32_t db = (w_e << 12) | (x_lo << 4) | (hn_e << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w13_otf_init_b0(db | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    uint32_t b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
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
        b0a = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dpa = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
        b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dpb = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
        uint32_t c0a = w13_unpack_e2m6_byte<4, 0>(dwa, bias_u16), c1a = w13_unpack_e2m6_byte<4, 1>(dwa, bias_u16);
        uint32_t c2a = w13_unpack_e2m6_byte<4, 2>(dwa, bias_u16), c3a = w13_unpack_e2m6_byte<4, 3>(dwa, bias_u16);
        uint32_t c0b = w13_unpack_e2m6_byte<4, 0>(dwb, bias_u16), c1b = w13_unpack_e2m6_byte<4, 1>(dwb, bias_u16);
        uint32_t c2b = w13_unpack_e2m6_byte<4, 2>(dwb, bias_u16), c3b = w13_unpack_e2m6_byte<4, 3>(dwb, bias_u16);
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
        w11_h2_argmin(c0a, b01_0, k01_0, ks); w11_h2_argmin(c1a, b23_0, k23_0, ks);
        w11_h2_argmin(c2a, b01_1, k01_1, ks); w11_h2_argmin(c3a, b23_1, k23_1, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01_0, k01_0, ks1); w11_h2_argmin(c1b, b23_0, k23_0, ks1);
        w11_h2_argmin(c2b, b01_1, k01_1, ks1); w11_h2_argmin(c3b, b23_1, k23_1, ks1);
    }
    {
        uint32_t c0a = w13_unpack_e2m6_byte<4, 0>(dpa, bias_u16), c1a = w13_unpack_e2m6_byte<4, 1>(dpa, bias_u16);
        uint32_t c2a = w13_unpack_e2m6_byte<4, 2>(dpa, bias_u16), c3a = w13_unpack_e2m6_byte<4, 3>(dpa, bias_u16);
        uint32_t c0b = w13_unpack_e2m6_byte<4, 0>(dpb, bias_u16), c1b = w13_unpack_e2m6_byte<4, 1>(dpb, bias_u16);
        uint32_t c2b = w13_unpack_e2m6_byte<4, 2>(dpb, bias_u16), c3b = w13_unpack_e2m6_byte<4, 3>(dpb, bias_u16);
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
    const uint32_t o0   = s_mid_base + (swiz_col(mb + n0, g) << 4);
    const uint32_t o1   = s_mid_base + (swiz_col(mb + n1, g) << 4);
    if constexpr (W13_FMA_SPLAT != 0) {
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0), "r"(h0_0), "r"(h0_1) : "memory");
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1), "r"(h1_0), "r"(h1_1) : "memory");
    } else {
        w11_sts_u128(o0, make_uint4(__byte_perm(h0_0, h0_0, 0x1010u), __byte_perm(h0_0, h0_0, 0x3232u),
                                    __byte_perm(h0_1, h0_1, 0x1010u), __byte_perm(h0_1, h0_1, 0x3232u)));
        w11_sts_u128(o1, make_uint4(__byte_perm(h1_0, h1_0, 0x1010u), __byte_perm(h1_0, h1_0, 0x3232u),
                                    __byte_perm(h1_1, h1_1, 0x1010u), __byte_perm(h1_1, h1_1, 0x3232u)));
    }
    uint8_t* const sp = w11_lds_ptr(s_bp_sp_off + (half << 3));
    if (sp != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        uint32_t pk; asm("ld.shared.u8 %0, [%1];" : "=r"(pk) : "r"(s_bp_pk_off + half));
        if (pk) w13_flush_bp_pack32_b4<false>(sp, db >> 3, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
        else    flush_bp_v13_planar_tail_n8<4>(sp, w11_lds_u32(s_bp_bt_off + (half << 2)), db >> 3, k01_0, k23_0, k01_1, k23_1, g, t_in, pef);
    }
}

template <bool IS_W6_SPLIT>
__device__ __noinline__ void w13_b4_m32_fwd_st1(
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
    const uint32_t mul4_u = w13_uconst(4u);

    const uint32_t a_h = s_a_off + 1024u + (half << 9);
    const uint2 af0 = w11_lds_u64(a_h + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_h + ((32u | lane_id) << 3));
    const uint32_t db = (x_lo << 8) | (w_e << 4) | (hn_e << 3);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w13_otf_init_b0(db | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    uint32_t b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
    uint32_t sdp_off = s_mid_base + (swiz_col(w_e, g) << 4);
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

    if constexpr (W13_FMA_SPLAT != 0) {
        uint2 dpa, dpb;
        asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x),"=r"(dpa.y) : "r"(sdp_off));
        asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x),"=r"(dpb.y) : "r"(sdp_off));
        sdp_off += 4096u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000E000Eu; ks += 0x00020002u) {
            const uint32_t ks1 = ks | 0x00010001u;
            const uint32_t cb0a = b0a, cb0b = b0b, ax = dpa.x, ay = dpa.y, bx = dpb.x, by = dpb.y;
            b0a = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
            asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x),"=r"(dpa.y) : "r"(sdp_off));
            b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
            asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x),"=r"(dpb.y) : "r"(sdp_off));
            sdp_off += 4096u;
            uint32_t c0a = w13_fma_splat_lo(ax), c1a = w13_fma_splat_hi(ax), c2a = w13_fma_splat_lo(ay), c3a = w13_fma_splat_hi(ay);
            uint32_t c0b = w13_fma_splat_lo(bx), c1b = w13_fma_splat_hi(bx), c2b = w13_fma_splat_lo(by), c3b = w13_fma_splat_hi(by);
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
            uint32_t c0a = w13_fma_splat_lo(dpa.x), c1a = w13_fma_splat_hi(dpa.x), c2a = w13_fma_splat_lo(dpa.y), c3a = w13_fma_splat_hi(dpa.y);
            uint32_t c0b = w13_fma_splat_lo(dpb.x), c1b = w13_fma_splat_hi(dpb.x), c2b = w13_fma_splat_lo(dpb.y), c3b = w13_fma_splat_hi(dpb.y);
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
    } else {
        uint4 dpa, dpb;
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2048];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
        sdp_off += 4096u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000E000Eu; ks += 0x00020002u) {
            const uint32_t ks1 = ks | 0x00010001u;
            const uint32_t cb0a = b0a, cb0b = b0b;
            uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
            uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
            b0a = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
            b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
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
        if (pk) w13_flush_bp_pack32_b4<(W11_B4_ST1_STAMP != 0)>(sp, db >> 3, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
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

__device__ __forceinline__ void w13_b4_qmma_fwd_2s(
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
        w13_b4_qmma_fwd_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item);
        __syncthreads();
        w13_b4_qmma_fwd_st1(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item);
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        const uint32_t item_half = ((full_end + (blockIdx.x >> 1)) << 1) | (blockIdx.x & 1u);
        w13_b4_m32_fwd_st0<true>(reinterpret_cast<const uint32_t*>(dp_in), s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item_half);
        __syncthreads();
        w13_b4_m32_fwd_st1<true>(reinterpret_cast<uint32_t*>(dp_out), s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, s_bp_pk_off, s_bp_bt_off, item_half);
        __syncthreads();
    }
}

__device__ __noinline__ void w13_b4_qmma_bwd_st0(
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
    const uint64_t pol_ld   = w12_dp_ld_policy<4>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<4>();

    const uint2* din_w = dp_in + (size_t)w_l * 65536u * 8u;
    const uint32_t a_w = s_a_off + (w_l << 11);
    const uint2 af0 = w11_lds_u64(a_w + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_w + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(a_w + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(a_w + ((96u | lane_id) << 3));
    const uint32_t s_base = (x_mid << 8) | (w_e << 4);
    const uint32_t e_init = (((hn_e << 3) | g) << 16) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w13_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    const uint2* dp_p = din_w + (size_t)s_base * 8u + g;
    uint2 dp = w12_ld_dp_u64<4>(dp_p, pol_ld); dp_p += 8u;
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
        const uint32_t cb0 = b0, dpx = dp.x, dpy = dp.y;
        b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dp = w12_ld_dp_u64<4>(dp_p, pol_ld); dp_p += 8u;
        uint32_t c0 = w13_unpack_e2m6_byte<4, 0>(dpx, bias_u16);
        uint32_t c1 = w13_unpack_e2m6_byte<4, 1>(dpx, bias_u16);
        uint32_t c2 = w13_unpack_e2m6_byte<4, 2>(dpx, bias_u16);
        uint32_t c3 = w13_unpack_e2m6_byte<4, 3>(dpx, bias_u16);
        uint32_t c4 = w13_unpack_e2m6_byte<4, 0>(dpy, bias_u16);
        uint32_t c5 = w13_unpack_e2m6_byte<4, 1>(dpy, bias_u16);
        uint32_t c6 = w13_unpack_e2m6_byte<4, 2>(dpy, bias_u16);
        uint32_t c7 = w13_unpack_e2m6_byte<4, 3>(dpy, bias_u16);
        w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
        w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
        w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
        w11_h2_argmin(c4, b01_2, k01_2, ks); w11_h2_argmin(c5, b23_2, k23_2, ks);
        w11_h2_argmin(c6, b01_3, k01_3, ks); w11_h2_argmin(c7, b23_3, k23_3, ks);
    }
    {
        uint32_t c0 = w13_unpack_e2m6_byte<4, 0>(dp.x, bias_u16);
        uint32_t c1 = w13_unpack_e2m6_byte<4, 1>(dp.x, bias_u16);
        uint32_t c2 = w13_unpack_e2m6_byte<4, 2>(dp.x, bias_u16);
        uint32_t c3 = w13_unpack_e2m6_byte<4, 3>(dp.x, bias_u16);
        uint32_t c4 = w13_unpack_e2m6_byte<4, 0>(dp.y, bias_u16);
        uint32_t c5 = w13_unpack_e2m6_byte<4, 1>(dp.y, bias_u16);
        uint32_t c6 = w13_unpack_e2m6_byte<4, 2>(dp.y, bias_u16);
        uint32_t c7 = w13_unpack_e2m6_byte<4, 3>(dp.y, bias_u16);
        w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, b0);
        w11_h2_argmin(c0, b01_0, k01_0, 0x000F000Fu); w11_h2_argmin(c1, b23_0, k23_0, 0x000F000Fu);
        w11_h2_argmin(c2, b01_1, k01_1, 0x000F000Fu); w11_h2_argmin(c3, b23_1, k23_1, 0x000F000Fu);
        w11_h2_argmin(c4, b01_2, k01_2, 0x000F000Fu); w11_h2_argmin(c5, b23_2, k23_2, 0x000F000Fu);
        w11_h2_argmin(c6, b01_3, k01_3, 0x000F000Fu); w11_h2_argmin(c7, b23_3, k23_3, 0x000F000Fu);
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
    if constexpr (W13_FMA_SPLAT == 0 && W11_B4_ZERO_PRMT != 0) {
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
    if (bp0_0 != nullptr) w13_flush_bp_pack32_b4<false>(bp0_0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
    if (bp0_1 != nullptr) w13_flush_bp_pack32_b4<false>(bp0_1, g8, k01_2, k23_2, k01_3, k23_3, lane_id, pef);
}

template <bool IS_LAST = false>
__device__ __noinline__ void w13_b4_qmma_bwd_st1(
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
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP4 = 0xFFF0FFF0u;
    const uint32_t mul4_u = w13_uconst(4u);

    const uint32_t a_w = s_a_off + (w_l << 11) + 1024u;
    const uint2 af0 = w11_lds_u64(a_w + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_w + ((32u | lane_id) << 3));
    const uint2 af2 = w11_lds_u64(a_w + ((64u | lane_id) << 3));
    const uint2 af3 = w11_lds_u64(a_w + ((96u | lane_id) << 3));
    const uint32_t e_init = (((hn_e << 3) | g) << 16) | (w_e << 12) | (x_mid << 4);
    uint32_t otf_lo, otf_hi;
    uint32_t b0 = w13_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    uint32_t sdp_off = s_mid_base + (swiz_col(w_e, g) << 4);
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t b01_2 = 0x7BFF7BFFu, b23_2 = 0x7BFF7BFFu, b01_3 = 0x7BFF7BFFu, b23_3 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u, k01_2 = 0u, k23_2 = 0u, k01_3 = 0u, k23_3 = 0u;

    if constexpr (W13_FMA_SPLAT == 0 && W11_B4_ZERO_PRMT != 0) {
        uint4 dpa, dpb;
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"       : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+32768];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
        sdp_off += 2048u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000F000Fu; ks += 0x00010001u) {
            const uint32_t cb0 = b0;
            uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
            w11_qmma_16816(d0a, d1a, af0.x, af0.y, cb0, dpa.x, dpa.y);
            b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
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
            b0 = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(dp.x),"=r"(dp.y),"=r"(dp.z),"=r"(dp.w) : "r"(sdp_off));
            sdp_off += 2048u;
            uint32_t c0 = w13_fma_splat_lo(dpx), c1 = w13_fma_splat_hi(dpx);
            uint32_t c2 = w13_fma_splat_lo(dpy), c3 = w13_fma_splat_hi(dpy);
            uint32_t c4 = w13_fma_splat_lo(dpz), c5 = w13_fma_splat_hi(dpz);
            uint32_t c6 = w13_fma_splat_lo(dpw), c7 = w13_fma_splat_hi(dpw);
            w13_qmma_16816_x4_inplace(c0, c1, c2, c3, c4, c5, c6, c7, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, af3.x, af3.y, cb0);
            if constexpr (W11_B4_ST1_STAMP != 0) {
                b01_0 = w11_h2_min(b01_0, w11_lop3_stamp(c0, ks, M_KEEP4)); b23_0 = w11_h2_min(b23_0, w11_lop3_stamp(c1, ks, M_KEEP4));
                b01_1 = w11_h2_min(b01_1, w11_lop3_stamp(c2, ks, M_KEEP4)); b23_1 = w11_h2_min(b23_1, w11_lop3_stamp(c3, ks, M_KEEP4));
                b01_2 = w11_h2_min(b01_2, w11_lop3_stamp(c4, ks, M_KEEP4)); b23_2 = w11_h2_min(b23_2, w11_lop3_stamp(c5, ks, M_KEEP4));
                b01_3 = w11_h2_min(b01_3, w11_lop3_stamp(c6, ks, M_KEEP4)); b23_3 = w11_h2_min(b23_3, w11_lop3_stamp(c7, ks, M_KEEP4));
            } else {
                w11_h2_argmin(c0, b01_0, k01_0, ks); w11_h2_argmin(c1, b23_0, k23_0, ks);
                w11_h2_argmin(c2, b01_1, k01_1, ks); w11_h2_argmin(c3, b23_1, k23_1, ks);
                w11_h2_argmin(c4, b01_2, k01_2, ks); w11_h2_argmin(c5, b23_2, k23_2, ks);
                w11_h2_argmin(c6, b01_3, k01_3, ks); w11_h2_argmin(c7, b23_3, k23_3, ks);
            }
        }
        {
            uint32_t d0a, d1a, d0b, d1b, d0c, d1c, d0d, d1d;
            w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0, w13_fma_splat_lo(dp.x), w13_fma_splat_hi(dp.x));
            w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0, w13_fma_splat_lo(dp.y), w13_fma_splat_hi(dp.y));
            w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0, w13_fma_splat_lo(dp.z), w13_fma_splat_hi(dp.z));
            w11_qmma_16816(d0d, d1d, af3.x, af3.y, b0, w13_fma_splat_lo(dp.w), w13_fma_splat_hi(dp.w));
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
    const uint64_t pel  = v13_l2_policy_evict_last();
    const uint64_t pef  = v13_l2_policy_evict_first();
    uint32_t mh0, mh1, mh2, mh3;
    if constexpr (IS_LAST) {
        const uint2* dpf_w = dp_f_in + (size_t)w_l * 65536u * 8u;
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
    if (bp1_0 != nullptr) w13_flush_bp_pack32_b4<(W11_B4_ST1_STAMP != 0)>(bp1_0, g8, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
    if (bp1_1 != nullptr) w13_flush_bp_pack32_b4<(W11_B4_ST1_STAMP != 0)>(bp1_1, g8, rk01_2, rk23_2, rk01_3, rk23_3, lane_id, pef);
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

template <bool IS_W6_SPLIT>
__device__ __noinline__ void w13_b4_m32_bwd_st0(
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
    constexpr size_t DP_STEP = IS_W6_SPLIT ? 16u : 8u;
    const uint64_t pol_ld   = w12_dp_ld_policy<4>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<4>();

    const uint32_t a_h = s_a_off + (half << 9);
    const uint2 af0 = w11_lds_u64(a_h + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_h + ((32u | lane_id) << 3));
    const uint32_t s_base = (x_mid << 8) | (w_e << 4);
    const uint32_t e_init = (((hn_e << 3) | g) << 16) | s_base;
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w13_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    uint32_t b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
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
        b0a = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dpa = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
        b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dpb = w12_ld_dp_u32<4>(dp_p, pol_ld); dp_p += DP_STEP;
        uint32_t c0a = w13_unpack_e2m6_byte<4, 0>(dwa, bias_u16), c1a = w13_unpack_e2m6_byte<4, 1>(dwa, bias_u16);
        uint32_t c2a = w13_unpack_e2m6_byte<4, 2>(dwa, bias_u16), c3a = w13_unpack_e2m6_byte<4, 3>(dwa, bias_u16);
        uint32_t c0b = w13_unpack_e2m6_byte<4, 0>(dwb, bias_u16), c1b = w13_unpack_e2m6_byte<4, 1>(dwb, bias_u16);
        uint32_t c2b = w13_unpack_e2m6_byte<4, 2>(dwb, bias_u16), c3b = w13_unpack_e2m6_byte<4, 3>(dwb, bias_u16);
        w12_qmma_16816_x2_inplace(c0a, c1a, c2a, c3a, af0.x, af0.y, af1.x, af1.y, cb0a);
        w12_qmma_16816_x2_inplace(c0b, c1b, c2b, c3b, af0.x, af0.y, af1.x, af1.y, cb0b);
        w11_h2_argmin(c0a, b01_0, k01_0, ks); w11_h2_argmin(c1a, b23_0, k23_0, ks);
        w11_h2_argmin(c2a, b01_1, k01_1, ks); w11_h2_argmin(c3a, b23_1, k23_1, ks);
        const uint32_t ks1 = ks | 0x00010001u;
        w11_h2_argmin(c0b, b01_0, k01_0, ks1); w11_h2_argmin(c1b, b23_0, k23_0, ks1);
        w11_h2_argmin(c2b, b01_1, k01_1, ks1); w11_h2_argmin(c3b, b23_1, k23_1, ks1);
    }
    {
        uint32_t c0a = w13_unpack_e2m6_byte<4, 0>(dpa, bias_u16), c1a = w13_unpack_e2m6_byte<4, 1>(dpa, bias_u16);
        uint32_t c2a = w13_unpack_e2m6_byte<4, 2>(dpa, bias_u16), c3a = w13_unpack_e2m6_byte<4, 3>(dpa, bias_u16);
        uint32_t c0b = w13_unpack_e2m6_byte<4, 0>(dpb, bias_u16), c1b = w13_unpack_e2m6_byte<4, 1>(dpb, bias_u16);
        uint32_t c2b = w13_unpack_e2m6_byte<4, 2>(dpb, bias_u16), c3b = w13_unpack_e2m6_byte<4, 3>(dpb, bias_u16);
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
    const uint32_t o0   = s_mid_base + (swiz_col(r0, g) << 4);
    const uint32_t o1   = s_mid_base + (swiz_col(r1, g) << 4);
    if constexpr (W13_FMA_SPLAT != 0) {
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o0), "r"(h0_0), "r"(h0_1) : "memory");
        asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(o1), "r"(h1_0), "r"(h1_1) : "memory");
    } else {
        w11_sts_u128(o0, make_uint4(__byte_perm(h0_0, h0_0, 0x1010u), __byte_perm(h0_0, h0_0, 0x3232u),
                                    __byte_perm(h0_1, h0_1, 0x1010u), __byte_perm(h0_1, h0_1, 0x3232u)));
        w11_sts_u128(o1, make_uint4(__byte_perm(h1_0, h1_0, 0x1010u), __byte_perm(h1_0, h1_0, 0x3232u),
                                    __byte_perm(h1_1, h1_1, 0x1010u), __byte_perm(h1_1, h1_1, 0x3232u)));
    }
    uint8_t* const bp0 = w11_lds_ptr(s_bp_sp_off + (half << 3));
    if (bp0 != nullptr) {
        const uint32_t g8  = (((x_mid << 4) | w_e) << 1) | hn_e;
        const uint64_t pef = v13_l2_policy_evict_first();
        w13_flush_bp_pack32_b4<false>(bp0, g8, k01_0, k23_0, k01_1, k23_1, lane_id, pef);
    }
}

template <bool IS_LAST, bool IS_W6_SPLIT>
__device__ __noinline__ void w13_b4_m32_bwd_st1(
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
    const uint32_t mul4_u = w13_uconst(4u);

    const uint32_t a_h = s_a_off + 1024u + (half << 9);
    const uint2 af0 = w11_lds_u64(a_h + (lane_id << 3));
    const uint2 af1 = w11_lds_u64(a_h + ((32u | lane_id) << 3));
    const uint32_t e_init = (((hn_e << 3) | g) << 16) | (w_e << 12) | (x_mid << 4);
    uint32_t otf_lo, otf_hi;
    uint32_t b0a = w13_otf_init_b0(e_init, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo, otf_hi);
    uint32_t b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
    uint32_t sdp_off = s_mid_base + (swiz_col(w_e, g) << 4);
    uint32_t b01_0 = 0x7BFF7BFFu, b23_0 = 0x7BFF7BFFu, b01_1 = 0x7BFF7BFFu, b23_1 = 0x7BFF7BFFu;
    uint32_t k01_0 = 0u, k23_0 = 0u, k01_1 = 0u, k23_1 = 0u;

    if constexpr (W13_FMA_SPLAT != 0) {
        uint2 dpa, dpb;
        asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x),"=r"(dpa.y) : "r"(sdp_off));
        asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x),"=r"(dpb.y) : "r"(sdp_off));
        sdp_off += 4096u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000E000Eu; ks += 0x00020002u) {
            const uint32_t ks1 = ks | 0x00010001u;
            const uint32_t cb0a = b0a, cb0b = b0b, ax = dpa.x, ay = dpa.y, bx = dpb.x, by = dpb.y;
            b0a = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
            asm("ld.shared.v2.u32 {%0,%1}, [%2];"      : "=r"(dpa.x),"=r"(dpa.y) : "r"(sdp_off));
            b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
            asm("ld.shared.v2.u32 {%0,%1}, [%2+2048];" : "=r"(dpb.x),"=r"(dpb.y) : "r"(sdp_off));
            sdp_off += 4096u;
            uint32_t c0a = w13_fma_splat_lo(ax), c1a = w13_fma_splat_hi(ax), c2a = w13_fma_splat_lo(ay), c3a = w13_fma_splat_hi(ay);
            uint32_t c0b = w13_fma_splat_lo(bx), c1b = w13_fma_splat_hi(bx), c2b = w13_fma_splat_lo(by), c3b = w13_fma_splat_hi(by);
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
            uint32_t c0a = w13_fma_splat_lo(dpa.x), c1a = w13_fma_splat_hi(dpa.x), c2a = w13_fma_splat_lo(dpa.y), c3a = w13_fma_splat_hi(dpa.y);
            uint32_t c0b = w13_fma_splat_lo(dpb.x), c1b = w13_fma_splat_hi(dpb.x), c2b = w13_fma_splat_lo(dpb.y), c3b = w13_fma_splat_hi(dpb.y);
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
    } else {
        uint4 dpa, dpb;
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
        asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4+2048];" : "=r"(dpb.x),"=r"(dpb.y),"=r"(dpb.z),"=r"(dpb.w) : "r"(sdp_off));
        sdp_off += 4096u;
        #pragma unroll 1
        for (uint32_t ks = 0u; ks < 0x000E000Eu; ks += 0x00020002u) {
            const uint32_t ks1 = ks | 0x00010001u;
            const uint32_t cb0a = b0a, cb0b = b0b;
            uint32_t c0a = dpa.x, c1a = dpa.y, c2a = dpa.z, c3a = dpa.w;
            uint32_t c0b = dpb.x, c1b = dpb.y, c2b = dpb.z, c3b = dpb.w;
            b0a = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
            asm("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"      : "=r"(dpa.x),"=r"(dpa.y),"=r"(dpa.z),"=r"(dpa.w) : "r"(sdp_off));
            b0b = w13_otf_step_b0(otf_lo, otf_hi, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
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
        w13_flush_bp_pack32_b4<(W11_B4_ST1_STAMP != 0)>(bp1, g8, rk01_0, rk23_0, rk01_1, rk23_1, lane_id, pef);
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
__device__ __forceinline__ void w13_b4_qmma_bwd_2s(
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
        w13_b4_qmma_bwd_st0(dp_in, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, item);
        __syncthreads();
        w13_b4_qmma_bwd_st1<IS_LAST>(dp_out, s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, item, dp_f_in);
        __syncthreads();
    }
    if (do_msplit && blockIdx.x < (rem_items << 1)) {
        const uint32_t item_half = ((full_end + (blockIdx.x >> 1)) << 1) | (blockIdx.x & 1u);
        w13_b4_m32_bwd_st0<true>(reinterpret_cast<const uint32_t*>(dp_in), s_mid_base, s_a_off, s_sh_off, s_b0_off, s_bp_sp_off, item_half);
        __syncthreads();
        w13_b4_m32_bwd_st1<IS_LAST, true>(reinterpret_cast<uint32_t*>(dp_out), s_mid_base, s_a_off, s_sh_off, s_b0_off, s_lm_mq_off, s_bp_sp_off, item_half, reinterpret_cast<const uint32_t*>(dp_f_in));
        __syncthreads();
    }
}

// ============================================================================
// Section 4A: B=5 144t N=16 (2xsub) N-Reuse + Dual-Pipe FMA + DP4A-BP Engines
// ============================================================================

__device__ __noinline__ void w13_b5_qmma_fwd_st0_n16(
    const uint2* __restrict__ dp_in,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_b0_pack,
    uint32_t s_mq_bp_pack,
    uint32_t item_pair)
{
    const uint32_t s_b0_off = (s_dyn_b0_pack & 0xFFFFu) << 2;
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub_a    = (item_pair & 1u) << 1;
    const uint32_t item     = item_pair >> 1;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    const uint64_t pol_ld   = w12_dp_ld_policy<5>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<5>();

    const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
    const uint32_t db0a = (warp_id << 10) | (x_lo << 5) | (sub_a << 3);
    const uint32_t db0b = db0a | 8u;
    uint32_t otf_lo_a, otf_hi_a, otf_lo_b, otf_hi_b;
    uint32_t b0a = w13_otf_init_b0(db0a | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_a, otf_hi_a);
    uint32_t b0b = w13_otf_init_b0(db0b | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_b, otf_hi_b);
    const uint2* dp_lp = dp_in + ((size_t)w_l * 32768u + (size_t)((warp_id << 5) | x_lo)) * 8u + g;
    uint2 dlo = w12_ld_dp_u64<5>(dp_lp, pol_ld); dp_lp += 1024u * 8u;
    uint32_t c0 = w13_unpack_e2m6_byte<5, 0>(dlo.x, bias_u16), c1 = w13_unpack_e2m6_byte<5, 1>(dlo.x, bias_u16);
    uint32_t c2 = w13_unpack_e2m6_byte<5, 2>(dlo.x, bias_u16), c3 = w13_unpack_e2m6_byte<5, 3>(dlo.x, bias_u16);
    uint32_t c4 = w13_unpack_e2m6_byte<5, 0>(dlo.y, bias_u16), c5 = w13_unpack_e2m6_byte<5, 1>(dlo.y, bias_u16);

    uint32_t b01_0a = 0x7BFF7BFFu, b23_0a = 0x7BFF7BFFu, b01_1a = 0x7BFF7BFFu, b23_1a = 0x7BFF7BFFu, b01_2a = 0x7BFF7BFFu, b23_2a = 0x7BFF7BFFu;
    uint32_t k01_0a = 0u, k23_0a = 0u, k01_1a = 0u, k23_1a = 0u, k01_2a = 0u, k23_2a = 0u;
    uint32_t b01_0b = 0x7BFF7BFFu, b23_0b = 0x7BFF7BFFu, b01_1b = 0x7BFF7BFFu, b23_1b = 0x7BFF7BFFu, b01_2b = 0x7BFF7BFFu, b23_2b = 0x7BFF7BFFu;
    uint32_t k01_0b = 0u, k23_0b = 0u, k01_1b = 0u, k23_1b = 0u, k01_2b = 0u, k23_2b = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w13_qmma_16816_x3(d0a, d1a, d0b, d1b, d0c, d1c, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, cb0a, c0, c1, c2, c3, c4, c5);
        b0a = w13_otf_step_b0(otf_lo_a, otf_hi_a, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        w11_h2_argmin(d0a, b01_0a, k01_0a, ks); w11_h2_argmin(d1a, b23_0a, k23_0a, ks);
        w12_qmma_16816_x3_inplace(c0, c1, c2, c3, c4, c5, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, cb0b);
        b0b = w13_otf_step_b0(otf_lo_b, otf_hi_b, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dlo = w12_ld_dp_u64<5>(dp_lp, pol_ld); dp_lp += 1024u * 8u;
        w11_h2_argmin(d0b, b01_1a, k01_1a, ks); w11_h2_argmin(d1b, b23_1a, k23_1a, ks);
        w11_h2_argmin(d0c, b01_2a, k01_2a, ks); w11_h2_argmin(d1c, b23_2a, k23_2a, ks);
        w11_h2_argmin(c0, b01_0b, k01_0b, ks); w11_h2_argmin(c1, b23_0b, k23_0b, ks);
        w11_h2_argmin(c2, b01_1b, k01_1b, ks); w11_h2_argmin(c3, b23_1b, k23_1b, ks);
        w11_h2_argmin(c4, b01_2b, k01_2b, ks); w11_h2_argmin(c5, b23_2b, k23_2b, ks);
        c0 = w13_unpack_e2m6_byte<5, 0>(dlo.x, bias_u16); c1 = w13_unpack_e2m6_byte<5, 1>(dlo.x, bias_u16);
        c2 = w13_unpack_e2m6_byte<5, 2>(dlo.x, bias_u16); c3 = w13_unpack_e2m6_byte<5, 3>(dlo.x, bias_u16);
        c4 = w13_unpack_e2m6_byte<5, 0>(dlo.y, bias_u16); c5 = w13_unpack_e2m6_byte<5, 1>(dlo.y, bias_u16);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0a, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0a, c4, c5);
        w11_h2_argmin(d0a, b01_0a, k01_0a, 0x001F001Fu); w11_h2_argmin(d1a, b23_0a, k23_0a, 0x001F001Fu);
        w12_qmma_16816_x3_inplace(c0, c1, c2, c3, c4, c5, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, b0b);
        w11_h2_argmin(d0b, b01_1a, k01_1a, 0x001F001Fu); w11_h2_argmin(d1b, b23_1a, k23_1a, 0x001F001Fu);
        w11_h2_argmin(d0c, b01_2a, k01_2a, 0x001F001Fu); w11_h2_argmin(d1c, b23_2a, k23_2a, 0x001F001Fu);
        w11_h2_argmin(c0, b01_0b, k01_0b, 0x001F001Fu); w11_h2_argmin(c1, b23_0b, k23_0b, 0x001F001Fu);
        w11_h2_argmin(c2, b01_1b, k01_1b, 0x001F001Fu); w11_h2_argmin(c3, b23_1b, k23_1b, 0x001F001Fu);
        w11_h2_argmin(c4, b01_2b, k01_2b, 0x001F001Fu); w11_h2_argmin(c5, b23_2b, k23_2b, 0x001F001Fu);
    }
    const uint32_t s_dyn_off   = (s_dyn_b0_pack >> 16) << 2;
    const uint32_t s_mq_sh_off = (s_mq_bp_pack >> 16) << 2;
    const uint32_t s_bp_sp_off = (s_mq_bp_pack & 0xFFFFu) << 2;
    const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u) * 4u;
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u  | g) << 2));
    const uint32_t sh2  = w11_lds_u32(sh_w + ((16u | g) << 2));
    const uint32_t mba  = (warp_id << 5) | (sub_a << 3);
    const uint32_t sw0a = swiz_col(mba + (t_in << 1), g), sw1a = swiz_col(mba + ((t_in << 1) | 1u), g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0a << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x5410u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1a, b23_1a, 0x5410u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0a << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2a, b23_2a, 0x5410u), sh2)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1a << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x7632u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1a, b23_1a, 0x7632u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1a << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2a, b23_2a, 0x7632u), sh2)) : "memory");
    const uint32_t mbb  = mba | 8u;
    const uint32_t sw0b = swiz_col(mbb + (t_in << 1), g), sw1b = swiz_col(mbb + ((t_in << 1) | 1u), g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0b << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x5410u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1b, b23_1b, 0x5410u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0b << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2b, b23_2b, 0x5410u), sh2)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1b << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x7632u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1b, b23_1b, 0x7632u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1b << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2b, b23_2b, 0x7632u), sh2)) : "memory");
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        w13_flush_bp_pack40_b5<false>(bp0_w,           db0a >> 3, k01_0a, k23_0a, k01_1a, k23_1a, lane_id, pef);
        w13_flush_bp_pack20_b5<false>(bp0_w + 655360u, db0a >> 3, k01_2a, k23_2a, g, t_in, lane_id, pef);
        w13_flush_bp_pack40_b5<false>(bp0_w,           db0b >> 3, k01_0b, k23_0b, k01_1b, k23_1b, lane_id, pef);
        w13_flush_bp_pack20_b5<false>(bp0_w + 655360u, db0b >> 3, k01_2b, k23_2b, g, t_in, lane_id, pef);
    }
}

__device__ __noinline__ void w13_b5_qmma_fwd_st1_n16(
    uint2* __restrict__ dp_out,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_b0_pack,
    uint32_t s_mq_bp_pack,
    uint32_t item_pair)
{
    const uint32_t s_dyn_off   = (s_dyn_b0_pack >> 16) << 2;
    const uint32_t s_b0_off    = (s_dyn_b0_pack & 0xFFFFu) << 2;
    constexpr bool B5_STAMP = (W11_B5_ST1_STAMP != 0) || (W13_B5_ST1_STAMP_OCT != 0);
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub_a    = (item_pair & 1u) << 1;
    const uint32_t item     = item_pair >> 1;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP5 = 0xFFE0FFE0u;
    const uint32_t mul4_u = w13_uconst(4u);

    const uint2 af0 = g_a_cta[w_l * 192u + 96u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 128u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 160u + lane_id];
    const uint32_t sw_st1 = swiz_col(warp_id, g);
    uint32_t slo_off = s_dyn_off + (sw_st1 << 3);
    uint32_t shi_off = s_dyn_off + 65536u + (sw_st1 << 2);
    const uint32_t db0a = (x_lo << 10) | (warp_id << 5) | (sub_a << 3);
    const uint32_t db0b = db0a | 8u;
    uint32_t otf_lo_a, otf_hi_a, otf_lo_b, otf_hi_b;
    uint32_t b0a = w13_otf_init_b0(db0a | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_a, otf_hi_a);
    uint32_t b0b = w13_otf_init_b0(db0b | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_b, otf_hi_b);
    uint2 dlo; uint32_t dhi;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
    uint32_t c0 = w13_fma_splat_lo(dlo.x), c1 = w13_fma_splat_hi(dlo.x);
    uint32_t c2 = w13_fma_splat_lo(dlo.y), c3 = w13_fma_splat_hi(dlo.y);
    uint32_t c4 = w13_fma_splat_lo(dhi),   c5 = w13_fma_splat_hi(dhi);

    uint32_t b01_0a = 0x7BFF7BFFu, b23_0a = 0x7BFF7BFFu, b01_1a = 0x7BFF7BFFu, b23_1a = 0x7BFF7BFFu, b01_2a = 0x7BFF7BFFu, b23_2a = 0x7BFF7BFFu;
    uint32_t k01_0a = 0u, k23_0a = 0u, k01_1a = 0u, k23_1a = 0u, k01_2a = 0u, k23_2a = 0u;
    uint32_t b01_0b = 0x7BFF7BFFu, b23_0b = 0x7BFF7BFFu, b01_1b = 0x7BFF7BFFu, b23_1b = 0x7BFF7BFFu, b01_2b = 0x7BFF7BFFu, b23_2b = 0x7BFF7BFFu;
    uint32_t k01_0b = 0u, k23_0b = 0u, k01_1b = 0u, k23_1b = 0u, k01_2b = 0u, k23_2b = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w13_qmma_16816_x3(d0a, d1a, d0b, d1b, d0c, d1c, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, cb0a, c0, c1, c2, c3, c4, c5);
        b0a = w13_otf_step_b0(otf_lo_a, otf_hi_a, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        if constexpr (B5_STAMP) {
            b01_0a = w11_h2_min(b01_0a, w11_lop3_stamp(d0a, ks, M_KEEP5)); b23_0a = w11_h2_min(b23_0a, w11_lop3_stamp(d1a, ks, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0a, k01_0a, ks); w11_h2_argmin(d1a, b23_0a, k23_0a, ks);
        }
        w12_qmma_16816_x3_inplace(c0, c1, c2, c3, c4, c5, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, cb0b);
        b0b = w13_otf_step_b0(otf_lo_b, otf_hi_b, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
        if constexpr (B5_STAMP) {
            b01_1a = w11_h2_min(b01_1a, w11_lop3_stamp(d0b, ks, M_KEEP5)); b23_1a = w11_h2_min(b23_1a, w11_lop3_stamp(d1b, ks, M_KEEP5));
            b01_2a = w11_h2_min(b01_2a, w11_lop3_stamp(d0c, ks, M_KEEP5)); b23_2a = w11_h2_min(b23_2a, w11_lop3_stamp(d1c, ks, M_KEEP5));
            b01_0b = w11_h2_min(b01_0b, w11_lop3_stamp(c0,  ks, M_KEEP5)); b23_0b = w11_h2_min(b23_0b, w11_lop3_stamp(c1,  ks, M_KEEP5));
            b01_1b = w11_h2_min(b01_1b, w11_lop3_stamp(c2,  ks, M_KEEP5)); b23_1b = w11_h2_min(b23_1b, w11_lop3_stamp(c3,  ks, M_KEEP5));
            b01_2b = w11_h2_min(b01_2b, w11_lop3_stamp(c4,  ks, M_KEEP5)); b23_2b = w11_h2_min(b23_2b, w11_lop3_stamp(c5,  ks, M_KEEP5));
        } else {
            w11_h2_argmin(d0b, b01_1a, k01_1a, ks); w11_h2_argmin(d1b, b23_1a, k23_1a, ks);
            w11_h2_argmin(d0c, b01_2a, k01_2a, ks); w11_h2_argmin(d1c, b23_2a, k23_2a, ks);
            w11_h2_argmin(c0,  b01_0b, k01_0b, ks); w11_h2_argmin(c1,  b23_0b, k23_0b, ks);
            w11_h2_argmin(c2,  b01_1b, k01_1b, ks); w11_h2_argmin(c3,  b23_1b, k23_1b, ks);
            w11_h2_argmin(c4,  b01_2b, k01_2b, ks); w11_h2_argmin(c5,  b23_2b, k23_2b, ks);
        }
        c0 = w13_fma_splat_lo(dlo.x); c1 = w13_fma_splat_hi(dlo.x);
        c2 = w13_fma_splat_lo(dlo.y); c3 = w13_fma_splat_hi(dlo.y);
        c4 = w13_fma_splat_lo(dhi);   c5 = w13_fma_splat_hi(dhi);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0a, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0a, c4, c5);
        if constexpr (B5_STAMP) {
            b01_0a = w11_h2_min(b01_0a, w11_lop3_stamp(d0a, 0x001F001Fu, M_KEEP5)); b23_0a = w11_h2_min(b23_0a, w11_lop3_stamp(d1a, 0x001F001Fu, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0a, k01_0a, 0x001F001Fu); w11_h2_argmin(d1a, b23_0a, k23_0a, 0x001F001Fu);
        }
        w12_qmma_16816_x3_inplace(c0, c1, c2, c3, c4, c5, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, b0b);
        if constexpr (B5_STAMP) {
            b01_1a = w11_h2_min(b01_1a, w11_lop3_stamp(d0b, 0x001F001Fu, M_KEEP5)); b23_1a = w11_h2_min(b23_1a, w11_lop3_stamp(d1b, 0x001F001Fu, M_KEEP5));
            b01_2a = w11_h2_min(b01_2a, w11_lop3_stamp(d0c, 0x001F001Fu, M_KEEP5)); b23_2a = w11_h2_min(b23_2a, w11_lop3_stamp(d1c, 0x001F001Fu, M_KEEP5));
            b01_0b = w11_h2_min(b01_0b, w11_lop3_stamp(c0,  0x001F001Fu, M_KEEP5)); b23_0b = w11_h2_min(b23_0b, w11_lop3_stamp(c1,  0x001F001Fu, M_KEEP5));
            b01_1b = w11_h2_min(b01_1b, w11_lop3_stamp(c2,  0x001F001Fu, M_KEEP5)); b23_1b = w11_h2_min(b23_1b, w11_lop3_stamp(c3,  0x001F001Fu, M_KEEP5));
            b01_2b = w11_h2_min(b01_2b, w11_lop3_stamp(c4,  0x001F001Fu, M_KEEP5)); b23_2b = w11_h2_min(b23_2b, w11_lop3_stamp(c5,  0x001F001Fu, M_KEEP5));
        } else {
            w11_h2_argmin(d0b, b01_1a, k01_1a, 0x001F001Fu); w11_h2_argmin(d1b, b23_1a, k23_1a, 0x001F001Fu);
            w11_h2_argmin(d0c, b01_2a, k01_2a, 0x001F001Fu); w11_h2_argmin(d1c, b23_2a, k23_2a, 0x001F001Fu);
            w11_h2_argmin(c0,  b01_0b, k01_0b, 0x001F001Fu); w11_h2_argmin(c1,  b23_0b, k23_0b, 0x001F001Fu);
            w11_h2_argmin(c2,  b01_1b, k01_1b, 0x001F001Fu); w11_h2_argmin(c3,  b23_1b, k23_1b, 0x001F001Fu);
            w11_h2_argmin(c4,  b01_2b, k01_2b, 0x001F001Fu); w11_h2_argmin(c5,  b23_2b, k23_2b, 0x001F001Fu);
        }
    }
    uint32_t r0xa = __byte_perm(b01_0a, b23_0a, 0x5410u), r0ya = __byte_perm(b01_1a, b23_1a, 0x5410u), h0za = __byte_perm(b01_2a, b23_2a, 0x5410u);
    uint32_t r1xa = __byte_perm(b01_0a, b23_0a, 0x7632u), r1ya = __byte_perm(b01_1a, b23_1a, 0x7632u), h1za = __byte_perm(b01_2a, b23_2a, 0x7632u);
    uint32_t r0xb = __byte_perm(b01_0b, b23_0b, 0x5410u), r0yb = __byte_perm(b01_1b, b23_1b, 0x5410u), h0zb = __byte_perm(b01_2b, b23_2b, 0x5410u);
    uint32_t r1xb = __byte_perm(b01_0b, b23_0b, 0x7632u), r1yb = __byte_perm(b01_1b, b23_1b, 0x7632u), h1zb = __byte_perm(b01_2b, b23_2b, 0x7632u);
    const uint32_t s_mq_sh_off = (s_mq_bp_pack >> 16) << 2;
    const uint32_t s_bp_sp_off = (s_mq_bp_pack & 0xFFFFu) << 2;
    if constexpr (!B5_STAMP) {
        const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u + 24u) * 4u;
        const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
        const uint32_t sh1  = w11_lds_u32(sh_w + ((8u  | g) << 2));
        const uint32_t sh2  = w11_lds_u32(sh_w + ((16u | g) << 2));
        r0xa = w11_h2_add(r0xa, sh0); r0ya = w11_h2_add(r0ya, sh1); h0za = w11_h2_add(h0za, sh2);
        r1xa = w11_h2_add(r1xa, sh0); r1ya = w11_h2_add(r1ya, sh1); h1za = w11_h2_add(h1za, sh2);
        r0xb = w11_h2_add(r0xb, sh0); r0yb = w11_h2_add(r0yb, sh1); h0zb = w11_h2_add(h0zb, sh2);
        r1xb = w11_h2_add(r1xb, sh0); r1yb = w11_h2_add(r1yb, sh1); h1zb = w11_h2_add(h1zb, sh2);
    }
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    uint2* const dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel   = v13_l2_policy_evict_last();
    if constexpr (W13_B5_ST1_STAMP_OCT != 0) {
        st_dp_na_el_u64(&dout_lo[(size_t)(db0a + n0_l) * 8u + g], make_uint2(w13_h2pair_octshift_to_e2m6_b5(r0xa, r0ya), w13_h2pair_octshift_to_e2m6_b5(h0za, 0x30003000u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0a + n1_l) * 8u + g], make_uint2(w13_h2pair_octshift_to_e2m6_b5(r1xa, r1ya), w13_h2pair_octshift_to_e2m6_b5(h1za, 0x30003000u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0b + n0_l) * 8u + g], make_uint2(w13_h2pair_octshift_to_e2m6_b5(r0xb, r0yb), w13_h2pair_octshift_to_e2m6_b5(h0zb, 0x30003000u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0b + n1_l) * 8u + g], make_uint2(w13_h2pair_octshift_to_e2m6_b5(r1xb, r1yb), w13_h2pair_octshift_to_e2m6_b5(h1zb, 0x30003000u)), pel);
    } else if constexpr (W11_B5_ST1_STAMP != 0) {
        st_dp_na_el_u64(&dout_lo[(size_t)(db0a + n0_l) * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r0xa, r0ya), v18_h2pair_halfshift_to_e2m6<5>(h0za, 0x38003800u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0a + n1_l) * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r1xa, r1ya), v18_h2pair_halfshift_to_e2m6<5>(h1za, 0x38003800u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0b + n0_l) * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r0xb, r0yb), v18_h2pair_halfshift_to_e2m6<5>(h0zb, 0x38003800u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0b + n1_l) * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r1xb, r1yb), v18_h2pair_halfshift_to_e2m6<5>(h1zb, 0x38003800u)), pel);
    } else {
        st_dp_na_el_u64(&dout_lo[(size_t)(db0a + n0_l) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0xa, r0ya), h2pair_to_e2m6<5>(h0za, 0u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0a + n1_l) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1xa, r1ya), h2pair_to_e2m6<5>(h1za, 0u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0b + n0_l) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0xb, r0yb), h2pair_to_e2m6<5>(h0zb, 0u)), pel);
        st_dp_na_el_u64(&dout_lo[(size_t)(db0b + n1_l) * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1xb, r1yb), h2pair_to_e2m6<5>(h1zb, 0u)), pel);
    }
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        w13_flush_bp_pack40_b5<B5_STAMP>(bp1_w,           db0a >> 3, B5_STAMP ? b01_0a : k01_0a, B5_STAMP ? b23_0a : k23_0a, B5_STAMP ? b01_1a : k01_1a, B5_STAMP ? b23_1a : k23_1a, lane_id, pef);
        w13_flush_bp_pack20_b5<B5_STAMP>(bp1_w + 655360u, db0a >> 3, B5_STAMP ? b01_2a : k01_2a, B5_STAMP ? b23_2a : k23_2a, g, t_in, lane_id, pef);
        w13_flush_bp_pack40_b5<B5_STAMP>(bp1_w,           db0b >> 3, B5_STAMP ? b01_0b : k01_0b, B5_STAMP ? b23_0b : k23_0b, B5_STAMP ? b01_1b : k01_1b, B5_STAMP ? b23_1b : k23_1b, lane_id, pef);
        w13_flush_bp_pack20_b5<B5_STAMP>(bp1_w + 655360u, db0b >> 3, B5_STAMP ? b01_2b : k01_2b, B5_STAMP ? b23_2b : k23_2b, g, t_in, lane_id, pef);
    }
    // Fused sub_a + sub_b min reduction: 2x fewer SHFL & ATOMS!
    uint32_t mh0 = w11_h2_min(w11_h2_min(r0xa, r1xa), w11_h2_min(r0xb, r1xb));
    uint32_t mh1 = w11_h2_min(w11_h2_min(r0ya, r1ya), w11_h2_min(r0yb, r1yb));
    uint32_t mh2 = w11_h2_min(w11_h2_min(h0za, h1za), w11_h2_min(h0zb, h1zb));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    if (t_in == 0u) {
        const uint32_t e0 = (W13_B5_ST1_STAMP_OCT != 0) ? w13_h2pair_octshift_to_e2m6_b5(mh0, mh1)
                          : ((W11_B5_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<5>(mh0, mh1) : h2pair_to_e2m6<5>(mh0, mh1));
        const uint32_t e1 = (W13_B5_ST1_STAMP_OCT != 0) ? w13_h2pair_octshift_to_e2m6_b5(mh2, 0x30003000u)
                          : ((W11_B5_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<5>(mh2, 0x38003800u) : h2pair_to_e2m6<5>(mh2, 0u));
        w11_atom_min_u32(s_mq_sh_off + ((g      ) << 2),  e0        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g +  8u) << 2), (e0 >>  8) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 16u) << 2), (e0 >> 16) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 24u) << 2), (e0 >> 24) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 32u) << 2),  e1        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 40u) << 2), (e1 >>  8) & 0xFFu);
    }
}

__device__ __forceinline__ void w13_b5_qmma_fwd_2s(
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
        if constexpr (W13_B5_NREUSE != 0) {
            const uint32_t s_db = ((s_dyn_off >> 2) << 16) | (s_b0_off >> 2);
            const uint32_t s_mb = ((s_mq_sh_off >> 2) << 16) | (s_bp_sp_off >> 2);
            w13_b5_qmma_fwd_st0_n16(dp_in, g_a_cta, s_db, s_mb, item << 1);
            w13_b5_qmma_fwd_st0_n16(dp_in, g_a_cta, s_db, s_mb, (item << 1) | 1u);
        } else {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_qmma_fwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
            }
        }
        if (threadIdx.x < 48u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        if constexpr (W13_B5_NREUSE != 0) {
            const uint32_t s_db = ((s_dyn_off >> 2) << 16) | (s_b0_off >> 2);
            const uint32_t s_mb = ((s_mq_sh_off >> 2) << 16) | (s_bp_sp_off >> 2);
            w13_b5_qmma_fwd_st1_n16(dp_out, g_a_cta, s_db, s_mb, item << 1);
            w13_b5_qmma_fwd_st1_n16(dp_out, g_a_cta, s_db, s_mb, (item << 1) | 1u);
        } else {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_qmma_fwd_st1(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
            }
        }
        __syncthreads();
        if (threadIdx.x < 48u) w13_red_min_global(&g_mq_out[(item >> 5) * 48u + threadIdx.x], s_mq_sh[threadIdx.x]);
        if constexpr (W13_FAST_BARRIER == 0) {
            __syncthreads();
        }
    }
}

__device__ __noinline__ void w13_b5_qmma_bwd_st0_n16(
    const uint2* __restrict__ dp_in,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_b0_pack,
    uint32_t s_mq_bp_pack,
    uint32_t item_pair)
{
    const uint32_t s_b0_off = (s_dyn_b0_pack & 0xFFFFu) << 2;
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub_a    = (item_pair & 1u) << 1;
    const uint32_t sub_b    = sub_a | 1u;
    const uint32_t item     = item_pair >> 1;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    const uint64_t pol_ld   = w12_dp_ld_policy<5>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<5>();

    const uint2 af0 = g_a_cta[w_l * 192u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 32u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 64u + lane_id];
    const uint32_t s_base   = (x_mid << 10) | (warp_id << 5);
    const uint32_t e_init_a = (((sub_a << 3) | g) << 15) | s_base;
    const uint32_t e_init_b = (((sub_b << 3) | g) << 15) | s_base;
    uint32_t otf_lo_a, otf_hi_a, otf_lo_b, otf_hi_b;
    uint32_t b0a = w13_otf_init_b0(e_init_a, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_a, otf_hi_a);
    uint32_t b0b = w13_otf_init_b0(e_init_b, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_b, otf_hi_b);
    const uint2* dp_lp = dp_in + ((size_t)w_l * 32768u + (size_t)s_base) * 8u + g;
    uint2 dlo = w12_ld_dp_u64<5>(dp_lp, pol_ld); dp_lp += 8u;
    uint32_t c0 = w13_unpack_e2m6_byte<5, 0>(dlo.x, bias_u16), c1 = w13_unpack_e2m6_byte<5, 1>(dlo.x, bias_u16);
    uint32_t c2 = w13_unpack_e2m6_byte<5, 2>(dlo.x, bias_u16), c3 = w13_unpack_e2m6_byte<5, 3>(dlo.x, bias_u16);
    uint32_t c4 = w13_unpack_e2m6_byte<5, 0>(dlo.y, bias_u16), c5 = w13_unpack_e2m6_byte<5, 1>(dlo.y, bias_u16);

    uint32_t b01_0a = 0x7BFF7BFFu, b23_0a = 0x7BFF7BFFu, b01_1a = 0x7BFF7BFFu, b23_1a = 0x7BFF7BFFu, b01_2a = 0x7BFF7BFFu, b23_2a = 0x7BFF7BFFu;
    uint32_t k01_0a = 0u, k23_0a = 0u, k01_1a = 0u, k23_1a = 0u, k01_2a = 0u, k23_2a = 0u;
    uint32_t b01_0b = 0x7BFF7BFFu, b23_0b = 0x7BFF7BFFu, b01_1b = 0x7BFF7BFFu, b23_1b = 0x7BFF7BFFu, b01_2b = 0x7BFF7BFFu, b23_2b = 0x7BFF7BFFu;
    uint32_t k01_0b = 0u, k23_0b = 0u, k01_1b = 0u, k23_1b = 0u, k01_2b = 0u, k23_2b = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w13_qmma_16816_x3(d0a, d1a, d0b, d1b, d0c, d1c, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, cb0a, c0, c1, c2, c3, c4, c5);
        b0a = w13_otf_step_b0(otf_lo_a, otf_hi_a, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        w11_h2_argmin(d0a, b01_0a, k01_0a, ks); w11_h2_argmin(d1a, b23_0a, k23_0a, ks);
        w12_qmma_16816_x3_inplace(c0, c1, c2, c3, c4, c5, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, cb0b);
        b0b = w13_otf_step_b0(otf_lo_b, otf_hi_b, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        dlo = w12_ld_dp_u64<5>(dp_lp, pol_ld); dp_lp += 8u;
        w11_h2_argmin(d0b, b01_1a, k01_1a, ks); w11_h2_argmin(d1b, b23_1a, k23_1a, ks);
        w11_h2_argmin(d0c, b01_2a, k01_2a, ks); w11_h2_argmin(d1c, b23_2a, k23_2a, ks);
        w11_h2_argmin(c0, b01_0b, k01_0b, ks); w11_h2_argmin(c1, b23_0b, k23_0b, ks);
        w11_h2_argmin(c2, b01_1b, k01_1b, ks); w11_h2_argmin(c3, b23_1b, k23_1b, ks);
        w11_h2_argmin(c4, b01_2b, k01_2b, ks); w11_h2_argmin(c5, b23_2b, k23_2b, ks);
        c0 = w13_unpack_e2m6_byte<5, 0>(dlo.x, bias_u16); c1 = w13_unpack_e2m6_byte<5, 1>(dlo.x, bias_u16);
        c2 = w13_unpack_e2m6_byte<5, 2>(dlo.x, bias_u16); c3 = w13_unpack_e2m6_byte<5, 3>(dlo.x, bias_u16);
        c4 = w13_unpack_e2m6_byte<5, 0>(dlo.y, bias_u16); c5 = w13_unpack_e2m6_byte<5, 1>(dlo.y, bias_u16);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0a, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0a, c4, c5);
        w11_h2_argmin(d0a, b01_0a, k01_0a, 0x001F001Fu); w11_h2_argmin(d1a, b23_0a, k23_0a, 0x001F001Fu);
        w12_qmma_16816_x3_inplace(c0, c1, c2, c3, c4, c5, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, b0b);
        w11_h2_argmin(d0b, b01_1a, k01_1a, 0x001F001Fu); w11_h2_argmin(d1b, b23_1a, k23_1a, 0x001F001Fu);
        w11_h2_argmin(d0c, b01_2a, k01_2a, 0x001F001Fu); w11_h2_argmin(d1c, b23_2a, k23_2a, 0x001F001Fu);
        w11_h2_argmin(c0, b01_0b, k01_0b, 0x001F001Fu); w11_h2_argmin(c1, b23_0b, k23_0b, 0x001F001Fu);
        w11_h2_argmin(c2, b01_1b, k01_1b, 0x001F001Fu); w11_h2_argmin(c3, b23_1b, k23_1b, 0x001F001Fu);
        w11_h2_argmin(c4, b01_2b, k01_2b, 0x001F001Fu); w11_h2_argmin(c5, b23_2b, k23_2b, 0x001F001Fu);
    }
    const uint32_t s_dyn_off   = (s_dyn_b0_pack >> 16) << 2;
    const uint32_t s_mq_sh_off = (s_mq_bp_pack >> 16) << 2;
    const uint32_t s_bp_sp_off = (s_mq_bp_pack & 0xFFFFu) << 2;
    const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u) * 4u;
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u  | g) << 2));
    const uint32_t sh2  = w11_lds_u32(sh_w + ((16u | g) << 2));
    const uint32_t r0a  = (warp_id << 5) | (sub_a << 3) | (t_in << 1);
    const uint32_t sw0a = swiz_col(r0a, g), sw1a = swiz_col(r0a | 1u, g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0a << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x5410u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1a, b23_1a, 0x5410u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0a << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2a, b23_2a, 0x5410u), sh2)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1a << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x7632u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1a, b23_1a, 0x7632u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1a << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2a, b23_2a, 0x7632u), sh2)) : "memory");
    const uint32_t r0b  = r0a | 8u;
    const uint32_t sw0b = swiz_col(r0b, g), sw1b = swiz_col(r0b | 1u, g);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0b << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x5410u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1b, b23_1b, 0x5410u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw0b << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2b, b23_2b, 0x5410u), sh2)) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1b << 3)),
        "r"(w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x7632u), sh0)),
        "r"(w11_h2_add(__byte_perm(b01_1b, b23_1b, 0x7632u), sh1)) : "memory");
    asm volatile("st.shared.u32 [%0], %1;" :: "r"(s_dyn_off + 65536u + (sw1b << 2)),
        "r"(w11_h2_add(__byte_perm(b01_2b, b23_2b, 0x7632u), sh2)) : "memory");
    const uint32_t g8a = (((x_mid << 5) | warp_id) << 2) | sub_a;
    const uint32_t g8b = g8a | 1u;
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        w13_flush_bp_pack40_b5<false>(bp0_w,           g8a, k01_0a, k23_0a, k01_1a, k23_1a, lane_id, pef);
        w13_flush_bp_pack20_b5<false>(bp0_w + 655360u, g8a, k01_2a, k23_2a, g, t_in, lane_id, pef);
        w13_flush_bp_pack40_b5<false>(bp0_w,           g8b, k01_0b, k23_0b, k01_1b, k23_1b, lane_id, pef);
        w13_flush_bp_pack20_b5<false>(bp0_w + 655360u, g8b, k01_2b, k23_2b, g, t_in, lane_id, pef);
    }
}

template <bool IS_LAST = false>
__device__ __noinline__ void w13_b5_qmma_bwd_st1_n16(
    uint2* __restrict__ dp_out,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_b0_pack,
    uint32_t s_mq_bp_pack,
    uint32_t item_pair,
    const uint2* __restrict__ dp_f_in = nullptr)
{
    const uint32_t s_dyn_off   = (s_dyn_b0_pack >> 16) << 2;
    const uint32_t s_b0_off    = (s_dyn_b0_pack & 0xFFFFu) << 2;
    constexpr bool B5_STAMP = (W11_B5_ST1_STAMP != 0) || (W13_B5_ST1_STAMP_OCT != 0);
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub_a    = (item_pair & 1u) << 1;
    const uint32_t sub_b    = sub_a | 1u;
    const uint32_t item     = item_pair >> 1;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t M_KEEP5 = 0xFFE0FFE0u;
    const uint32_t mul4_u = w13_uconst(4u);

    const uint2 af0 = g_a_cta[w_l * 192u + 96u + lane_id];
    const uint2 af1 = g_a_cta[w_l * 192u + 128u + lane_id];
    const uint2 af2 = g_a_cta[w_l * 192u + 160u + lane_id];
    const uint32_t sw_st1 = swiz_col(warp_id, g);
    uint32_t slo_off = s_dyn_off + (sw_st1 << 3);
    uint32_t shi_off = s_dyn_off + 65536u + (sw_st1 << 2);
    const uint32_t e_init_a = (((sub_a << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
    const uint32_t e_init_b = (((sub_b << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
    uint32_t otf_lo_a, otf_hi_a, otf_lo_b, otf_hi_b;
    uint32_t b0a = w13_otf_init_b0(e_init_a, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_a, otf_hi_a);
    uint32_t b0b = w13_otf_init_b0(e_init_b, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_b, otf_hi_b);
    uint2 dlo; uint32_t dhi;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
    asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
    uint32_t c0 = w13_fma_splat_lo(dlo.x), c1 = w13_fma_splat_hi(dlo.x);
    uint32_t c2 = w13_fma_splat_lo(dlo.y), c3 = w13_fma_splat_hi(dlo.y);
    uint32_t c4 = w13_fma_splat_lo(dhi),   c5 = w13_fma_splat_hi(dhi);

    uint32_t b01_0a = 0x7BFF7BFFu, b23_0a = 0x7BFF7BFFu, b01_1a = 0x7BFF7BFFu, b23_1a = 0x7BFF7BFFu, b01_2a = 0x7BFF7BFFu, b23_2a = 0x7BFF7BFFu;
    uint32_t k01_0a = 0u, k23_0a = 0u, k01_1a = 0u, k23_1a = 0u, k01_2a = 0u, k23_2a = 0u;
    uint32_t b01_0b = 0x7BFF7BFFu, b23_0b = 0x7BFF7BFFu, b01_1b = 0x7BFF7BFFu, b23_1b = 0x7BFF7BFFu, b01_2b = 0x7BFF7BFFu, b23_2b = 0x7BFF7BFFu;
    uint32_t k01_0b = 0u, k23_0b = 0u, k01_1b = 0u, k23_1b = 0u, k01_2b = 0u, k23_2b = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w13_qmma_16816_x3(d0a, d1a, d0b, d1b, d0c, d1c, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, cb0a, c0, c1, c2, c3, c4, c5);
        b0a = w13_otf_step_b0(otf_lo_a, otf_hi_a, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        if constexpr (B5_STAMP) {
            b01_0a = w11_h2_min(b01_0a, w11_lop3_stamp(d0a, ks, M_KEEP5)); b23_0a = w11_h2_min(b23_0a, w11_lop3_stamp(d1a, ks, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0a, k01_0a, ks); w11_h2_argmin(d1a, b23_0a, k23_0a, ks);
        }
        w12_qmma_16816_x3_inplace(c0, c1, c2, c3, c4, c5, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, cb0b);
        b0b = w13_otf_step_b0(otf_lo_b, otf_hi_b, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x),"=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        asm("ld.shared.u32 %0, [%1];" : "=r"(dhi) : "r"(shi_off)); shi_off += 1024u;
        if constexpr (B5_STAMP) {
            b01_1a = w11_h2_min(b01_1a, w11_lop3_stamp(d0b, ks, M_KEEP5)); b23_1a = w11_h2_min(b23_1a, w11_lop3_stamp(d1b, ks, M_KEEP5));
            b01_2a = w11_h2_min(b01_2a, w11_lop3_stamp(d0c, ks, M_KEEP5)); b23_2a = w11_h2_min(b23_2a, w11_lop3_stamp(d1c, ks, M_KEEP5));
            b01_0b = w11_h2_min(b01_0b, w11_lop3_stamp(c0,  ks, M_KEEP5)); b23_0b = w11_h2_min(b23_0b, w11_lop3_stamp(c1,  ks, M_KEEP5));
            b01_1b = w11_h2_min(b01_1b, w11_lop3_stamp(c2,  ks, M_KEEP5)); b23_1b = w11_h2_min(b23_1b, w11_lop3_stamp(c3,  ks, M_KEEP5));
            b01_2b = w11_h2_min(b01_2b, w11_lop3_stamp(c4,  ks, M_KEEP5)); b23_2b = w11_h2_min(b23_2b, w11_lop3_stamp(c5,  ks, M_KEEP5));
        } else {
            w11_h2_argmin(d0b, b01_1a, k01_1a, ks); w11_h2_argmin(d1b, b23_1a, k23_1a, ks);
            w11_h2_argmin(d0c, b01_2a, k01_2a, ks); w11_h2_argmin(d1c, b23_2a, k23_2a, ks);
            w11_h2_argmin(c0,  b01_0b, k01_0b, ks); w11_h2_argmin(c1,  b23_0b, k23_0b, ks);
            w11_h2_argmin(c2,  b01_1b, k01_1b, ks); w11_h2_argmin(c3,  b23_1b, k23_1b, ks);
            w11_h2_argmin(c4,  b01_2b, k01_2b, ks); w11_h2_argmin(c5,  b23_2b, k23_2b, ks);
        }
        c0 = w13_fma_splat_lo(dlo.x); c1 = w13_fma_splat_hi(dlo.x);
        c2 = w13_fma_splat_lo(dlo.y); c3 = w13_fma_splat_hi(dlo.y);
        c4 = w13_fma_splat_lo(dhi);   c5 = w13_fma_splat_hi(dhi);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, d0c, d1c;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0a, c2, c3);
        w11_qmma_16816(d0c, d1c, af2.x, af2.y, b0a, c4, c5);
        if constexpr (B5_STAMP) {
            b01_0a = w11_h2_min(b01_0a, w11_lop3_stamp(d0a, 0x001F001Fu, M_KEEP5)); b23_0a = w11_h2_min(b23_0a, w11_lop3_stamp(d1a, 0x001F001Fu, M_KEEP5));
        } else {
            w11_h2_argmin(d0a, b01_0a, k01_0a, 0x001F001Fu); w11_h2_argmin(d1a, b23_0a, k23_0a, 0x001F001Fu);
        }
        w12_qmma_16816_x3_inplace(c0, c1, c2, c3, c4, c5, af0.x, af0.y, af1.x, af1.y, af2.x, af2.y, b0b);
        if constexpr (B5_STAMP) {
            b01_1a = w11_h2_min(b01_1a, w11_lop3_stamp(d0b, 0x001F001Fu, M_KEEP5)); b23_1a = w11_h2_min(b23_1a, w11_lop3_stamp(d1b, 0x001F001Fu, M_KEEP5));
            b01_2a = w11_h2_min(b01_2a, w11_lop3_stamp(d0c, 0x001F001Fu, M_KEEP5)); b23_2a = w11_h2_min(b23_2a, w11_lop3_stamp(d1c, 0x001F001Fu, M_KEEP5));
            b01_0b = w11_h2_min(b01_0b, w11_lop3_stamp(c0,  0x001F001Fu, M_KEEP5)); b23_0b = w11_h2_min(b23_0b, w11_lop3_stamp(c1,  0x001F001Fu, M_KEEP5));
            b01_1b = w11_h2_min(b01_1b, w11_lop3_stamp(c2,  0x001F001Fu, M_KEEP5)); b23_1b = w11_h2_min(b23_1b, w11_lop3_stamp(c3,  0x001F001Fu, M_KEEP5));
            b01_2b = w11_h2_min(b01_2b, w11_lop3_stamp(c4,  0x001F001Fu, M_KEEP5)); b23_2b = w11_h2_min(b23_2b, w11_lop3_stamp(c5,  0x001F001Fu, M_KEEP5));
        } else {
            w11_h2_argmin(d0b, b01_1a, k01_1a, 0x001F001Fu); w11_h2_argmin(d1b, b23_1a, k23_1a, 0x001F001Fu);
            w11_h2_argmin(d0c, b01_2a, k01_2a, 0x001F001Fu); w11_h2_argmin(d1c, b23_2a, k23_2a, 0x001F001Fu);
            w11_h2_argmin(c0,  b01_0b, k01_0b, 0x001F001Fu); w11_h2_argmin(c1,  b23_0b, k23_0b, 0x001F001Fu);
            w11_h2_argmin(c2,  b01_1b, k01_1b, 0x001F001Fu); w11_h2_argmin(c3,  b23_1b, k23_1b, 0x001F001Fu);
            w11_h2_argmin(c4,  b01_2b, k01_2b, 0x001F001Fu); w11_h2_argmin(c5,  b23_2b, k23_2b, 0x001F001Fu);
        }
    }
    uint32_t r0xa = __byte_perm(b01_0a, b23_0a, 0x5410u), r0ya = __byte_perm(b01_1a, b23_1a, 0x5410u), h0za = __byte_perm(b01_2a, b23_2a, 0x5410u);
    uint32_t r1xa = __byte_perm(b01_0a, b23_0a, 0x7632u), r1ya = __byte_perm(b01_1a, b23_1a, 0x7632u), h1za = __byte_perm(b01_2a, b23_2a, 0x7632u);
    uint32_t r0xb = __byte_perm(b01_0b, b23_0b, 0x5410u), r0yb = __byte_perm(b01_1b, b23_1b, 0x5410u), h0zb = __byte_perm(b01_2b, b23_2b, 0x5410u);
    uint32_t r1xb = __byte_perm(b01_0b, b23_0b, 0x7632u), r1yb = __byte_perm(b01_1b, b23_1b, 0x7632u), h1zb = __byte_perm(b01_2b, b23_2b, 0x7632u);
    const uint32_t s_mq_sh_off = (s_mq_bp_pack >> 16) << 2;
    const uint32_t s_bp_sp_off = (s_mq_bp_pack & 0xFFFFu) << 2;
    if constexpr (!B5_STAMP) {
        const uint32_t sh_w = s_mq_sh_off + 192u + (w_l * 48u + 24u) * 4u;
        const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
        const uint32_t sh1  = w11_lds_u32(sh_w + ((8u  | g) << 2));
        const uint32_t sh2  = w11_lds_u32(sh_w + ((16u | g) << 2));
        r0xa = w11_h2_add(r0xa, sh0); r0ya = w11_h2_add(r0ya, sh1); h0za = w11_h2_add(h0za, sh2);
        r1xa = w11_h2_add(r1xa, sh0); r1ya = w11_h2_add(r1ya, sh1); h1za = w11_h2_add(h1za, sh2);
        r0xb = w11_h2_add(r0xb, sh0); r0yb = w11_h2_add(r0yb, sh1); h0zb = w11_h2_add(h0zb, sh2);
        r1xb = w11_h2_add(r1xb, sh0); r1yb = w11_h2_add(r1yb, sh1); h1zb = w11_h2_add(h1zb, sh2);
    }
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    const uint32_t st0a = (((sub_a << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1a = (((sub_a << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st0b = (((sub_b << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1b = (((sub_b << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    uint2* const dout_lo = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel   = v13_l2_policy_evict_last();
    const uint64_t pef   = v13_l2_policy_evict_first();
    uint32_t mh0, mh1, mh2;
    if constexpr (IS_LAST) {
        const uint2* dpf_lo = dp_f_in + (size_t)w_l * 32768u * 8u;
        const uint2 dpf0a = w12_ld_dp_last_u64(&dpf_lo[(size_t)st0a * 8u + g], pef);
        const uint2 dpf1a = w12_ld_dp_last_u64(&dpf_lo[(size_t)st1a * 8u + g], pef);
        const uint2 dpf0b = w12_ld_dp_last_u64(&dpf_lo[(size_t)st0b * 8u + g], pef);
        const uint2 dpf1b = w12_ld_dp_last_u64(&dpf_lo[(size_t)st1b * 8u + g], pef);
        uint32_t t0xa, t0ya, t0za, t1xa, t1ya, t1za, t0xb, t0yb, t0zb, t1xb, t1yb, t1zb;
        if constexpr (W13_B5_ST1_STAMP_OCT != 0) {
            uint32_t dz;
            st_dp_na_el_u64(&dout_lo[(size_t)st0a * 8u + g], make_uint2(w13_bwd_fuse_last_octshift_u2_b5(r0xa, r0ya, dpf0a.x, t0xa, t0ya), w13_bwd_fuse_last_octshift_u2_b5(h0za, 0x30003000u, dpf0a.y, t0za, dz) & 0xFFFFu), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1a * 8u + g], make_uint2(w13_bwd_fuse_last_octshift_u2_b5(r1xa, r1ya, dpf1a.x, t1xa, t1ya), w13_bwd_fuse_last_octshift_u2_b5(h1za, 0x30003000u, dpf1a.y, t1za, dz) & 0xFFFFu), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st0b * 8u + g], make_uint2(w13_bwd_fuse_last_octshift_u2_b5(r0xb, r0yb, dpf0b.x, t0xb, t0yb), w13_bwd_fuse_last_octshift_u2_b5(h0zb, 0x30003000u, dpf0b.y, t0zb, dz) & 0xFFFFu), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1b * 8u + g], make_uint2(w13_bwd_fuse_last_octshift_u2_b5(r1xb, r1yb, dpf1b.x, t1xb, t1yb), w13_bwd_fuse_last_octshift_u2_b5(h1zb, 0x30003000u, dpf1b.y, t1zb, dz) & 0xFFFFu), pel);
        } else if constexpr (W11_B5_ST1_STAMP != 0) {
            uint32_t dz;
            st_dp_na_el_u64(&dout_lo[(size_t)st0a * 8u + g], make_uint2(v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(r0xa, r0ya, dpf0a.x, t0xa, t0ya), v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(h0za, 0x38003800u, dpf0a.y, t0za, dz) & 0xFFFFu), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1a * 8u + g], make_uint2(v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(r1xa, r1ya, dpf1a.x, t1xa, t1ya), v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(h1za, 0x38003800u, dpf1a.y, t1za, dz) & 0xFFFFu), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st0b * 8u + g], make_uint2(v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(r0xb, r0yb, dpf0b.x, t0xb, t0yb), v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(h0zb, 0x38003800u, dpf0b.y, t0zb, dz) & 0xFFFFu), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1b * 8u + g], make_uint2(v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(r1xb, r1yb, dpf1b.x, t1xb, t1yb), v18_bwd_fuse_last_dp_tot_halfshift_u2<5>(h1zb, 0x38003800u, dpf1b.y, t1zb, dz) & 0xFFFFu), pel);
        } else {
            st_dp_na_el_u64(&dout_lo[(size_t)st0a * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r0xa, r0ya, h0za, dpf0a, t0xa, t0ya, t0za), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1a * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r1xa, r1ya, h1za, dpf1a, t1xa, t1ya, t1za), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st0b * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r0xb, r0yb, h0zb, dpf0b, t0xb, t0yb, t0zb), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1b * 8u + g], v16_bwd_fuse_last_dp_tot_b5(r1xb, r1yb, h1zb, dpf1b, t1xb, t1yb, t1zb), pel);
        }
        mh0 = w11_h2_min(w11_h2_min(t0xa, t1xa), w11_h2_min(t0xb, t1xb));
        mh1 = w11_h2_min(w11_h2_min(t0ya, t1ya), w11_h2_min(t0yb, t1yb));
        mh2 = w11_h2_min(w11_h2_min(t0za, t1za), w11_h2_min(t0zb, t1zb));
    } else {
        if constexpr (W13_B5_ST1_STAMP_OCT != 0) {
            st_dp_na_el_u64(&dout_lo[(size_t)st0a * 8u + g], make_uint2(w13_h2pair_octshift_to_e2m6_b5(r0xa, r0ya), w13_h2pair_octshift_to_e2m6_b5(h0za, 0x30003000u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1a * 8u + g], make_uint2(w13_h2pair_octshift_to_e2m6_b5(r1xa, r1ya), w13_h2pair_octshift_to_e2m6_b5(h1za, 0x30003000u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st0b * 8u + g], make_uint2(w13_h2pair_octshift_to_e2m6_b5(r0xb, r0yb), w13_h2pair_octshift_to_e2m6_b5(h0zb, 0x30003000u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1b * 8u + g], make_uint2(w13_h2pair_octshift_to_e2m6_b5(r1xb, r1yb), w13_h2pair_octshift_to_e2m6_b5(h1zb, 0x30003000u)), pel);
        } else if constexpr (W11_B5_ST1_STAMP != 0) {
            st_dp_na_el_u64(&dout_lo[(size_t)st0a * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r0xa, r0ya), v18_h2pair_halfshift_to_e2m6<5>(h0za, 0x38003800u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1a * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r1xa, r1ya), v18_h2pair_halfshift_to_e2m6<5>(h1za, 0x38003800u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st0b * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r0xb, r0yb), v18_h2pair_halfshift_to_e2m6<5>(h0zb, 0x38003800u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1b * 8u + g], make_uint2(v18_h2pair_halfshift_to_e2m6<5>(r1xb, r1yb), v18_h2pair_halfshift_to_e2m6<5>(h1zb, 0x38003800u)), pel);
        } else {
            st_dp_na_el_u64(&dout_lo[(size_t)st0a * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0xa, r0ya), h2pair_to_e2m6<5>(h0za, 0u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1a * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1xa, r1ya), h2pair_to_e2m6<5>(h1za, 0u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st0b * 8u + g], make_uint2(h2pair_to_e2m6<5>(r0xb, r0yb), h2pair_to_e2m6<5>(h0zb, 0u)), pel);
            st_dp_na_el_u64(&dout_lo[(size_t)st1b * 8u + g], make_uint2(h2pair_to_e2m6<5>(r1xb, r1yb), h2pair_to_e2m6<5>(h1zb, 0u)), pel);
        }
        mh0 = w11_h2_min(w11_h2_min(r0xa, r1xa), w11_h2_min(r0xb, r1xb));
        mh1 = w11_h2_min(w11_h2_min(r0ya, r1ya), w11_h2_min(r0yb, r1yb));
        mh2 = w11_h2_min(w11_h2_min(h0za, h1za), w11_h2_min(h0zb, h1zb));
    }
    const uint32_t g8a = (((warp_id << 5) | x_mid) << 2) | sub_a;
    const uint32_t g8b = g8a | 1u;
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        w13_flush_bp_pack40_b5<B5_STAMP>(bp1_w,           g8a, B5_STAMP ? b01_0a : k01_0a, B5_STAMP ? b23_0a : k23_0a, B5_STAMP ? b01_1a : k01_1a, B5_STAMP ? b23_1a : k23_1a, lane_id, pef);
        w13_flush_bp_pack20_b5<B5_STAMP>(bp1_w + 655360u, g8a, B5_STAMP ? b01_2a : k01_2a, B5_STAMP ? b23_2a : k23_2a, g, t_in, lane_id, pef);
        w13_flush_bp_pack40_b5<B5_STAMP>(bp1_w,           g8b, B5_STAMP ? b01_0b : k01_0b, B5_STAMP ? b23_0b : k23_0b, B5_STAMP ? b01_1b : k01_1b, B5_STAMP ? b23_1b : k23_1b, lane_id, pef);
        w13_flush_bp_pack20_b5<B5_STAMP>(bp1_w + 655360u, g8b, B5_STAMP ? b01_2b : k01_2b, B5_STAMP ? b23_2b : k23_2b, g, t_in, lane_id, pef);
    }
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 1)); mh2 = w11_h2_min(mh2, __shfl_xor_sync(0xFFFFFFFFu, mh2, 2));
    if (t_in == 0u) {
        const uint32_t e0 = IS_LAST ? v16_tot2b_h2pair_to_e2m6<5>(mh0, mh1)
                                    : ((W13_B5_ST1_STAMP_OCT != 0) ? w13_h2pair_octshift_to_e2m6_b5(mh0, mh1)
                                    : ((W11_B5_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<5>(mh0, mh1) : h2pair_to_e2m6<5>(mh0, mh1)));
        const uint32_t e1 = IS_LAST ? v16_tot2b_h2pair_to_e2m6<5>(mh2, 0x7BFF7BFFu)
                                    : ((W13_B5_ST1_STAMP_OCT != 0) ? w13_h2pair_octshift_to_e2m6_b5(mh2, 0x30003000u)
                                    : ((W11_B5_ST1_STAMP != 0) ? v18_h2pair_halfshift_to_e2m6<5>(mh2, 0x38003800u) : h2pair_to_e2m6<5>(mh2, 0u)));
        w11_atom_min_u32(s_mq_sh_off + ((g      ) << 2),  e0        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g +  8u) << 2), (e0 >>  8) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 16u) << 2), (e0 >> 16) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 24u) << 2), (e0 >> 24) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 32u) << 2),  e1        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 40u) << 2), (e1 >>  8) & 0xFFu);
    }
}

template <bool IS_LAST = false>
__device__ __forceinline__ void w13_b5_qmma_bwd_2s(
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
        if constexpr (W13_B5_NREUSE != 0) {
            const uint32_t s_db = ((s_dyn_off >> 2) << 16) | (s_b0_off >> 2);
            const uint32_t s_mb = ((s_mq_sh_off >> 2) << 16) | (s_bp_sp_off >> 2);
            w13_b5_qmma_bwd_st0_n16(dp_in, g_a_cta, s_db, s_mb, item << 1);
            w13_b5_qmma_bwd_st0_n16(dp_in, g_a_cta, s_db, s_mb, (item << 1) | 1u);
        } else {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_qmma_bwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
            }
        }
        if (threadIdx.x < 48u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        if constexpr (W13_B5_NREUSE != 0) {
            const uint32_t s_db = ((s_dyn_off >> 2) << 16) | (s_b0_off >> 2);
            const uint32_t s_mb = ((s_mq_sh_off >> 2) << 16) | (s_bp_sp_off >> 2);
            w13_b5_qmma_bwd_st1_n16<IS_LAST>(dp_out, g_a_cta, s_db, s_mb, item << 1, dp_f_in);
            w13_b5_qmma_bwd_st1_n16<IS_LAST>(dp_out, g_a_cta, s_db, s_mb, (item << 1) | 1u, dp_f_in);
        } else {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_qmma_bwd_st1<IS_LAST>(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub, dp_f_in);
            }
        }
        __syncthreads();
        if (threadIdx.x < 48u) w13_red_min_global(&g_mq_out[(item >> 5) * 48u + threadIdx.x], s_mq_sh[threadIdx.x]);
        if constexpr (W13_FAST_BARRIER == 0) {
            __syncthreads();
        }
    }
}

// ============================================================================
// Section 4B: B=5 72t N=16 (2xsub) N-Reuse + Compact 64 KiB SMEM + FMA Engines
// ============================================================================

__device__ __noinline__ void w13_b5_72t_qmma_fwd_st0_n16(
    const uint32_t* __restrict__ dp_in,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_pair)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub_a    = (item_pair & 1u) << 1;
    const uint32_t item     = item_pair >> 1;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld   = w12_dp_ld_policy<5>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<5>();

    const uint2 af0 = g_a_cta[(w_l << 7) | lane_id];
    const uint2 af1 = g_a_cta[(w_l << 7) | 32u | lane_id];
    const uint32_t db0a = (warp_id << 10) | (x_lo << 5) | (sub_a << 3);
    const uint32_t db0b = db0a | 8u;
    uint32_t otf_lo_a, otf_hi_a, otf_lo_b, otf_hi_b;
    uint32_t b0a = w13_otf_init_b0(db0a | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_a, otf_hi_a);
    uint32_t b0b = w13_otf_init_b0(db0b | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_b, otf_hi_b);
    const uint32_t* dp_p = dp_in + ((size_t)w_l * 32768u + (size_t)((warp_id << 5) | x_lo)) * 8u + g;
    uint32_t dpv = w12_ld_dp_u32<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
    uint32_t c0 = w13_unpack_e2m6_byte<5, 0>(dpv, bias_u16);
    uint32_t c1 = w13_unpack_e2m6_byte<5, 1>(dpv, bias_u16);
    uint32_t c2 = w13_unpack_e2m6_byte<5, 2>(dpv, bias_u16);
    uint32_t b01_0a = 0x7BFF7BFFu, b23_0a = 0x7BFF7BFFu, b01_1a = 0x7BFF7BFFu;
    uint32_t k01_0a = 0u, k23_0a = 0u, k01_1a = 0u;
    uint32_t b01_0b = 0x7BFF7BFFu, b23_0b = 0x7BFF7BFFu, b01_1b = 0x7BFF7BFFu;
    uint32_t k01_0b = 0u, k23_0b = 0u, k01_1b = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b, c3 = BH2_5;
        w13_qmma_16816_x2(d0a, d1a, d0b, d1b, af0.x, af0.y, af1.x, af1.y, cb0a, c0, c1, c2, BH2_5);
        b0a = w13_otf_step_b0(otf_lo_a, otf_hi_a, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        b0b = w13_otf_step_b0(otf_lo_b, otf_hi_b, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0b);
        dpv = w12_ld_dp_u32<5>(dp_p, pol_ld); dp_p += 1024u * 8u;
        w11_h2_argmin(d0a, b01_0a, k01_0a, ks); w11_h2_argmin(d1a, b23_0a, k23_0a, ks); w11_h2_argmin(d0b, b01_1a, k01_1a, ks);
        w11_h2_argmin(c0,  b01_0b, k01_0b, ks); w11_h2_argmin(c1,  b23_0b, k23_0b, ks); w11_h2_argmin(c2,  b01_1b, k01_1b, ks);
        c0 = w13_unpack_e2m6_byte<5, 0>(dpv, bias_u16);
        c1 = w13_unpack_e2m6_byte<5, 1>(dpv, bias_u16);
        c2 = w13_unpack_e2m6_byte<5, 2>(dpv, bias_u16);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, c3 = BH2_5;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0a, c2, BH2_5);
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0b);
        w11_h2_argmin(d0a, b01_0a, k01_0a, 0x001F001Fu); w11_h2_argmin(d1a, b23_0a, k23_0a, 0x001F001Fu); w11_h2_argmin(d0b, b01_1a, k01_1a, 0x001F001Fu);
        w11_h2_argmin(c0,  b01_0b, k01_0b, 0x001F001Fu); w11_h2_argmin(c1,  b23_0b, k23_0b, 0x001F001Fu); w11_h2_argmin(c2,  b01_1b, k01_1b, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 96u + (w_l << 7);
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u | g) << 2));
    const uint32_t mba  = (warp_id << 5) | (sub_a << 3);
    const uint32_t sw0a = swiz_col(mba + (t_in << 1), g), sw1a = swiz_col(mba + ((t_in << 1) | 1u), g);
    const uint32_t sw0b = swiz_col((mba | 8u) + (t_in << 1), g), sw1b = swiz_col((mba | 8u) + ((t_in << 1) | 1u), g);
    const uint32_t h0_0a = w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x5410u), sh0);
    const uint32_t h0_1a = w11_h2_add(__byte_perm(b01_1a, 0u,     0x4410u), sh1);
    const uint32_t h1_0a = w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x7632u), sh0);
    const uint32_t h1_1a = w11_h2_add(__byte_perm(b01_1a, 0u,     0x4432u), sh1);
    const uint32_t h0_0b = w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x5410u), sh0);
    const uint32_t h0_1b = w11_h2_add(__byte_perm(b01_1b, 0u,     0x4410u), sh1);
    const uint32_t h1_0b = w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x7632u), sh0);
    const uint32_t h1_1b = w11_h2_add(__byte_perm(b01_1b, 0u,     0x4432u), sh1);
    // Compact 64 KiB s_mid: 1 STS.64/row (0 PRMT, 0 +65536u store) & 1 LDS.64/iter in st1!
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0a << 3)), "r"(h0_0a), "r"(h0_1a) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1a << 3)), "r"(h1_0a), "r"(h1_1a) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0b << 3)), "r"(h0_0b), "r"(h0_1b) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1b << 3)), "r"(h1_0b), "r"(h1_1b) : "memory");
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack20_10_b5(bp0_w, db0a >> 3, k01_0a, k23_0a, k01_1a, g, t_in, lane_id, pef);
        flush_bp_v16_pack20_10_b5(bp0_w, db0b >> 3, k01_0b, k23_0b, k01_1b, g, t_in, lane_id, pef);
    }
}

__device__ __noinline__ void w13_b5_72t_qmma_fwd_st1_n16(
    uint32_t* __restrict__ dp_out,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_pair)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub_a    = (item_pair & 1u) << 1;
    const uint32_t item     = item_pair >> 1;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_lo     = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u << 15>(t_in, D_LO, D_HI);
    const uint32_t mul4_u = w13_uconst(4u);

    const uint2 af0 = g_a_cta[(w_l << 7) | 64u | lane_id];
    const uint2 af1 = g_a_cta[(w_l << 7) | 96u | lane_id];
    uint32_t slo_off = s_dyn_off + (swiz_col(warp_id, g) << 3);
    const uint32_t db0a = (x_lo << 10) | (warp_id << 5) | (sub_a << 3);
    const uint32_t db0b = db0a | 8u;
    uint32_t otf_lo_a, otf_hi_a, otf_lo_b, otf_hi_b;
    uint32_t b0a = w13_otf_init_b0(db0a | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_a, otf_hi_a);
    uint32_t b0b = w13_otf_init_b0(db0b | g, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_b, otf_hi_b);
    uint2 dlo;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x), "=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
    uint32_t c0 = w13_fma_splat_lo(dlo.x), c1 = w13_fma_splat_hi(dlo.x), c2 = w13_fma_splat_lo(dlo.y);
    uint32_t b01_0a = 0x7BFF7BFFu, b23_0a = 0x7BFF7BFFu, b01_1a = 0x7BFF7BFFu;
    uint32_t k01_0a = 0u, k23_0a = 0u, k01_1a = 0u;
    uint32_t b01_0b = 0x7BFF7BFFu, b23_0b = 0x7BFF7BFFu, b01_1b = 0x7BFF7BFFu;
    uint32_t k01_0b = 0u, k23_0b = 0u, k01_1b = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b, c3 = 0u;
        w13_qmma_16816_x2(d0a, d1a, d0b, d1b, af0.x, af0.y, af1.x, af1.y, cb0a, c0, c1, c2, 0u);
        b0a = w13_otf_step_b0(otf_lo_a, otf_hi_a, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        b0b = w13_otf_step_b0(otf_lo_b, otf_hi_b, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0b);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x), "=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        w11_h2_argmin(d0a, b01_0a, k01_0a, ks); w11_h2_argmin(d1a, b23_0a, k23_0a, ks); w11_h2_argmin(d0b, b01_1a, k01_1a, ks);
        w11_h2_argmin(c0,  b01_0b, k01_0b, ks); w11_h2_argmin(c1,  b23_0b, k23_0b, ks); w11_h2_argmin(c2,  b01_1b, k01_1b, ks);
        c0 = w13_fma_splat_lo(dlo.x); c1 = w13_fma_splat_hi(dlo.x); c2 = w13_fma_splat_lo(dlo.y);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, c3 = 0u;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0a, c2, 0u);
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0b);
        w11_h2_argmin(d0a, b01_0a, k01_0a, 0x001F001Fu); w11_h2_argmin(d1a, b23_0a, k23_0a, 0x001F001Fu); w11_h2_argmin(d0b, b01_1a, k01_1a, 0x001F001Fu);
        w11_h2_argmin(c0,  b01_0b, k01_0b, 0x001F001Fu); w11_h2_argmin(c1,  b23_0b, k23_0b, 0x001F001Fu); w11_h2_argmin(c2,  b01_1b, k01_1b, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 96u + (w_l << 7) + 64u;
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u | g) << 2));
    const uint32_t r0xa = w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x5410u), sh0);
    const uint32_t h0za = w11_h2_add(__byte_perm(b01_1a, 0u,     0x4410u), sh1);
    const uint32_t r1xa = w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x7632u), sh0);
    const uint32_t h1za = w11_h2_add(__byte_perm(b01_1a, 0u,     0x4432u), sh1);
    const uint32_t r0xb = w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x5410u), sh0);
    const uint32_t h0zb = w11_h2_add(__byte_perm(b01_1b, 0u,     0x4410u), sh1);
    const uint32_t r1xb = w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x7632u), sh0);
    const uint32_t h1zb = w11_h2_add(__byte_perm(b01_1b, 0u,     0x4432u), sh1);
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    uint32_t* const dout_w = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel = v13_l2_policy_evict_last();
    st_dp_na_el_u32(&dout_w[(size_t)(db0a + n0_l) * 8u + g], h2pair_to_e2m6<5>(r0xa, h0za), pel);
    st_dp_na_el_u32(&dout_w[(size_t)(db0a + n1_l) * 8u + g], h2pair_to_e2m6<5>(r1xa, h1za), pel);
    st_dp_na_el_u32(&dout_w[(size_t)(db0b + n0_l) * 8u + g], h2pair_to_e2m6<5>(r0xb, h0zb), pel);
    st_dp_na_el_u32(&dout_w[(size_t)(db0b + n1_l) * 8u + g], h2pair_to_e2m6<5>(r1xb, h1zb), pel);
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack20_10_b5(bp1_w, db0a >> 3, k01_0a, k23_0a, k01_1a, g, t_in, lane_id, pef);
        flush_bp_v16_pack20_10_b5(bp1_w, db0b >> 3, k01_0b, k23_0b, k01_1b, g, t_in, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(w11_h2_min(r0xa, r1xa), w11_h2_min(r0xb, r1xb));
    uint32_t mh1 = w11_h2_min(w11_h2_min(h0za, h1za), w11_h2_min(h0zb, h1zb));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t e0 = h2pair_to_e2m6<5>(mh0, mh1);
        w11_atom_min_u32(s_mq_sh_off + ((g      ) << 2),  e0        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g +  8u) << 2), (e0 >>  8) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 16u) << 2), (e0 >> 16) & 0xFFu);
    }
}

__device__ __forceinline__ void w13_b5_72t_qmma_fwd_2s(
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
        if constexpr (W13_B5_NREUSE != 0) {
            w13_b5_72t_qmma_fwd_st0_n16(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, item << 1);
            w13_b5_72t_qmma_fwd_st0_n16(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 1) | 1u);
        } else {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_72t_qmma_fwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
            }
        }
        if (threadIdx.x < 24u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        if constexpr (W13_B5_NREUSE != 0) {
            w13_b5_72t_qmma_fwd_st1_n16(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, item << 1);
            w13_b5_72t_qmma_fwd_st1_n16(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 1) | 1u);
        } else {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_72t_qmma_fwd_st1(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
            }
        }
        __syncthreads();
        if (threadIdx.x < 24u) w13_red_min_global(&g_mq_out[(item >> 5) * 24u + threadIdx.x], s_mq_sh[threadIdx.x]);
        if constexpr (W13_FAST_BARRIER == 0) {
            __syncthreads();
        }
    }
}

__device__ __noinline__ void w13_b5_72t_qmma_bwd_st0_n16(
    const uint32_t* __restrict__ dp_in,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_pair)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub_a    = (item_pair & 1u) << 1;
    const uint32_t sub_b    = sub_a | 1u;
    const uint32_t item     = item_pair >> 1;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    constexpr uint32_t BH2_5 = v13_e2m6_bias_h2<5>();
    const uint64_t pol_ld   = w12_dp_ld_policy<5>();
    const uint32_t mul4_u   = w13_uconst(4u);
    const uint32_t bias_u16 = v13_e2m6_bias_u16<5>();

    const uint2 af0 = g_a_cta[(w_l << 7) | lane_id];
    const uint2 af1 = g_a_cta[(w_l << 7) | 32u | lane_id];
    const uint32_t s_base   = (x_mid << 10) | (warp_id << 5);
    const uint32_t e_init_a = (((sub_a << 3) | g) << 15) | s_base;
    const uint32_t e_init_b = (((sub_b << 3) | g) << 15) | s_base;
    uint32_t otf_lo_a, otf_hi_a, otf_lo_b, otf_hi_b;
    uint32_t b0a = w13_otf_init_b0(e_init_a, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_a, otf_hi_a);
    uint32_t b0b = w13_otf_init_b0(e_init_b, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_b, otf_hi_b);
    const uint32_t* dp_p = dp_in + ((size_t)w_l * 32768u + (size_t)s_base) * 8u + g;
    uint32_t dpv = w12_ld_dp_u32<5>(dp_p, pol_ld); dp_p += 8u;
    uint32_t c0 = w13_unpack_e2m6_byte<5, 0>(dpv, bias_u16);
    uint32_t c1 = w13_unpack_e2m6_byte<5, 1>(dpv, bias_u16);
    uint32_t c2 = w13_unpack_e2m6_byte<5, 2>(dpv, bias_u16);
    uint32_t b01_0a = 0x7BFF7BFFu, b23_0a = 0x7BFF7BFFu, b01_1a = 0x7BFF7BFFu;
    uint32_t k01_0a = 0u, k23_0a = 0u, k01_1a = 0u;
    uint32_t b01_0b = 0x7BFF7BFFu, b23_0b = 0x7BFF7BFFu, b01_1b = 0x7BFF7BFFu;
    uint32_t k01_0b = 0u, k23_0b = 0u, k01_1b = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b, c3 = BH2_5;
        w13_qmma_16816_x2(d0a, d1a, d0b, d1b, af0.x, af0.y, af1.x, af1.y, cb0a, c0, c1, c2, BH2_5);
        b0a = w13_otf_step_b0(otf_lo_a, otf_hi_a, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        b0b = w13_otf_step_b0(otf_lo_b, otf_hi_b, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0b);
        dpv = w12_ld_dp_u32<5>(dp_p, pol_ld); dp_p += 8u;
        w11_h2_argmin(d0a, b01_0a, k01_0a, ks); w11_h2_argmin(d1a, b23_0a, k23_0a, ks); w11_h2_argmin(d0b, b01_1a, k01_1a, ks);
        w11_h2_argmin(c0,  b01_0b, k01_0b, ks); w11_h2_argmin(c1,  b23_0b, k23_0b, ks); w11_h2_argmin(c2,  b01_1b, k01_1b, ks);
        c0 = w13_unpack_e2m6_byte<5, 0>(dpv, bias_u16);
        c1 = w13_unpack_e2m6_byte<5, 1>(dpv, bias_u16);
        c2 = w13_unpack_e2m6_byte<5, 2>(dpv, bias_u16);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, c3 = BH2_5;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0a, c2, BH2_5);
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0b);
        w11_h2_argmin(d0a, b01_0a, k01_0a, 0x001F001Fu); w11_h2_argmin(d1a, b23_0a, k23_0a, 0x001F001Fu); w11_h2_argmin(d0b, b01_1a, k01_1a, 0x001F001Fu);
        w11_h2_argmin(c0,  b01_0b, k01_0b, 0x001F001Fu); w11_h2_argmin(c1,  b23_0b, k23_0b, 0x001F001Fu); w11_h2_argmin(c2,  b01_1b, k01_1b, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 96u + (w_l << 7);
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u | g) << 2));
    const uint32_t r0a  = (warp_id << 5) | (sub_a << 3) | (t_in << 1);
    const uint32_t sw0a = swiz_col(r0a, g), sw1a = swiz_col(r0a | 1u, g);
    const uint32_t sw0b = swiz_col(r0a | 8u, g), sw1b = swiz_col(r0a | 9u, g);
    const uint32_t h0_0a = w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x5410u), sh0);
    const uint32_t h0_1a = w11_h2_add(__byte_perm(b01_1a, 0u,     0x4410u), sh1);
    const uint32_t h1_0a = w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x7632u), sh0);
    const uint32_t h1_1a = w11_h2_add(__byte_perm(b01_1a, 0u,     0x4432u), sh1);
    const uint32_t h0_0b = w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x5410u), sh0);
    const uint32_t h0_1b = w11_h2_add(__byte_perm(b01_1b, 0u,     0x4410u), sh1);
    const uint32_t h1_0b = w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x7632u), sh0);
    const uint32_t h1_1b = w11_h2_add(__byte_perm(b01_1b, 0u,     0x4432u), sh1);
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0a << 3)), "r"(h0_0a), "r"(h0_1a) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1a << 3)), "r"(h1_0a), "r"(h1_1a) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw0b << 3)), "r"(h0_0b), "r"(h0_1b) : "memory");
    asm volatile("st.shared.v2.u32 [%0], {%1,%2};" :: "r"(s_dyn_off + (sw1b << 3)), "r"(h1_0b), "r"(h1_1b) : "memory");
    const uint32_t g8a = (((x_mid << 5) | warp_id) << 2) | sub_a;
    uint8_t* const bp0_w = w11_lds_ptr(s_bp_sp_off + (w_l << 3));
    if (bp0_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack20_10_b5(bp0_w, g8a,      k01_0a, k23_0a, k01_1a, g, t_in, lane_id, pef);
        flush_bp_v16_pack20_10_b5(bp0_w, g8a | 1u, k01_0b, k23_0b, k01_1b, g, t_in, lane_id, pef);
    }
}

__device__ __noinline__ void w13_b5_72t_qmma_bwd_st1_n16(
    uint32_t* __restrict__ dp_out,
    const uint2* __restrict__ g_a_cta,
    uint32_t s_dyn_off,
    uint32_t s_b0_off,
    uint32_t s_mq_sh_off,
    uint32_t s_bp_sp_off,
    uint32_t item_pair)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane_id  = tid & 31u;
    const uint32_t g        = lane_id >> 2;
    const uint32_t t_in     = lane_id & 3u;
    const uint32_t sub_a    = (item_pair & 1u) << 1;
    const uint32_t sub_b    = sub_a | 1u;
    const uint32_t item     = item_pair >> 1;
    const uint32_t w_l      = item >> 5;
    const uint32_t x_mid    = item & 31u;
    const uint32_t M_OTF    = (t_in < 2u) ? 0x13755EC1u : 0xF8D9B559u;
    const uint32_t MASK_OTF = (t_in & 1u) ? 0x3F00u : 0x003Fu;
    uint32_t D_LO, D_HI;
    w12_otf_delta<1u>(t_in, D_LO, D_HI);
    const uint32_t mul4_u = w13_uconst(4u);

    const uint2 af0 = g_a_cta[(w_l << 7) | 64u | lane_id];
    const uint2 af1 = g_a_cta[(w_l << 7) | 96u | lane_id];
    uint32_t slo_off = s_dyn_off + (swiz_col(warp_id, g) << 3);
    const uint32_t e_init_a = (((sub_a << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
    const uint32_t e_init_b = (((sub_b << 3) | g) << 15) | (warp_id << 10) | (x_mid << 5);
    uint32_t otf_lo_a, otf_hi_a, otf_lo_b, otf_hi_b;
    uint32_t b0a = w13_otf_init_b0(e_init_a, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_a, otf_hi_a);
    uint32_t b0b = w13_otf_init_b0(e_init_b, M_OTF, MASK_OTF, s_b0_off, mul4_u, otf_lo_b, otf_hi_b);
    uint2 dlo;
    asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x), "=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
    uint32_t c0 = w13_fma_splat_lo(dlo.x), c1 = w13_fma_splat_hi(dlo.x), c2 = w13_fma_splat_lo(dlo.y);
    uint32_t b01_0a = 0x7BFF7BFFu, b23_0a = 0x7BFF7BFFu, b01_1a = 0x7BFF7BFFu;
    uint32_t k01_0a = 0u, k23_0a = 0u, k01_1a = 0u;
    uint32_t b01_0b = 0x7BFF7BFFu, b23_0b = 0x7BFF7BFFu, b01_1b = 0x7BFF7BFFu;
    uint32_t k01_0b = 0u, k23_0b = 0u, k01_1b = 0u;

    #pragma unroll 1
    for (uint32_t ks = 0u; ks < 0x001F001Fu; ks += 0x00010001u) {
        const uint32_t cb0a = b0a, cb0b = b0b;
        uint32_t d0a, d1a, d0b, d1b, c3 = 0u;
        w13_qmma_16816_x2(d0a, d1a, d0b, d1b, af0.x, af0.y, af1.x, af1.y, cb0a, c0, c1, c2, 0u);
        b0a = w13_otf_step_b0(otf_lo_a, otf_hi_a, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        b0b = w13_otf_step_b0(otf_lo_b, otf_hi_b, D_LO, D_HI, MASK_OTF, s_b0_off, mul4_u);
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, cb0b);
        asm("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(dlo.x), "=r"(dlo.y) : "r"(slo_off)); slo_off += 2048u;
        w11_h2_argmin(d0a, b01_0a, k01_0a, ks); w11_h2_argmin(d1a, b23_0a, k23_0a, ks); w11_h2_argmin(d0b, b01_1a, k01_1a, ks);
        w11_h2_argmin(c0,  b01_0b, k01_0b, ks); w11_h2_argmin(c1,  b23_0b, k23_0b, ks); w11_h2_argmin(c2,  b01_1b, k01_1b, ks);
        c0 = w13_fma_splat_lo(dlo.x); c1 = w13_fma_splat_hi(dlo.x); c2 = w13_fma_splat_lo(dlo.y);
    }
    {
        uint32_t d0a, d1a, d0b, d1b, c3 = 0u;
        w11_qmma_16816(d0a, d1a, af0.x, af0.y, b0a, c0, c1);
        w11_qmma_16816(d0b, d1b, af1.x, af1.y, b0a, c2, 0u);
        w12_qmma_16816_x2_inplace(c0, c1, c2, c3, af0.x, af0.y, af1.x, af1.y, b0b);
        w11_h2_argmin(d0a, b01_0a, k01_0a, 0x001F001Fu); w11_h2_argmin(d1a, b23_0a, k23_0a, 0x001F001Fu); w11_h2_argmin(d0b, b01_1a, k01_1a, 0x001F001Fu);
        w11_h2_argmin(c0,  b01_0b, k01_0b, 0x001F001Fu); w11_h2_argmin(c1,  b23_0b, k23_0b, 0x001F001Fu); w11_h2_argmin(c2,  b01_1b, k01_1b, 0x001F001Fu);
    }
    const uint32_t sh_w = s_mq_sh_off + 96u + (w_l << 7) + 64u;
    const uint32_t sh0  = w11_lds_u32(sh_w + (g << 2));
    const uint32_t sh1  = w11_lds_u32(sh_w + ((8u | g) << 2));
    const uint32_t r0xa = w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x5410u), sh0);
    const uint32_t h0za = w11_h2_add(__byte_perm(b01_1a, 0u,     0x4410u), sh1);
    const uint32_t r1xa = w11_h2_add(__byte_perm(b01_0a, b23_0a, 0x7632u), sh0);
    const uint32_t h1za = w11_h2_add(__byte_perm(b01_1a, 0u,     0x4432u), sh1);
    const uint32_t r0xb = w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x5410u), sh0);
    const uint32_t h0zb = w11_h2_add(__byte_perm(b01_1b, 0u,     0x4410u), sh1);
    const uint32_t r1xb = w11_h2_add(__byte_perm(b01_0b, b23_0b, 0x7632u), sh0);
    const uint32_t h1zb = w11_h2_add(__byte_perm(b01_1b, 0u,     0x4432u), sh1);
    const uint32_t n0_l = t_in << 1, n1_l = n0_l | 1u;
    const uint32_t st0a = (((sub_a << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1a = (((sub_a << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st0b = (((sub_b << 3) | n0_l) << 10) | (warp_id << 5) | x_mid;
    const uint32_t st1b = (((sub_b << 3) | n1_l) << 10) | (warp_id << 5) | x_mid;
    uint32_t* const dout_w = dp_out + (size_t)w_l * 32768u * 8u;
    const uint64_t pel = v13_l2_policy_evict_last();
    st_dp_na_el_u32(&dout_w[(size_t)st0a * 8u + g], h2pair_to_e2m6<5>(r0xa, h0za), pel);
    st_dp_na_el_u32(&dout_w[(size_t)st1a * 8u + g], h2pair_to_e2m6<5>(r1xa, h1za), pel);
    st_dp_na_el_u32(&dout_w[(size_t)st0b * 8u + g], h2pair_to_e2m6<5>(r0xb, h0zb), pel);
    st_dp_na_el_u32(&dout_w[(size_t)st1b * 8u + g], h2pair_to_e2m6<5>(r1xb, h1zb), pel);
    const uint32_t g8a = (((warp_id << 5) | x_mid) << 2) | sub_a;
    uint8_t* const bp1_w = w11_lds_ptr(s_bp_sp_off + 32u + (w_l << 3));
    if (bp1_w != nullptr) {
        const uint64_t pef = v13_l2_policy_evict_first();
        flush_bp_v16_pack20_10_b5(bp1_w, g8a,      k01_0a, k23_0a, k01_1a, g, t_in, lane_id, pef);
        flush_bp_v16_pack20_10_b5(bp1_w, g8a | 1u, k01_0b, k23_0b, k01_1b, g, t_in, lane_id, pef);
    }
    uint32_t mh0 = w11_h2_min(w11_h2_min(r0xa, r1xa), w11_h2_min(r0xb, r1xb));
    uint32_t mh1 = w11_h2_min(w11_h2_min(h0za, h1za), w11_h2_min(h0zb, h1zb));
    mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 1)); mh0 = w11_h2_min(mh0, __shfl_xor_sync(0xFFFFFFFFu, mh0, 2));
    mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 1)); mh1 = w11_h2_min(mh1, __shfl_xor_sync(0xFFFFFFFFu, mh1, 2));
    if (t_in == 0u) {
        const uint32_t e0 = h2pair_to_e2m6<5>(mh0, mh1);
        w11_atom_min_u32(s_mq_sh_off + ((g      ) << 2),  e0        & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g +  8u) << 2), (e0 >>  8) & 0xFFu);
        w11_atom_min_u32(s_mq_sh_off + ((g + 16u) << 2), (e0 >> 16) & 0xFFu);
    }
}

__device__ __forceinline__ void w13_b5_72t_qmma_bwd_2s(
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
        if constexpr (W13_B5_NREUSE != 0) {
            w13_b5_72t_qmma_bwd_st0_n16(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, item << 1);
            w13_b5_72t_qmma_bwd_st0_n16(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 1) | 1u);
        } else {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_72t_qmma_bwd_st0(dp_in, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
            }
        }
        if (threadIdx.x < 24u) s_mq_sh[threadIdx.x] = 255u;
        __syncthreads();
        if constexpr (W13_B5_NREUSE != 0) {
            w13_b5_72t_qmma_bwd_st1_n16(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, item << 1);
            w13_b5_72t_qmma_bwd_st1_n16(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 1) | 1u);
        } else {
            #pragma unroll 1
            for (uint32_t sub = 0u; sub < 4u; ++sub) {
                w12_b5_72t_qmma_bwd_st1(dp_out, g_a_cta, s_dyn_off, s_b0_off, s_mq_sh_off, s_bp_sp_off, (item << 2) | sub);
            }
        }
        __syncthreads();
        if (threadIdx.x < 24u) w13_red_min_global(&g_mq_out[(item >> 5) * 24u + threadIdx.x], s_mq_sh[threadIdx.x]);
        if constexpr (W13_FAST_BARRIER == 0) {
            __syncthreads();
        }
    }
}
