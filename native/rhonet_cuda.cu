/*
 * RhoNet optimized NVIDIA CUDA GPU walker kernels (4-limb & 5-limb) + C ABI host wrapper.
 *
 * Architecture:
 *   1. Vectorized 128-bit coalesced VRAM layout:
 *        - 4x32-bit: contiguous uint4 (16B) per walk -> single LDG.E.128 / STG.E.128
 *        - 5x28-bit: 32-lane tile-adjacent uint4 (limbs 0..3) + uint32_t (limb 4)
 *          (640B per 32-lane tile -> 2 coalesced LSU ops per walk with high
 *          spatial locality and 16-byte alignment for limbs 0..3).
 *   2. Dual-width specialization:
 *        - rhonet_walk_kernel_4x32: p < 2^127, n < 2^128 (toy, ECCp-97, ECCp-109)
 *          Inline PTX CIOS Montgomery (mad.lo.cc/madc.hi.cc), dedicated PTX
 *          mont_sqr4, and fixed-round Bernstein-Yang divsteps30 (4-limb for
 *          p < 2^118, 5-limb for 2^118 <= p < 2^127).
 *        - rhonet_walk_kernel_5x28: p < 2^136, n < 2^136 (ECCp-131)
 *          5x28-bit deferred-carry branchless Montgomery (R = 2^140) using
 *          IMAD.WIDE, mont_sqr28, branchless canonicalization, and fixed-round
 *          Bernstein-Yang divsteps30.
 *   3. Templated on-chip shared-memory caching of walk table and Montgomery
 *      batch prefix products (bank-conflict-free [i][l][tid] layout, capped at
 *      32.5 KB/block to target 3+ blocks/SM on 100 KB SMEM GPUs such as RTX 5090),
 *      register-cached active bitmask, and deferred steps_buf updates via
 *      per-thread safe_steps pre-check (0 steps_buf traffic in the hot loop).
 *   4. Batched deduplicated host-to-device slot patching and pinned host event
 *      transfer so walk initialization and per-dispatch DP refills incur minimal
 *      PCIe overhead.
 *
 * Bit-identical to rhonet/ec.py (rhonet-v1).
 */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

#define RHONET_CUDA_ABI_VERSION 1u

static constexpr uint32_t EVENT_CHECKPOINT = 1u;
static constexpr uint32_t EVENT_DP         = 2u;
static constexpr uint32_t EVENT_ABANDONED  = 3u;
static constexpr uint32_t MASK28           = 0x0fffffffu;
static constexpr uint32_t MASK30           = 0x3fffffffu;
static constexpr size_t   PATCH_CHUNK_MAX  = 65536u;
static constexpr uint32_t WALK_BLOCK_SIZE  = 128u;
/* Cap shared memory at 32.5 KB/block to target 3+ blocks/SM on 100 KB SMEM GPUs */
static constexpr size_t   SHMEM_PREF_CAP   = 33280u;

typedef struct {
    uint32_t v[6];
} u192m;

typedef struct {
    uint32_t v[4];
} u128m;

typedef struct {
    uint32_t v[5];
} u140m;

typedef struct {
    u128m rx_m;
    u128m ry_m;
    u128m cj;
    u128m dj;
} TableEntry4;

typedef struct {
    u140m rx_m;
    u140m ry_m;
    u140m cj;
    u140m dj;
} TableEntry5;

typedef struct {
    u192m rx_m;
    u192m ry_m;
    u192m cj;
    u192m dj;
} TableEntryWire;

typedef struct {
    u192m p;
    u192m n;
    u192m p_minus_2;
    u192m one_m;
    u192m r3_m;      /* R^3 mod p (4x32 or 5x28 for divsteps inversion) */
    uint32_t n0inv32;
    uint32_t p_bits;
    uint32_t w;
    uint32_t r_mask;
    uint64_t v_mask;
    uint64_t dp_mask;
    uint64_t max_len;
    uint32_t num_threads;
    uint32_t batch_per_thread;
    uint32_t num_steps;
    uint32_t max_events;
    uint32_t limbs;
    uint32_t limb_bits;  /* 32 for 4x32, 28 for 5x28 */
} CudaCurveParams;

typedef struct {
    uint32_t walk_idx;
    uint32_t kind;
    uint64_t t;
    uint64_t steps;
    u192m a;
    u192m b;
    u192m x;
    u192m y;
} WalkEvent;

typedef struct {
    unsigned long long ev_count;
    unsigned long long steps_total;
    uint32_t overflow;
    uint32_t _pad;
} RunCounters;

typedef struct {
    uint32_t idx;
    uint8_t active;
    uint8_t branch_j;
    uint16_t _pad;
    uint64_t t;
    uint64_t steps;
    u192m x_m;
    u192m y_m;
    u192m a;
    u192m b;
} SlotPatch;

/* ==========================================================================
 * BERNSTEIN-YANG DIVSTEPS30 CORES (__noinline__ to keep kernel regs <= 80)
 *   1. divsteps30_4limb: 4x30-bit signed limbs (p < 2^118: toy, ECCp-97, ECCp-109)
 *   2. divsteps30_5limb: 5x30-bit signed limbs (p < 2^136: ECCp-131 & 118..127-bit)
 * ========================================================================== */

__device__ __forceinline__ bool u120_ge(u128m a, u128m b) {
    if (a.v[3] != b.v[3]) return a.v[3] > b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] > b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] > b.v[1];
    return a.v[0] >= b.v[0];
}

__device__ __forceinline__ u128m u120_sub(u128m a, u128m b) {
    u128m r;
    int32_t bw = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int32_t d = (int32_t)a.v[i] - (int32_t)b.v[i] - bw;
        r.v[i] = (uint32_t)d & MASK30;
        bw = (d < 0) ? 1 : 0;
    }
    return r;
}

__device__ __noinline__ u128m divsteps30_4limb(u128m x_in, u128m p, uint32_t n0inv30, uint32_t p_bits) {
    int32_t f0 = (int32_t)p.v[0], f1 = (int32_t)p.v[1], f2 = (int32_t)p.v[2], f3 = (int32_t)p.v[3];
    int32_t g0 = (int32_t)x_in.v[0], g1 = (int32_t)x_in.v[1], g2 = (int32_t)x_in.v[2], g3 = (int32_t)x_in.v[3];
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    int32_t e0 = 1, e1 = 0, e2 = 0, e3 = 0;

    const uint32_t p_inv30 = (uint32_t)(-(int32_t)n0inv30) & MASK30;
    const int32_t p0 = (int32_t)p.v[0], p1 = (int32_t)p.v[1], p2 = (int32_t)p.v[2], p3 = (int32_t)p.v[3];
    const int rounds = (int)(((49u * (p_bits + 1u) + 57u) / 17u + 29u) / 30u);
    int32_t delta = 1;

    #pragma unroll 1
    for (int rnd = 0; rnd < rounds; rnd++) {
        uint32_t fl = (uint32_t)f0 & MASK30;
        uint32_t gl = (uint32_t)g0 & MASK30;
        int32_t u = 1, v = 0, q = 0, r = 1;
        #pragma unroll
        for (int s = 0; s < 30; s++) {
            uint32_t g_odd = gl & 1u;
            bool do_swap = (delta > 0) && (g_odd != 0u);
            if (do_swap) {
                delta = -delta;
                uint32_t tf = fl; fl = gl; gl = (uint32_t)(-(int32_t)tf);
                int32_t tu = u, tv = v; u = q; v = r; q = -tu; r = -tv;
            }
            delta++;
            if (g_odd != 0u) {
                gl += fl;
                q += u;
                r += v;
            }
            gl >>= 1;
            u *= 2;
            v *= 2;
        }

        {
            int64_t cf = ((int64_t)u * f0 + (int64_t)v * g0) >> 30;
            int64_t cg = ((int64_t)q * f0 + (int64_t)r * g0) >> 30;
            cf += (int64_t)u * f1 + (int64_t)v * g1; int32_t nf0 = (int32_t)(cf & MASK30); cf >>= 30;
            cg += (int64_t)q * f1 + (int64_t)r * g1; int32_t ng0 = (int32_t)(cg & MASK30); cg >>= 30;
            cf += (int64_t)u * f2 + (int64_t)v * g2; int32_t nf1 = (int32_t)(cf & MASK30); cf >>= 30;
            cg += (int64_t)q * f2 + (int64_t)r * g2; int32_t ng1 = (int32_t)(cg & MASK30); cg >>= 30;
            cf += (int64_t)u * f3 + (int64_t)v * g3; int32_t nf2 = (int32_t)(cf & MASK30); cf >>= 30;
            cg += (int64_t)q * f3 + (int64_t)r * g3; int32_t ng2 = (int32_t)(cg & MASK30); cg >>= 30;
            f0 = nf0; f1 = nf1; f2 = nf2; f3 = (int32_t)cf;
            g0 = ng0; g1 = ng1; g2 = ng2; g3 = (int32_t)cg;
        }

        {
            int32_t sd = d3 >> 31;
            int32_t se = e3 >> 31;
            int32_t md = (u & sd) + (v & se);
            int32_t me = (q & sd) + (r & se);
            int64_t cd = (int64_t)u * d0 + (int64_t)v * e0;
            int64_t ce = (int64_t)q * d0 + (int64_t)r * e0;
            md -= (int32_t)(((p_inv30 * (uint32_t)cd) + (uint32_t)md) & MASK30);
            me -= (int32_t)(((p_inv30 * (uint32_t)ce) + (uint32_t)me) & MASK30);
            cd = (cd + (int64_t)p0 * md) >> 30;
            ce = (ce + (int64_t)p0 * me) >> 30;
            cd += (int64_t)u * d1 + (int64_t)v * e1 + (int64_t)p1 * md; int32_t nd0 = (int32_t)(cd & MASK30); cd >>= 30;
            ce += (int64_t)q * d1 + (int64_t)r * e1 + (int64_t)p1 * me; int32_t ne0 = (int32_t)(ce & MASK30); ce >>= 30;
            cd += (int64_t)u * d2 + (int64_t)v * e2 + (int64_t)p2 * md; int32_t nd1 = (int32_t)(cd & MASK30); cd >>= 30;
            ce += (int64_t)q * d2 + (int64_t)r * e2 + (int64_t)p2 * me; int32_t ne1 = (int32_t)(ce & MASK30); ce >>= 30;
            cd += (int64_t)u * d3 + (int64_t)v * e3 + (int64_t)p3 * md; int32_t nd2 = (int32_t)(cd & MASK30); cd >>= 30;
            ce += (int64_t)q * d3 + (int64_t)r * e3 + (int64_t)p3 * me; int32_t ne2 = (int32_t)(ce & MASK30); ce >>= 30;
            d0 = nd0; d1 = nd1; d2 = nd2; d3 = (int32_t)cd;
            e0 = ne0; e1 = ne1; e2 = ne2; e3 = (int32_t)ce;
        }
    }

    if (f3 < 0) {
        int64_t t = -(int64_t)d0; d0 = (int32_t)(t & MASK30); t >>= 30;
        t -= (int64_t)d1;         d1 = (int32_t)(t & MASK30); t >>= 30;
        t -= (int64_t)d2;         d2 = (int32_t)(t & MASK30); t >>= 30;
        t -= (int64_t)d3;         d3 = (int32_t)t;
    }

    for (int k = 0; k < 2; k++) {
        if (d3 < 0) {
            int64_t t = (int64_t)d0 + p0; d0 = (int32_t)(t & MASK30); t >>= 30;
            t += (int64_t)d1 + p1;        d1 = (int32_t)(t & MASK30); t >>= 30;
            t += (int64_t)d2 + p2;        d2 = (int32_t)(t & MASK30); t >>= 30;
            t += (int64_t)d3 + p3;        d3 = (int32_t)t;
        }
    }
    u128m d_u = {{(uint32_t)d0, (uint32_t)d1, (uint32_t)d2, (uint32_t)d3}};
    if (u120_ge(d_u, p)) d_u = u120_sub(d_u, p);
    return d_u;
}

__device__ __forceinline__ bool u140_ge(u140m a, u140m b) {
    if (a.v[4] != b.v[4]) return a.v[4] > b.v[4];
    if (a.v[3] != b.v[3]) return a.v[3] > b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] > b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] > b.v[1];
    return a.v[0] >= b.v[0];
}

__device__ __forceinline__ u140m u140_sub(u140m a, u140m b) {
    u140m r;
    int32_t bw = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int32_t d = (int32_t)a.v[i] - (int32_t)b.v[i] - bw;
        r.v[i] = (uint32_t)d & MASK28;
        bw = (d < 0) ? 1 : 0;
    }
    return r;
}

/* Branchless: return (a >= b) ? (a - b) : a for 5x28-bit limbs */
__device__ __forceinline__ u140m u140_sub_if_ge(u140m a, u140m b) {
    u140m d;
    int32_t bw = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int32_t diff = (int32_t)a.v[i] - (int32_t)b.v[i] - bw;
        d.v[i] = (uint32_t)diff & MASK28;
        bw = (diff >> 31) & 1;
    }
    u140m r;
    r.v[0] = bw ? a.v[0] : d.v[0];
    r.v[1] = bw ? a.v[1] : d.v[1];
    r.v[2] = bw ? a.v[2] : d.v[2];
    r.v[3] = bw ? a.v[3] : d.v[3];
    r.v[4] = bw ? a.v[4] : d.v[4];
    return r;
}

__device__ __forceinline__ u140m u150_sub(u140m a, u140m b) {
    u140m r;
    int32_t bw = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int32_t d = (int32_t)a.v[i] - (int32_t)b.v[i] - bw;
        r.v[i] = (uint32_t)d & MASK30;
        bw = (d < 0) ? 1 : 0;
    }
    return r;
}

__device__ __noinline__ u140m divsteps30_5limb(u140m x_in, u140m p, uint32_t n0inv30, uint32_t p_bits) {
    int32_t f0 = (int32_t)p.v[0], f1 = (int32_t)p.v[1], f2 = (int32_t)p.v[2], f3 = (int32_t)p.v[3], f4 = (int32_t)p.v[4];
    int32_t g0 = (int32_t)x_in.v[0], g1 = (int32_t)x_in.v[1], g2 = (int32_t)x_in.v[2], g3 = (int32_t)x_in.v[3], g4 = (int32_t)x_in.v[4];
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0;
    int32_t e0 = 1, e1 = 0, e2 = 0, e3 = 0, e4 = 0;

    const uint32_t p_inv30 = (uint32_t)(-(int32_t)n0inv30) & MASK30;
    const int32_t p0 = (int32_t)p.v[0], p1 = (int32_t)p.v[1], p2 = (int32_t)p.v[2], p3 = (int32_t)p.v[3], p4 = (int32_t)p.v[4];
    const int rounds = (int)(((49u * (p_bits + 1u) + 57u) / 17u + 29u) / 30u);
    int32_t delta = 1;

    #pragma unroll 1
    for (int rnd = 0; rnd < rounds; rnd++) {
        uint32_t fl = (uint32_t)f0 & MASK30;
        uint32_t gl = (uint32_t)g0 & MASK30;
        int32_t u = 1, v = 0, q = 0, r = 1;
        #pragma unroll
        for (int s = 0; s < 30; s++) {
            uint32_t g_odd = gl & 1u;
            bool do_swap = (delta > 0) && (g_odd != 0u);
            if (do_swap) {
                delta = -delta;
                uint32_t tf = fl; fl = gl; gl = (uint32_t)(-(int32_t)tf);
                int32_t tu = u, tv = v; u = q; v = r; q = -tu; r = -tv;
            }
            delta++;
            if (g_odd != 0u) {
                gl += fl;
                q += u;
                r += v;
            }
            gl >>= 1;
            u *= 2;
            v *= 2;
        }

        {
            int64_t cf = ((int64_t)u * f0 + (int64_t)v * g0) >> 30;
            int64_t cg = ((int64_t)q * f0 + (int64_t)r * g0) >> 30;
            cf += (int64_t)u * f1 + (int64_t)v * g1; int32_t nf0 = (int32_t)(cf & MASK30); cf >>= 30;
            cg += (int64_t)q * f1 + (int64_t)r * g1; int32_t ng0 = (int32_t)(cg & MASK30); cg >>= 30;
            cf += (int64_t)u * f2 + (int64_t)v * g2; int32_t nf1 = (int32_t)(cf & MASK30); cf >>= 30;
            cg += (int64_t)q * f2 + (int64_t)r * g2; int32_t ng1 = (int32_t)(cg & MASK30); cg >>= 30;
            cf += (int64_t)u * f3 + (int64_t)v * g3; int32_t nf2 = (int32_t)(cf & MASK30); cf >>= 30;
            cg += (int64_t)q * f3 + (int64_t)r * g3; int32_t ng2 = (int32_t)(cg & MASK30); cg >>= 30;
            cf += (int64_t)u * f4 + (int64_t)v * g4; int32_t nf3 = (int32_t)(cf & MASK30); cf >>= 30;
            cg += (int64_t)q * f4 + (int64_t)r * g4; int32_t ng3 = (int32_t)(cg & MASK30); cg >>= 30;
            f0 = nf0; f1 = nf1; f2 = nf2; f3 = nf3; f4 = (int32_t)cf;
            g0 = ng0; g1 = ng1; g2 = ng2; g3 = ng3; g4 = (int32_t)cg;
        }

        {
            int32_t sd = d4 >> 31;
            int32_t se = e4 >> 31;
            int32_t md = (u & sd) + (v & se);
            int32_t me = (q & sd) + (r & se);
            int64_t cd = (int64_t)u * d0 + (int64_t)v * e0;
            int64_t ce = (int64_t)q * d0 + (int64_t)r * e0;
            md -= (int32_t)(((p_inv30 * (uint32_t)cd) + (uint32_t)md) & MASK30);
            me -= (int32_t)(((p_inv30 * (uint32_t)ce) + (uint32_t)me) & MASK30);
            cd = (cd + (int64_t)p0 * md) >> 30;
            ce = (ce + (int64_t)p0 * me) >> 30;
            cd += (int64_t)u * d1 + (int64_t)v * e1 + (int64_t)p1 * md; int32_t nd0 = (int32_t)(cd & MASK30); cd >>= 30;
            ce += (int64_t)q * d1 + (int64_t)r * e1 + (int64_t)p1 * me; int32_t ne0 = (int32_t)(ce & MASK30); ce >>= 30;
            cd += (int64_t)u * d2 + (int64_t)v * e2 + (int64_t)p2 * md; int32_t nd1 = (int32_t)(cd & MASK30); cd >>= 30;
            ce += (int64_t)q * d2 + (int64_t)r * e2 + (int64_t)p2 * me; int32_t ne1 = (int32_t)(ce & MASK30); ce >>= 30;
            cd += (int64_t)u * d3 + (int64_t)v * e3 + (int64_t)p3 * md; int32_t nd2 = (int32_t)(cd & MASK30); cd >>= 30;
            ce += (int64_t)q * d3 + (int64_t)r * e3 + (int64_t)p3 * me; int32_t ne2 = (int32_t)(ce & MASK30); ce >>= 30;
            cd += (int64_t)u * d4 + (int64_t)v * e4 + (int64_t)p4 * md; int32_t nd3 = (int32_t)(cd & MASK30); cd >>= 30;
            ce += (int64_t)q * d4 + (int64_t)r * e4 + (int64_t)p4 * me; int32_t ne3 = (int32_t)(ce & MASK30); ce >>= 30;
            d0 = nd0; d1 = nd1; d2 = nd2; d3 = nd3; d4 = (int32_t)cd;
            e0 = ne0; e1 = ne1; e2 = ne2; e3 = ne3; e4 = (int32_t)ce;
        }
    }

    if (f4 < 0) {
        int64_t t = -(int64_t)d0; d0 = (int32_t)(t & MASK30); t >>= 30;
        t -= (int64_t)d1;         d1 = (int32_t)(t & MASK30); t >>= 30;
        t -= (int64_t)d2;         d2 = (int32_t)(t & MASK30); t >>= 30;
        t -= (int64_t)d3;         d3 = (int32_t)(t & MASK30); t >>= 30;
        t -= (int64_t)d4;         d4 = (int32_t)t;
    }

    for (int k = 0; k < 2; k++) {
        if (d4 < 0) {
            int64_t t = (int64_t)d0 + p0; d0 = (int32_t)(t & MASK30); t >>= 30;
            t += (int64_t)d1 + p1;        d1 = (int32_t)(t & MASK30); t >>= 30;
            t += (int64_t)d2 + p2;        d2 = (int32_t)(t & MASK30); t >>= 30;
            t += (int64_t)d3 + p3;        d3 = (int32_t)(t & MASK30); t >>= 30;
            t += (int64_t)d4 + p4;        d4 = (int32_t)t;
        }
    }
    u140m d_u = {{(uint32_t)d0, (uint32_t)d1, (uint32_t)d2, (uint32_t)d3, (uint32_t)d4}};
    if (u140_ge(d_u, p)) d_u = u150_sub(d_u, p);
    return d_u;
}

/* ==========================================================================
 * 4-LIMB (128-bit) SPECIALIZATION: p < 2^127, n < 2^128
 * ========================================================================== */

__device__ __forceinline__ u128m load4(const uint32_t * __restrict__ buf, uint32_t idx) {
    uint4 v = reinterpret_cast<const uint4 *>(buf)[idx];
    u128m r = {{v.x, v.y, v.z, v.w}};
    return r;
}

__device__ __forceinline__ void store4(uint32_t * __restrict__ buf, uint32_t idx, u128m x) {
    uint4 v;
    v.x = x.v[0]; v.y = x.v[1]; v.z = x.v[2]; v.w = x.v[3];
    reinterpret_cast<uint4 *>(buf)[idx] = v;
}

__device__ __forceinline__ u192m u128_to_u192(u128m a) {
    u192m r = {{a.v[0], a.v[1], a.v[2], a.v[3], 0u, 0u}};
    return r;
}

__device__ __forceinline__ u128m u192_to_u128(u192m a) {
    u128m r = {{a.v[0], a.v[1], a.v[2], a.v[3]}};
    return r;
}

__device__ __forceinline__ u128m u128_to_u120(u128m a) {
    u128m r;
    r.v[0] = a.v[0] & MASK30;
    r.v[1] = ((a.v[0] >> 30) | (a.v[1] << 2)) & MASK30;
    r.v[2] = ((a.v[1] >> 28) | (a.v[2] << 4)) & MASK30;
    r.v[3] = ((a.v[2] >> 26) | (a.v[3] << 6)) & MASK30;
    return r;
}

__device__ __forceinline__ u128m u120_to_u128(u128m a) {
    u128m r;
    r.v[0] = a.v[0] | (a.v[1] << 30);
    r.v[1] = (a.v[1] >> 2) | (a.v[2] << 28);
    r.v[2] = (a.v[2] >> 4) | (a.v[3] << 26);
    r.v[3] = (a.v[3] >> 6);
    return r;
}

__device__ __forceinline__ u140m u128_to_u150(u128m a) {
    u140m r;
    r.v[0] = a.v[0] & MASK30;
    r.v[1] = ((a.v[0] >> 30) | (a.v[1] << 2)) & MASK30;
    r.v[2] = ((a.v[1] >> 28) | (a.v[2] << 4)) & MASK30;
    r.v[3] = ((a.v[2] >> 26) | (a.v[3] << 6)) & MASK30;
    r.v[4] = (a.v[3] >> 24);
    return r;
}

__device__ __forceinline__ u128m u150_to_u128(u140m a) {
    u128m r;
    r.v[0] = a.v[0] | (a.v[1] << 30);
    r.v[1] = (a.v[1] >> 2) | (a.v[2] << 28);
    r.v[2] = (a.v[2] >> 4) | (a.v[3] << 26);
    r.v[3] = (a.v[3] >> 6) | (a.v[4] << 24);
    return r;
}

__device__ __forceinline__ bool u128_is_zero(u128m a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0u;
}

#ifdef __CUDA_ARCH__
__device__ __forceinline__ u128m mod_add4(u128m a, u128m b, u128m m) {
    uint32_t s0, s1, s2, s3, carry;
    asm("add.cc.u32  %0, %5, %9;\n\t"
        "addc.cc.u32 %1, %6, %10;\n\t"
        "addc.cc.u32 %2, %7, %11;\n\t"
        "addc.cc.u32 %3, %8, %12;\n\t"
        "addc.u32    %4, 0, 0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=r"(carry)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
          "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]));
    uint32_t d0, d1, d2, d3, borrow;
    asm("sub.cc.u32  %0, %5, %9;\n\t"
        "subc.cc.u32 %1, %6, %10;\n\t"
        "subc.cc.u32 %2, %7, %11;\n\t"
        "subc.cc.u32 %3, %8, %12;\n\t"
        "subc.u32    %4, %13, 0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=r"(borrow)
        : "r"(s0), "r"(s1), "r"(s2), "r"(s3),
          "r"(m.v[0]), "r"(m.v[1]), "r"(m.v[2]), "r"(m.v[3]), "r"(carry));
    bool take_d = (borrow == 0u);
    u128m res = {{take_d ? d0 : s0, take_d ? d1 : s1, take_d ? d2 : s2, take_d ? d3 : s3}};
    return res;
}

__device__ __forceinline__ u128m mod_sub4(u128m a, u128m b, u128m m) {
    uint32_t d0, d1, d2, d3, borrow;
    asm("sub.cc.u32  %0, %5, %9;\n\t"
        "subc.cc.u32 %1, %6, %10;\n\t"
        "subc.cc.u32 %2, %7, %11;\n\t"
        "subc.cc.u32 %3, %8, %12;\n\t"
        "subc.u32    %4, 0, 0;\n\t"
        : "=&r"(d0), "=&r"(d1), "=&r"(d2), "=&r"(d3), "=r"(borrow)
        : "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]),
          "r"(b.v[0]), "r"(b.v[1]), "r"(b.v[2]), "r"(b.v[3]));
    uint32_t r0, r1, r2, r3;
    asm("add.cc.u32  %0, %4, %8;\n\t"
        "addc.cc.u32 %1, %5, %9;\n\t"
        "addc.cc.u32 %2, %6, %10;\n\t"
        "addc.u32    %3, %7, %11;\n\t"
        : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=r"(r3)
        : "r"(d0), "r"(d1), "r"(d2), "r"(d3),
          "r"(m.v[0] & borrow), "r"(m.v[1] & borrow), "r"(m.v[2] & borrow), "r"(m.v[3] & borrow));
    u128m res = {{r0, r1, r2, r3}};
    return res;
}

__device__ __forceinline__ u128m mont_mul4(u128m a, u128m b, u128m p, uint32_t n0inv32) {
    uint32_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t bi = b.v[i];
        uint32_t c;
        asm("{\n\t"
            ".reg .u32 _t0, _t1, _t2, _t3, _t4, _c;\n\t"
            "mad.lo.cc.u32  _t0, %11, %15, %6;\n\t"
            "madc.lo.cc.u32 _t1, %12, %15, %7;\n\t"
            "madc.lo.cc.u32 _t2, %13, %15, %8;\n\t"
            "madc.lo.cc.u32 _t3, %14, %15, %9;\n\t"
            "addc.cc.u32    _t4, %10, 0;\n\t"
            "addc.u32       _c,  0, 0;\n\t"
            "mad.hi.cc.u32  _t1, %11, %15, _t1;\n\t"
            "madc.hi.cc.u32 _t2, %12, %15, _t2;\n\t"
            "madc.hi.cc.u32 _t3, %13, %15, _t3;\n\t"
            "madc.hi.cc.u32 _t4, %14, %15, _t4;\n\t"
            "addc.u32       _c,  _c, 0;\n\t"
            "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2;\n\t"
            "mov.u32 %3, _t3; mov.u32 %4, _t4; mov.u32 %5, _c;\n\t"
            "}"
            : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3), "=r"(t4), "=r"(c)
            : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4),
              "r"(a.v[0]), "r"(a.v[1]), "r"(a.v[2]), "r"(a.v[3]), "r"(bi));
        uint32_t m = t0 * n0inv32;
        asm("{\n\t"
            ".reg .u32 _t0, _t1, _t2, _t3, _t4, _c;\n\t"
            "mad.lo.cc.u32  _t0, %12, %16, %6;\n\t"
            "madc.lo.cc.u32 _t1, %13, %16, %7;\n\t"
            "madc.lo.cc.u32 _t2, %14, %16, %8;\n\t"
            "madc.lo.cc.u32 _t3, %15, %16, %9;\n\t"
            "addc.cc.u32    _t4, %10, 0;\n\t"
            "addc.u32       _c,  %11, 0;\n\t"
            "mad.hi.cc.u32  _t1, %12, %16, _t1;\n\t"
            "madc.hi.cc.u32 _t2, %13, %16, _t2;\n\t"
            "madc.hi.cc.u32 _t3, %14, %16, _t3;\n\t"
            "madc.hi.cc.u32 _t4, %15, %16, _t4;\n\t"
            "addc.u32       _c,  _c, 0;\n\t"
            "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2;\n\t"
            "mov.u32 %3, _t3; mov.u32 %4, _t4; mov.u32 %5, _c;\n\t"
            "}"
            : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3), "=r"(t4), "=r"(c)
            : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4), "r"(c),
              "r"(p.v[0]), "r"(p.v[1]), "r"(p.v[2]), "r"(p.v[3]), "r"(m));
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = c;
    }
    uint32_t s0, s1, s2, s3, borrow;
    asm("sub.cc.u32  %0, %5, %9;\n\t"
        "subc.cc.u32 %1, %6, %10;\n\t"
        "subc.cc.u32 %2, %7, %11;\n\t"
        "subc.cc.u32 %3, %8, %12;\n\t"
        "subc.u32    %4, 0, 0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=r"(borrow)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3),
          "r"(p.v[0]), "r"(p.v[1]), "r"(p.v[2]), "r"(p.v[3]));
    u128m res = {{borrow ? t0 : s0, borrow ? t1 : s1, borrow ? t2 : s2, borrow ? t3 : s3}};
    return res;
}

__device__ __forceinline__ u128m mont_sqr4(u128m a, u128m p, uint32_t n0inv32) {
    uint32_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3];
    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm("{\n\t"
        ".reg .u32 _r0, _r1, _r2, _r3, _r4, _r5, _r6, _r7;\n\t"
        "mul.lo.u32     _r1, %8, %9;\n\t"
        "mul.hi.u32     _r2, %8, %9;\n\t"
        "mad.lo.cc.u32  _r2, %8, %10, _r2;\n\t"
        "madc.hi.u32    _r3, %8, %10, 0;\n\t"
        "mad.lo.cc.u32  _r3, %8, %11, _r3;\n\t"
        "madc.hi.u32    _r4, %8, %11, 0;\n\t"
        "mad.lo.cc.u32  _r3, %9, %10, _r3;\n\t"
        "madc.hi.cc.u32 _r4, %9, %10, _r4;\n\t"
        "addc.u32       _r5, 0, 0;\n\t"
        "mad.lo.cc.u32  _r4, %9, %11, _r4;\n\t"
        "madc.hi.u32    _r5, %9, %11, _r5;\n\t"
        "mad.lo.cc.u32  _r5, %10, %11, _r5;\n\t"
        "madc.hi.u32    _r6, %10, %11, 0;\n\t"
        "add.cc.u32     _r1, _r1, _r1;\n\t"
        "addc.cc.u32    _r2, _r2, _r2;\n\t"
        "addc.cc.u32    _r3, _r3, _r3;\n\t"
        "addc.cc.u32    _r4, _r4, _r4;\n\t"
        "addc.cc.u32    _r5, _r5, _r5;\n\t"
        "addc.cc.u32    _r6, _r6, _r6;\n\t"
        "addc.u32       _r7, 0, 0;\n\t"
        "mul.lo.u32     _r0, %8, %8;\n\t"
        "mad.hi.cc.u32  _r1, %8, %8, _r1;\n\t"
        "madc.lo.cc.u32 _r2, %9, %9, _r2;\n\t"
        "madc.hi.cc.u32 _r3, %9, %9, _r3;\n\t"
        "madc.lo.cc.u32 _r4, %10, %10, _r4;\n\t"
        "madc.hi.cc.u32 _r5, %10, %10, _r5;\n\t"
        "madc.lo.cc.u32 _r6, %11, %11, _r6;\n\t"
        "madc.hi.u32    _r7, %11, %11, _r7;\n\t"
        "mov.u32 %0, _r0; mov.u32 %1, _r1; mov.u32 %2, _r2; mov.u32 %3, _r3;\n\t"
        "mov.u32 %4, _r4; mov.u32 %5, _r5; mov.u32 %6, _r6; mov.u32 %7, _r7;\n\t"
        "}"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3));
    uint32_t c_hi = 0u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t m = r0 * n0inv32;
        uint32_t c;
        asm("{\n\t"
            ".reg .u32 _t0, _t1, _t2, _t3, _t4, _c;\n\t"
            "mad.lo.cc.u32  _t0, %11, %15, %6;\n\t"
            "madc.lo.cc.u32 _t1, %12, %15, %7;\n\t"
            "madc.lo.cc.u32 _t2, %13, %15, %8;\n\t"
            "madc.lo.cc.u32 _t3, %14, %15, %9;\n\t"
            "addc.cc.u32    _t4, %10, 0;\n\t"
            "addc.u32       _c,  0, 0;\n\t"
            "mad.hi.cc.u32  _t1, %11, %15, _t1;\n\t"
            "madc.hi.cc.u32 _t2, %12, %15, _t2;\n\t"
            "madc.hi.cc.u32 _t3, %13, %15, _t3;\n\t"
            "madc.hi.cc.u32 _t4, %14, %15, _t4;\n\t"
            "addc.u32       _c,  _c, 0;\n\t"
            "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2;\n\t"
            "mov.u32 %3, _t3; mov.u32 %4, _t4; mov.u32 %5, _c;\n\t"
            "}"
            : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(c)
            : "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(r4),
              "r"(p.v[0]), "r"(p.v[1]), "r"(p.v[2]), "r"(p.v[3]), "r"(m));
        asm("{\n\t"
            ".reg .u32 _u0, _u1, _u2, _u3;\n\t"
            "add.cc.u32  _u0, %4, %8;\n\t"
            "addc.cc.u32 _u1, %5, 0;\n\t"
            "addc.cc.u32 _u2, %6, 0;\n\t"
            "addc.u32    _u3, %7, 0;\n\t"
            "mov.u32 %0, _u0; mov.u32 %1, _u1; mov.u32 %2, _u2; mov.u32 %3, _u3;\n\t"
            "}"
            : "=r"(r5), "=r"(r6), "=r"(r7), "=r"(c_hi)
            : "r"(r5), "r"(r6), "r"(r7), "r"(c_hi), "r"(c));
        r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7; r7 = c_hi; c_hi = 0u;
    }
    uint32_t s0, s1, s2, s3, borrow;
    asm("sub.cc.u32  %0, %5, %9;\n\t"
        "subc.cc.u32 %1, %6, %10;\n\t"
        "subc.cc.u32 %2, %7, %11;\n\t"
        "subc.cc.u32 %3, %8, %12;\n\t"
        "subc.u32    %4, 0, 0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=r"(borrow)
        : "r"(r0), "r"(r1), "r"(r2), "r"(r3),
          "r"(p.v[0]), "r"(p.v[1]), "r"(p.v[2]), "r"(p.v[3]));
    u128m res = {{borrow ? r0 : s0, borrow ? r1 : s1, borrow ? r2 : s2, borrow ? r3 : s3}};
    return res;
}

__device__ __forceinline__ u128m mont_reduce4(u128m a, u128m p, uint32_t n0inv32) {
    uint32_t t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t m = t0 * n0inv32;
        uint32_t c;
        asm("{\n\t"
            ".reg .u32 _t0, _t1, _t2, _t3, _t4, _c;\n\t"
            "mad.lo.cc.u32  _t0, %11, %15, %6;\n\t"
            "madc.lo.cc.u32 _t1, %12, %15, %7;\n\t"
            "madc.lo.cc.u32 _t2, %13, %15, %8;\n\t"
            "madc.lo.cc.u32 _t3, %14, %15, %9;\n\t"
            "addc.cc.u32    _t4, %10, 0;\n\t"
            "addc.u32       _c,  0, 0;\n\t"
            "mad.hi.cc.u32  _t1, %11, %15, _t1;\n\t"
            "madc.hi.cc.u32 _t2, %12, %15, _t2;\n\t"
            "madc.hi.cc.u32 _t3, %13, %15, _t3;\n\t"
            "madc.hi.cc.u32 _t4, %14, %15, _t4;\n\t"
            "addc.u32       _c,  _c, 0;\n\t"
            "mov.u32 %0, _t0; mov.u32 %1, _t1; mov.u32 %2, _t2;\n\t"
            "mov.u32 %3, _t3; mov.u32 %4, _t4; mov.u32 %5, _c;\n\t"
            "}"
            : "=r"(t0), "=r"(t1), "=r"(t2), "=r"(t3), "=r"(t4), "=r"(c)
            : "r"(t0), "r"(t1), "r"(t2), "r"(t3), "r"(t4),
              "r"(p.v[0]), "r"(p.v[1]), "r"(p.v[2]), "r"(p.v[3]), "r"(m));
        t0 = t1; t1 = t2; t2 = t3; t3 = t4; t4 = c;
    }
    uint32_t s0, s1, s2, s3, borrow;
    asm("sub.cc.u32  %0, %5, %9;\n\t"
        "subc.cc.u32 %1, %6, %10;\n\t"
        "subc.cc.u32 %2, %7, %11;\n\t"
        "subc.cc.u32 %3, %8, %12;\n\t"
        "subc.u32    %4, 0, 0;\n\t"
        : "=&r"(s0), "=&r"(s1), "=&r"(s2), "=&r"(s3), "=r"(borrow)
        : "r"(t0), "r"(t1), "r"(t2), "r"(t3),
          "r"(p.v[0]), "r"(p.v[1]), "r"(p.v[2]), "r"(p.v[3]));
    u128m res = {{borrow ? t0 : s0, borrow ? t1 : s1, borrow ? t2 : s2, borrow ? t3 : s3}};
    return res;
}
#else
__device__ __forceinline__ bool u128_ge(u128m a, u128m b) {
    if (a.v[3] != b.v[3]) return a.v[3] > b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] > b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] > b.v[1];
    return a.v[0] >= b.v[0];
}
__device__ __forceinline__ u128m u128_add_carry(u128m a, u128m b, uint32_t &carry_out) {
    u128m r;
    uint64_t c = (uint64_t)a.v[0] + (uint64_t)b.v[0]; r.v[0] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a.v[1] + (uint64_t)b.v[1];         r.v[1] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a.v[2] + (uint64_t)b.v[2];         r.v[2] = (uint32_t)c; c >>= 32;
    c += (uint64_t)a.v[3] + (uint64_t)b.v[3];         r.v[3] = (uint32_t)c;
    carry_out = (uint32_t)(c >> 32);
    return r;
}
__device__ __forceinline__ u128m u128_sub_raw(u128m a, u128m b) {
    u128m r;
    uint64_t bw = 0ULL;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint64_t diff = (uint64_t)a.v[i] - (uint64_t)b.v[i] - bw;
        r.v[i] = (uint32_t)diff;
        bw = (diff >> 63) & 1ULL;
    }
    return r;
}
__device__ __forceinline__ u128m mod_add4(u128m a, u128m b, u128m m) {
    uint32_t carry = 0u;
    u128m s = u128_add_carry(a, b, carry);
    return (carry != 0u || u128_ge(s, m)) ? u128_sub_raw(s, m) : s;
}
__device__ __forceinline__ u128m mod_sub4(u128m a, u128m b, u128m m) {
    if (u128_ge(a, b)) return u128_sub_raw(a, b);
    uint32_t unused = 0u;
    return u128_sub_raw(u128_add_carry(a, m, unused), b);
}
__device__ __forceinline__ u128m mont_mul4(u128m a, u128m b, u128m p, uint32_t n0inv32) {
    uint32_t t0 = 0u, t1 = 0u, t2 = 0u, t3 = 0u, t4 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t bi = b.v[i];
        uint64_t prod, c;
        prod = (uint64_t)a.v[0] * bi + t0;      t0 = (uint32_t)prod; c = prod >> 32;
        prod = (uint64_t)a.v[1] * bi + t1 + c;  t1 = (uint32_t)prod; c = prod >> 32;
        prod = (uint64_t)a.v[2] * bi + t2 + c;  t2 = (uint32_t)prod; c = prod >> 32;
        prod = (uint64_t)a.v[3] * bi + t3 + c;  t3 = (uint32_t)prod; c = prod >> 32;
        uint64_t s = (uint64_t)t4 + c; t4 = (uint32_t)s; uint32_t t5 = (uint32_t)(s >> 32);
        uint32_t m = t0 * n0inv32;
        prod = (uint64_t)m * p.v[0] + t0;       c = prod >> 32;
        prod = (uint64_t)m * p.v[1] + t1 + c;   t0 = (uint32_t)prod; c = prod >> 32;
        prod = (uint64_t)m * p.v[2] + t2 + c;   t1 = (uint32_t)prod; c = prod >> 32;
        prod = (uint64_t)m * p.v[3] + t3 + c;   t2 = (uint32_t)prod; c = prod >> 32;
        s = (uint64_t)t4 + c; t3 = (uint32_t)s; t4 = t5 + (uint32_t)(s >> 32);
    }
    u128m res = {{t0, t1, t2, t3}};
    return u128_ge(res, p) ? u128_sub_raw(res, p) : res;
}
__device__ __forceinline__ u128m mont_sqr4(u128m a, u128m p, uint32_t n0inv32) {
    return mont_mul4(a, a, p, n0inv32);
}
__device__ __forceinline__ u128m mont_reduce4(u128m a, u128m p, uint32_t n0inv32) {
    uint32_t t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = 0u;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint32_t m = t0 * n0inv32;
        uint64_t prod, c;
        prod = (uint64_t)m * p.v[0] + t0;       c = prod >> 32;
        prod = (uint64_t)m * p.v[1] + t1 + c;   t0 = (uint32_t)prod; c = prod >> 32;
        prod = (uint64_t)m * p.v[2] + t2 + c;   t1 = (uint32_t)prod; c = prod >> 32;
        prod = (uint64_t)m * p.v[3] + t3 + c;   t2 = (uint32_t)prod; c = prod >> 32;
        uint64_t s = (uint64_t)t4 + c; t3 = (uint32_t)s; t4 = (uint32_t)(s >> 32);
    }
    u128m res = {{t0, t1, t2, t3}};
    return u128_ge(res, p) ? u128_sub_raw(res, p) : res;
}
#endif

__device__ __forceinline__ u128m mont_inv4_divsteps(u128m x_m, u128m p, u128m r3_m, uint32_t n0inv32, uint32_t p_bits) {
    u128m d_u;
    if (p_bits < 118u) {
        u128m p30 = u128_to_u120(p);
        u128m x30 = u128_to_u120(x_m);
        u128m d30 = divsteps30_4limb(x30, p30, n0inv32 & MASK30, p_bits);
        d_u = u120_to_u128(d30);
    } else {
        u140m p30 = u128_to_u150(p);
        u140m x30 = u128_to_u150(x_m);
        u140m d30 = divsteps30_5limb(x30, p30, n0inv32 & MASK30, p_bits);
        d_u = u150_to_u128(d30);
    }
    return mont_mul4(d_u, r3_m, p, n0inv32);
}

__device__ __forceinline__ uint32_t branch_index4(u128m x_norm, uint32_t w, uint32_t r_mask) {
    uint64_t lo = ((uint64_t)x_norm.v[1] << 32) | (uint64_t)x_norm.v[0];
    uint64_t hi = ((uint64_t)x_norm.v[3] << 32) | (uint64_t)x_norm.v[2];
    uint64_t shifted = (w == 0u) ? lo : ((w < 64u) ? ((lo >> w) | (hi << (64u - w))) : (hi >> (w - 64u)));
    return (uint32_t)(shifted & (uint64_t)r_mask);
}

__device__ __forceinline__ bool is_dp4(u128m x_norm, uint64_t dp_mask) {
    uint64_t lo = ((uint64_t)x_norm.v[1] << 32) | (uint64_t)x_norm.v[0];
    return (lo & dp_mask) == 0ULL;
}

template <bool USE_SH_PREF>
__global__ __launch_bounds__(WALK_BLOCK_SIZE, 5)
void rhonet_walk_kernel_4x32(
    const CudaCurveParams params,
    const TableEntry4 * __restrict__ g_table,
    uint32_t * __restrict__ x_m_buf,
    uint32_t * __restrict__ y_m_buf,
    uint32_t * __restrict__ a_buf,
    uint32_t * __restrict__ b_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint8_t * __restrict__ active_buf,
    uint8_t * __restrict__ branch_buf,
    uint32_t * __restrict__ pref_buf,
    WalkEvent * __restrict__ events,
    RunCounters * __restrict__ counters
) {
    extern __shared__ uint32_t smem[];
    const uint32_t table_len = params.r_mask + 1u;
    TableEntry4 *sh_table = (TableEntry4 *)smem;
    for (uint32_t k = threadIdx.x; k < table_len; k += blockDim.x) {
        sh_table[k] = g_table[k];
    }
    __syncthreads();

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nthreads = params.num_threads;
    if (tid >= nthreads) return;

    const uint32_t B = params.batch_per_thread;
    uint32_t *sh_pref = (uint32_t *)(sh_table + table_len);

    const u128m p = u192_to_u128(params.p);
    const u128m n = u192_to_u128(params.n);
    const u128m one_m = u192_to_u128(params.one_m);
    const u128m r3_m = u192_to_u128(params.r3_m);
    const uint32_t n0inv32 = params.n0inv32;
    const uint32_t p_bits = params.p_bits;
    const uint32_t w = params.w;
    const uint32_t r_mask = params.r_mask;
    const uint64_t v_mask = params.v_mask;
    const uint64_t dp_mask = params.dp_mask;
    const uint64_t max_len = params.max_len;
    const uint32_t num_steps = params.num_steps;
    const uint32_t max_events = params.max_events;

    const bool use_reg_active = (B <= 32u);
    const uint32_t full_mask = (B >= 32u) ? 0xffffffffu : ((1u << B) - 1u);
    uint32_t active_mask = 0u;
    uint64_t safe_steps = (uint64_t)num_steps + 1ULL;
    const uint64_t cp_period = v_mask + 1ULL;

    for (uint32_t i = 0u; i < B; i++) {
        uint32_t idx = i * nthreads + tid;
        if (active_buf[idx] != 0u) {
            if (use_reg_active) active_mask |= (1u << i);
            uint64_t st = steps_buf[idx];
            uint64_t next_cp = cp_period - (st & v_mask);
            uint64_t dist_max = (st < max_len) ? (max_len - st) : 1ULL;
            uint64_t dist = next_cp < dist_max ? next_cp : dist_max;
            if (dist < safe_steps) safe_steps = dist;
        }
    }

    unsigned long long local_steps = 0ULL;
    uint32_t deferred_steps = 0u;

    for (uint32_t s = 0u; s < num_steps; s++) {
        if (use_reg_active && active_mask == 0u) break;

        const bool fast_step = ((uint64_t)(s + 1u) < safe_steps);
        const bool all_act = use_reg_active && (active_mask == full_mask);

        if (!fast_step && deferred_steps > 0u) {
            for (uint32_t i = 0u; i < B; i++) {
                uint32_t idx = i * nthreads + tid;
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (active_buf[idx] != 0u);
                if (is_act) steps_buf[idx] += (uint64_t)deferred_steps;
            }
            deferred_steps = 0u;
        }

        u128m acc = one_m;
        bool any_active = all_act;

        for (uint32_t i = 0u; i < B; i++) {
            uint32_t idx = i * nthreads + tid;
            if (!all_act) {
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (active_buf[idx] != 0u);
                if (!is_act) {
                    if (i + 1u < B) {
                        if constexpr (USE_SH_PREF) {
                            uint32_t sb = i * 4u * blockDim.x + threadIdx.x;
                            sh_pref[sb] = acc.v[0];
                            sh_pref[sb + blockDim.x] = acc.v[1];
                            sh_pref[sb + 2u * blockDim.x] = acc.v[2];
                            sh_pref[sb + 3u * blockDim.x] = acc.v[3];
                        } else {
                            store4(pref_buf, idx, acc);
                        }
                    }
                    continue;
                }
                any_active = true;
            }
            uint32_t j = (uint32_t)branch_buf[idx];
            u128m x1_m = load4(x_m_buf, idx);
            u128m rx_m = sh_table[j].rx_m;
            u128m d = mod_sub4(rx_m, x1_m, p);
            if (!u128_is_zero(d)) {
                acc = mont_mul4(acc, d, p, n0inv32);
            }
            if (i + 1u < B) {
                if constexpr (USE_SH_PREF) {
                    uint32_t sb = i * 4u * blockDim.x + threadIdx.x;
                    sh_pref[sb] = acc.v[0];
                    sh_pref[sb + blockDim.x] = acc.v[1];
                    sh_pref[sb + 2u * blockDim.x] = acc.v[2];
                    sh_pref[sb + 3u * blockDim.x] = acc.v[3];
                } else {
                    store4(pref_buf, idx, acc);
                }
            }
        }

        if (!any_active) break;

        u128m inv = mont_inv4_divsteps(acc, p, r3_m, n0inv32, p_bits);

        for (int i = (int)B - 1; i >= 0; i--) {
            uint32_t idx = (uint32_t)i * nthreads + tid;
            if (!all_act) {
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (active_buf[idx] != 0u);
                if (!is_act) continue;
            }

            uint32_t j = (uint32_t)branch_buf[idx];
            u128m x1_m = load4(x_m_buf, idx);
            u128m rx_m = sh_table[j].rx_m;
            u128m d = mod_sub4(rx_m, x1_m, p);

            u128m di;
            if (i > 0) {
                u128m prev_pref;
                if constexpr (USE_SH_PREF) {
                    uint32_t sb = (uint32_t)(i - 1) * 4u * blockDim.x + threadIdx.x;
                    prev_pref.v[0] = sh_pref[sb];
                    prev_pref.v[1] = sh_pref[sb + blockDim.x];
                    prev_pref.v[2] = sh_pref[sb + 2u * blockDim.x];
                    prev_pref.v[3] = sh_pref[sb + 3u * blockDim.x];
                } else {
                    prev_pref = load4(pref_buf, (uint32_t)(i - 1) * nthreads + tid);
                }
                di = mont_mul4(inv, prev_pref, p, n0inv32);
                if (!u128_is_zero(d)) {
                    inv = mont_mul4(inv, d, p, n0inv32);
                }
            } else {
                di = inv;
            }

            if (u128_is_zero(d)) {
                if (use_reg_active) active_mask &= ~(1u << i);
                active_buf[idx] = 0u;
                uint64_t cur_st = steps_buf[idx] + (uint64_t)deferred_steps;
                steps_buf[idx] = cur_st;
                local_steps++;
                unsigned long long slot = atomicAdd(&counters->ev_count, 1ULL);
                if (slot < (unsigned long long)max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_ABANDONED;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = cur_st;
                    events[slot].a = u128_to_u192(load4(a_buf, idx));
                    events[slot].b = u128_to_u192(load4(b_buf, idx));
                    events[slot].x = u128_to_u192(mont_reduce4(x1_m, p, n0inv32));
                    events[slot].y = u128_to_u192(mont_reduce4(load4(y_m_buf, idx), p, n0inv32));
                } else {
                    atomicExch(&counters->overflow, 1u);
                }
                continue;
            }

            u128m y1_m = load4(y_m_buf, idx);
            u128m ry_m = sh_table[j].ry_m;

            u128m dy_m = mod_sub4(ry_m, y1_m, p);
            u128m lam_m = mont_mul4(dy_m, di, p, n0inv32);
            u128m lam2_m = mont_sqr4(lam_m, p, n0inv32);
            u128m x3_m = mod_sub4(mod_sub4(lam2_m, x1_m, p), rx_m, p);
            u128m y3_m = mod_sub4(mont_mul4(lam_m, mod_sub4(x1_m, x3_m, p), p, n0inv32), y1_m, p);

            u128m x3_norm = mont_reduce4(x3_m, p, n0inv32);
            u128m a_new = mod_add4(load4(a_buf, idx), sh_table[j].cj, n);
            u128m b_new = mod_add4(load4(b_buf, idx), sh_table[j].dj, n);

            store4(x_m_buf, idx, x3_m);
            store4(y_m_buf, idx, y3_m);
            store4(a_buf, idx, a_new);
            store4(b_buf, idx, b_new);
            branch_buf[idx] = (uint8_t)branch_index4(x3_norm, w, r_mask);
            local_steps++;

            bool hit_dp = is_dp4(x3_norm, dp_mask);
            if (fast_step) {
                if (hit_dp) {
                    if (use_reg_active) active_mask &= ~(1u << i);
                    active_buf[idx] = 0u;
                    uint64_t steps_new = steps_buf[idx] + (uint64_t)deferred_steps + 1ULL;
                    steps_buf[idx] = steps_new;
                    unsigned long long slot = atomicAdd(&counters->ev_count, 1ULL);
                    if (slot < (unsigned long long)max_events) {
                        events[slot].walk_idx = idx;
                        events[slot].kind = EVENT_DP;
                        events[slot].t = t_buf[idx];
                        events[slot].steps = steps_new;
                        events[slot].a = u128_to_u192(a_new);
                        events[slot].b = u128_to_u192(b_new);
                        events[slot].x = u128_to_u192(x3_norm);
                        events[slot].y = u128_to_u192(mont_reduce4(y3_m, p, n0inv32));
                    } else {
                        atomicExch(&counters->overflow, 1u);
                    }
                }
            } else {
                uint64_t steps_new = steps_buf[idx] + 1ULL;
                steps_buf[idx] = steps_new;
                bool hit_cp = (steps_new & v_mask) == 0ULL;
                if (hit_dp || steps_new >= max_len || hit_cp) {
                    uint32_t kind = hit_dp ? EVENT_DP : (steps_new >= max_len ? EVENT_ABANDONED : EVENT_CHECKPOINT);
                    if (kind != EVENT_CHECKPOINT) {
                        if (use_reg_active) active_mask &= ~(1u << i);
                        active_buf[idx] = 0u;
                    }
                    unsigned long long slot = atomicAdd(&counters->ev_count, 1ULL);
                    if (slot < (unsigned long long)max_events) {
                        events[slot].walk_idx = idx;
                        events[slot].kind = kind;
                        events[slot].t = t_buf[idx];
                        events[slot].steps = steps_new;
                        events[slot].a = u128_to_u192(a_new);
                        events[slot].b = u128_to_u192(b_new);
                        events[slot].x = u128_to_u192(x3_norm);
                        events[slot].y = u128_to_u192(mont_reduce4(y3_m, p, n0inv32));
                    } else {
                        atomicExch(&counters->overflow, 1u);
                    }
                }
            }
        }
        if (fast_step) deferred_steps++;
    }

    if (deferred_steps > 0u) {
        for (uint32_t i = 0u; i < B; i++) {
            uint32_t idx = i * nthreads + tid;
            bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (active_buf[idx] != 0u);
            if (is_act) steps_buf[idx] += (uint64_t)deferred_steps;
        }
    }

    if (local_steps > 0ULL) {
        atomicAdd(&counters->steps_total, local_steps);
    }
}

/* ==========================================================================
 * 5-LIMB x 28-BIT DEFERRED-CARRY BRANCHLESS SPECIALIZATION (R = 2^140):
 * Supports odd prime p < 2^136, n < 2^136 (ECCp-131 with 5 bits headroom).
 *
 * Tile-adjacent 32-lane layout: each 32-lane tile is 160 uint32_t (640B):
 *   - words [0..127]: uint4[32] (limbs 0..3, 16-byte aligned LDG.E.128)
 *   - words [128..159]: uint32_t[32] (limb 4, coalesced LDG.E.32)
 * ========================================================================== */

__device__ __forceinline__ u140m load5(const uint32_t * __restrict__ buf, uint32_t idx) {
    uint32_t tile = idx >> 5;
    uint32_t lane = idx & 31u;
    const uint32_t *tbase = buf + tile * 160u;
    uint4 lo = reinterpret_cast<const uint4 *>(tbase)[lane];
    u140m r = {{lo.x, lo.y, lo.z, lo.w, tbase[128u + lane]}};
    return r;
}

__device__ __forceinline__ void store5(uint32_t * __restrict__ buf, uint32_t idx, u140m x) {
    uint32_t tile = idx >> 5;
    uint32_t lane = idx & 31u;
    uint32_t *tbase = buf + tile * 160u;
    uint4 lo;
    lo.x = x.v[0]; lo.y = x.v[1]; lo.z = x.v[2]; lo.w = x.v[3];
    reinterpret_cast<uint4 *>(tbase)[lane] = lo;
    tbase[128u + lane] = x.v[4];
}

__device__ __forceinline__ u140m u192_to_u140(u192m a) {
    u140m r = {{a.v[0], a.v[1], a.v[2], a.v[3], a.v[4]}};
    return r;
}

__device__ __forceinline__ u140m u140_to_u150(u140m a) {
    u140m r;
    r.v[0] = (a.v[0] | (a.v[1] << 28)) & MASK30;
    r.v[1] = ((a.v[1] >> 2) | (a.v[2] << 26)) & MASK30;
    r.v[2] = ((a.v[2] >> 4) | (a.v[3] << 24)) & MASK30;
    r.v[3] = ((a.v[3] >> 6) | (a.v[4] << 22)) & MASK30;
    r.v[4] = (a.v[4] >> 8);
    return r;
}

__device__ __forceinline__ u140m u150_to_u140(u140m a) {
    u140m r;
    r.v[0] = a.v[0] & MASK28;
    r.v[1] = ((a.v[0] >> 28) | (a.v[1] << 2)) & MASK28;
    r.v[2] = ((a.v[1] >> 26) | (a.v[2] << 4)) & MASK28;
    r.v[3] = ((a.v[2] >> 24) | (a.v[3] << 6)) & MASK28;
    r.v[4] = ((a.v[3] >> 22) | (a.v[4] << 8)) & MASK28;
    return r;
}

/* Convert 5x28-bit integer to standard 32-bit little-endian u192m for WalkEvent. */
__device__ __forceinline__ u192m u140_to_u192_packed(u140m a) {
    u192m r;
    r.v[0] = a.v[0] | (a.v[1] << 28);
    r.v[1] = (a.v[1] >> 4) | (a.v[2] << 24);
    r.v[2] = (a.v[2] >> 8) | (a.v[3] << 20);
    r.v[3] = (a.v[3] >> 12) | (a.v[4] << 16);
    r.v[4] = (a.v[4] >> 16);
    r.v[5] = 0u;
    return r;
}

__device__ __forceinline__ bool u140_eq(u140m a, u140m b) {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) | (a.v[2] ^ b.v[2]) |
            (a.v[3] ^ b.v[3]) | (a.v[4] ^ b.v[4])) == 0u;
}

__device__ __forceinline__ u140m u140_add(u140m a, u140m b) {
    u140m r;
    uint32_t c = 0u;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint32_t s = a.v[i] + b.v[i] + c;
        r.v[i] = s & MASK28;
        c = s >> 28;
    }
    return r;
}

/* Branchless: a + p2 - b, for a < 2p, b < 2p -> strictly in [0, 4p) */
__device__ __forceinline__ u140m sub_p2_28(u140m a, u140m b, u140m p2) {
    u140m r;
    int32_t c = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int32_t s = (int32_t)a.v[i] + (int32_t)p2.v[i] - (int32_t)b.v[i] + c;
        r.v[i] = (uint32_t)s & MASK28;
        c = s >> 28;
    }
    return r;
}

/* Branchless: a + p2 - b - c, for a < 2p, b < p, c < p -> strictly in (0, 4p) */
__device__ __forceinline__ u140m sub2_p2_28(u140m a, u140m b, u140m c_val, u140m p2) {
    u140m r;
    int32_t carry = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int32_t s = (int32_t)a.v[i] + (int32_t)p2.v[i] - (int32_t)b.v[i] - (int32_t)c_val.v[i] + carry;
        r.v[i] = (uint32_t)s & MASK28;
        carry = s >> 28;
    }
    return r;
}

__device__ __forceinline__ u140m mod_add28(u140m a, u140m b, u140m m) {
    return u140_sub_if_ge(u140_add(a, b), m);
}

/* Branchless 5x28-bit deferred-carry Montgomery multiplication (R = 2^140).
 * For a, b < 4*p (16*p < 2^140), output is guaranteed < 2*p with no branch. */
__device__ __forceinline__ u140m mont_mul28(u140m a, u140m b, u140m p, uint32_t n0inv28) {
    uint64_t c0 = 0ULL, c1 = 0ULL, c2 = 0ULL, c3 = 0ULL, c4 = 0ULL;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint32_t bi = b.v[i];
        c0 += (uint64_t)a.v[0] * bi;
        c1 += (uint64_t)a.v[1] * bi;
        c2 += (uint64_t)a.v[2] * bi;
        c3 += (uint64_t)a.v[3] * bi;
        c4 += (uint64_t)a.v[4] * bi;

        uint32_t m = ((uint32_t)c0 * n0inv28) & MASK28;
        c0 += (uint64_t)m * p.v[0];
        c1 += (uint64_t)m * p.v[1] + (c0 >> 28);
        c2 += (uint64_t)m * p.v[2];
        c3 += (uint64_t)m * p.v[3];
        c4 += (uint64_t)m * p.v[4];

        c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0ULL;
    }
    u140m res;
    res.v[0] = (uint32_t)c0 & MASK28; c1 += (c0 >> 28);
    res.v[1] = (uint32_t)c1 & MASK28; c2 += (c1 >> 28);
    res.v[2] = (uint32_t)c2 & MASK28; c3 += (c2 >> 28);
    res.v[3] = (uint32_t)c3 & MASK28; c4 += (c3 >> 28);
    res.v[4] = (uint32_t)c4;
    return res;
}

/* Dedicated 5x28-bit deferred-carry squaring (40 muls vs 50 in mont_mul28). */
__device__ __forceinline__ u140m mont_sqr28(u140m a, u140m p, uint32_t n0inv28) {
    uint32_t a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    uint32_t a0_2 = a0 << 1, a1_2 = a1 << 1, a2_2 = a2 << 1, a3_2 = a3 << 1;

    uint64_t c0 = (uint64_t)a0 * a0;
    uint64_t c1 = (uint64_t)a0_2 * a1;
    uint64_t c2 = (uint64_t)a0_2 * a2;
    uint64_t c3 = (uint64_t)a0_2 * a3;
    uint64_t c4 = (uint64_t)a0_2 * a4;
    uint32_t m = ((uint32_t)c0 * n0inv28) & MASK28;
    c0 += (uint64_t)m * p.v[0];
    c1 += (uint64_t)m * p.v[1] + (c0 >> 28);
    c2 += (uint64_t)m * p.v[2];
    c3 += (uint64_t)m * p.v[3];
    c4 += (uint64_t)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0ULL;

    c1 += (uint64_t)a1 * a1;
    c2 += (uint64_t)a1_2 * a2;
    c3 += (uint64_t)a1_2 * a3;
    c4 += (uint64_t)a1_2 * a4;
    m = ((uint32_t)c0 * n0inv28) & MASK28;
    c0 += (uint64_t)m * p.v[0];
    c1 += (uint64_t)m * p.v[1] + (c0 >> 28);
    c2 += (uint64_t)m * p.v[2];
    c3 += (uint64_t)m * p.v[3];
    c4 += (uint64_t)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0ULL;

    c2 += (uint64_t)a2 * a2;
    c3 += (uint64_t)a2_2 * a3;
    c4 += (uint64_t)a2_2 * a4;
    m = ((uint32_t)c0 * n0inv28) & MASK28;
    c0 += (uint64_t)m * p.v[0];
    c1 += (uint64_t)m * p.v[1] + (c0 >> 28);
    c2 += (uint64_t)m * p.v[2];
    c3 += (uint64_t)m * p.v[3];
    c4 += (uint64_t)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0ULL;

    c3 += (uint64_t)a3 * a3;
    c4 += (uint64_t)a3_2 * a4;
    m = ((uint32_t)c0 * n0inv28) & MASK28;
    c0 += (uint64_t)m * p.v[0];
    c1 += (uint64_t)m * p.v[1] + (c0 >> 28);
    c2 += (uint64_t)m * p.v[2];
    c3 += (uint64_t)m * p.v[3];
    c4 += (uint64_t)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0ULL;

    c4 += (uint64_t)a4 * a4;
    m = ((uint32_t)c0 * n0inv28) & MASK28;
    c0 += (uint64_t)m * p.v[0];
    c1 += (uint64_t)m * p.v[1] + (c0 >> 28);
    c2 += (uint64_t)m * p.v[2];
    c3 += (uint64_t)m * p.v[3];
    c4 += (uint64_t)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0ULL;

    u140m res;
    res.v[0] = (uint32_t)c0 & MASK28; c1 += (c0 >> 28);
    res.v[1] = (uint32_t)c1 & MASK28; c2 += (c1 >> 28);
    res.v[2] = (uint32_t)c2 & MASK28; c3 += (c2 >> 28);
    res.v[3] = (uint32_t)c3 & MASK28; c4 += (c3 >> 28);
    res.v[4] = (uint32_t)c4;
    return res;
}

__device__ __forceinline__ u140m mont_reduce28(u140m a, u140m p, uint32_t n0inv28) {
    uint64_t c0 = a.v[0], c1 = a.v[1], c2 = a.v[2], c3 = a.v[3], c4 = a.v[4];
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint32_t m = ((uint32_t)c0 * n0inv28) & MASK28;
        c0 += (uint64_t)m * p.v[0];
        c1 += (uint64_t)m * p.v[1] + (c0 >> 28);
        c2 += (uint64_t)m * p.v[2];
        c3 += (uint64_t)m * p.v[3];
        c4 += (uint64_t)m * p.v[4];
        c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0ULL;
    }
    u140m res;
    res.v[0] = (uint32_t)c0 & MASK28; c1 += (c0 >> 28);
    res.v[1] = (uint32_t)c1 & MASK28; c2 += (c1 >> 28);
    res.v[2] = (uint32_t)c2 & MASK28; c3 += (c2 >> 28);
    res.v[3] = (uint32_t)c3 & MASK28; c4 += (c3 >> 28);
    res.v[4] = (uint32_t)c4;
    return u140_sub_if_ge(res, p);
}

__device__ __forceinline__ u140m mont_inv28_divsteps(u140m x_m, u140m p, u140m r3_m, uint32_t n0inv32, uint32_t p_bits) {
    x_m = u140_sub_if_ge(x_m, p);
    u140m p30 = u140_to_u150(p);
    u140m x30 = u140_to_u150(x_m);
    u140m d30 = divsteps30_5limb(x30, p30, n0inv32 & MASK30, p_bits);
    u140m d_u = u150_to_u140(d30);
    return mont_mul28(d_u, r3_m, p, n0inv32 & MASK28);
}

__device__ __forceinline__ uint32_t branch_index28(u140m x_norm, uint32_t w, uint32_t r_mask) {
    uint64_t lo64 = (uint64_t)x_norm.v[0] | ((uint64_t)x_norm.v[1] << 28) | ((uint64_t)(x_norm.v[2] & 0xffu) << 56);
    uint64_t hi64 = (uint64_t)(x_norm.v[2] >> 8) | ((uint64_t)x_norm.v[3] << 20) | ((uint64_t)x_norm.v[4] << 48);
    uint64_t shifted = (w == 0u) ? lo64 : ((w < 64u) ? ((lo64 >> w) | (hi64 << (64u - w))) : (hi64 >> (w - 64u)));
    return (uint32_t)(shifted & (uint64_t)r_mask);
}

__device__ __forceinline__ bool is_dp28(u140m x_norm, uint64_t dp_mask) {
    uint64_t lo64 = (uint64_t)x_norm.v[0] | ((uint64_t)x_norm.v[1] << 28) | ((uint64_t)(x_norm.v[2] & 0xffu) << 56);
    return (lo64 & dp_mask) == 0ULL;
}

template <bool USE_SH_PREF>
__global__ __launch_bounds__(WALK_BLOCK_SIZE, 6)
void rhonet_walk_kernel_5x28(
    const CudaCurveParams params,
    const TableEntry5 * __restrict__ g_table,
    uint32_t * __restrict__ x_m_buf,
    uint32_t * __restrict__ y_m_buf,
    uint32_t * __restrict__ a_buf,
    uint32_t * __restrict__ b_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint8_t * __restrict__ active_buf,
    uint8_t * __restrict__ branch_buf,
    uint32_t * __restrict__ pref_buf,
    WalkEvent * __restrict__ events,
    RunCounters * __restrict__ counters
) {
    extern __shared__ uint32_t smem[];
    const uint32_t table_len = params.r_mask + 1u;
    TableEntry5 *sh_table = (TableEntry5 *)smem;
    for (uint32_t k = threadIdx.x; k < table_len; k += blockDim.x) {
        sh_table[k] = g_table[k];
    }
    __syncthreads();

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t nthreads = params.num_threads;
    if (tid >= nthreads) return;

    const uint32_t B = params.batch_per_thread;
    uint32_t *sh_pref = (uint32_t *)(sh_table + table_len);

    const u140m p = u192_to_u140(params.p);
    const u140m p2 = u140_add(p, p);
    const u140m n = u192_to_u140(params.n);
    const u140m one_m = u192_to_u140(params.one_m);
    const u140m r3_m = u192_to_u140(params.r3_m);
    const uint32_t n0inv32 = params.n0inv32;
    const uint32_t n0inv28 = n0inv32 & MASK28;
    const uint32_t p_bits = params.p_bits;
    const uint32_t w = params.w;
    const uint32_t r_mask = params.r_mask;
    const uint64_t v_mask = params.v_mask;
    const uint64_t dp_mask = params.dp_mask;
    const uint64_t max_len = params.max_len;
    const uint32_t num_steps = params.num_steps;
    const uint32_t max_events = params.max_events;

    const bool use_reg_active = (B <= 32u);
    const uint32_t full_mask = (B >= 32u) ? 0xffffffffu : ((1u << B) - 1u);
    uint32_t active_mask = 0u;
    uint64_t safe_steps = (uint64_t)num_steps + 1ULL;
    const uint64_t cp_period = v_mask + 1ULL;

    for (uint32_t i = 0u; i < B; i++) {
        uint32_t idx = i * nthreads + tid;
        if (active_buf[idx] != 0u) {
            if (use_reg_active) active_mask |= (1u << i);
            uint64_t st = steps_buf[idx];
            uint64_t next_cp = cp_period - (st & v_mask);
            uint64_t dist_max = (st < max_len) ? (max_len - st) : 1ULL;
            uint64_t dist = next_cp < dist_max ? next_cp : dist_max;
            if (dist < safe_steps) safe_steps = dist;
        }
    }

    unsigned long long local_steps = 0ULL;
    uint32_t deferred_steps = 0u;

    for (uint32_t s = 0u; s < num_steps; s++) {
        if (use_reg_active && active_mask == 0u) break;

        const bool fast_step = ((uint64_t)(s + 1u) < safe_steps);
        const bool all_act = use_reg_active && (active_mask == full_mask);

        if (!fast_step && deferred_steps > 0u) {
            for (uint32_t i = 0u; i < B; i++) {
                uint32_t idx = i * nthreads + tid;
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (active_buf[idx] != 0u);
                if (is_act) steps_buf[idx] += (uint64_t)deferred_steps;
            }
            deferred_steps = 0u;
        }

        u140m acc = one_m;
        bool any_active = all_act;

        for (uint32_t i = 0u; i < B; i++) {
            uint32_t idx = i * nthreads + tid;
            if (!all_act) {
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (active_buf[idx] != 0u);
                if (!is_act) {
                    if (i + 1u < B) {
                        if constexpr (USE_SH_PREF) {
                            uint32_t sb = i * 5u * blockDim.x + threadIdx.x;
                            sh_pref[sb] = acc.v[0];
                            sh_pref[sb + blockDim.x] = acc.v[1];
                            sh_pref[sb + 2u * blockDim.x] = acc.v[2];
                            sh_pref[sb + 3u * blockDim.x] = acc.v[3];
                            sh_pref[sb + 4u * blockDim.x] = acc.v[4];
                        } else {
                            store5(pref_buf, idx, acc);
                        }
                    }
                    continue;
                }
                any_active = true;
            }
            uint32_t j = (uint32_t)branch_buf[idx];
            u140m x1_m = load5(x_m_buf, idx);
            u140m rx_m = sh_table[j].rx_m;
            if (!u140_eq(rx_m, x1_m)) {
                u140m d = sub_p2_28(rx_m, x1_m, p2);
                acc = mont_mul28(acc, d, p, n0inv28);
            }
            if (i + 1u < B) {
                if constexpr (USE_SH_PREF) {
                    uint32_t sb = i * 5u * blockDim.x + threadIdx.x;
                    sh_pref[sb] = acc.v[0];
                    sh_pref[sb + blockDim.x] = acc.v[1];
                    sh_pref[sb + 2u * blockDim.x] = acc.v[2];
                    sh_pref[sb + 3u * blockDim.x] = acc.v[3];
                    sh_pref[sb + 4u * blockDim.x] = acc.v[4];
                } else {
                    store5(pref_buf, idx, acc);
                }
            }
        }

        if (!any_active) break;

        u140m inv = mont_inv28_divsteps(acc, p, r3_m, n0inv32, p_bits);

        for (int i = (int)B - 1; i >= 0; i--) {
            uint32_t idx = (uint32_t)i * nthreads + tid;
            if (!all_act) {
                bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (active_buf[idx] != 0u);
                if (!is_act) continue;
            }

            uint32_t j = (uint32_t)branch_buf[idx];
            u140m x1_m = load5(x_m_buf, idx);
            u140m rx_m = sh_table[j].rx_m;
            bool is_degen = u140_eq(rx_m, x1_m);

            u140m di;
            if (i > 0) {
                u140m prev_pref;
                if constexpr (USE_SH_PREF) {
                    uint32_t sb = (uint32_t)(i - 1) * 5u * blockDim.x + threadIdx.x;
                    prev_pref.v[0] = sh_pref[sb];
                    prev_pref.v[1] = sh_pref[sb + blockDim.x];
                    prev_pref.v[2] = sh_pref[sb + 2u * blockDim.x];
                    prev_pref.v[3] = sh_pref[sb + 3u * blockDim.x];
                    prev_pref.v[4] = sh_pref[sb + 4u * blockDim.x];
                } else {
                    prev_pref = load5(pref_buf, (uint32_t)(i - 1) * nthreads + tid);
                }
                di = mont_mul28(inv, prev_pref, p, n0inv28);
                if (!is_degen) {
                    u140m d = sub_p2_28(rx_m, x1_m, p2);
                    inv = mont_mul28(inv, d, p, n0inv28);
                }
            } else {
                di = inv;
            }

            if (is_degen) {
                if (use_reg_active) active_mask &= ~(1u << i);
                active_buf[idx] = 0u;
                uint64_t cur_st = steps_buf[idx] + (uint64_t)deferred_steps;
                steps_buf[idx] = cur_st;
                local_steps++;
                unsigned long long slot = atomicAdd(&counters->ev_count, 1ULL);
                if (slot < (unsigned long long)max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_ABANDONED;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = cur_st;
                    events[slot].a = u140_to_u192_packed(load5(a_buf, idx));
                    events[slot].b = u140_to_u192_packed(load5(b_buf, idx));
                    events[slot].x = u140_to_u192_packed(mont_reduce28(x1_m, p, n0inv28));
                    events[slot].y = u140_to_u192_packed(mont_reduce28(load5(y_m_buf, idx), p, n0inv28));
                } else {
                    atomicExch(&counters->overflow, 1u);
                }
                continue;
            }

            u140m y1_m = load5(y_m_buf, idx);
            u140m ry_m = sh_table[j].ry_m;

            u140m dy_m = sub_p2_28(ry_m, y1_m, p2);
            u140m lam_m = mont_mul28(dy_m, di, p, n0inv28);
            u140m lam2_m = mont_sqr28(lam_m, p, n0inv28);

            /* x3_m = lam2_m + 2p - x1_m - rx_m in (0, 4p) -> branchless canonicalize to [0, p) */
            u140m x3_m = sub2_p2_28(lam2_m, x1_m, rx_m, p2);
            x3_m = u140_sub_if_ge(x3_m, p2);
            x3_m = u140_sub_if_ge(x3_m, p);

            /* y3_m = lam_m * (x1_m - x3_m) - y1_m -> branchless canonicalize to [0, p) */
            u140m t_y = mont_mul28(lam_m, sub_p2_28(x1_m, x3_m, p2), p, n0inv28);
            u140m y3_m = sub_p2_28(t_y, y1_m, p2);
            y3_m = u140_sub_if_ge(y3_m, p2);
            y3_m = u140_sub_if_ge(y3_m, p);

            u140m x3_norm = mont_reduce28(x3_m, p, n0inv28);
            u140m a_new = mod_add28(load5(a_buf, idx), sh_table[j].cj, n);
            u140m b_new = mod_add28(load5(b_buf, idx), sh_table[j].dj, n);

            store5(x_m_buf, idx, x3_m);
            store5(y_m_buf, idx, y3_m);
            store5(a_buf, idx, a_new);
            store5(b_buf, idx, b_new);
            branch_buf[idx] = (uint8_t)branch_index28(x3_norm, w, r_mask);
            local_steps++;

            bool hit_dp = is_dp28(x3_norm, dp_mask);
            if (fast_step) {
                if (hit_dp) {
                    if (use_reg_active) active_mask &= ~(1u << i);
                    active_buf[idx] = 0u;
                    uint64_t steps_new = steps_buf[idx] + (uint64_t)deferred_steps + 1ULL;
                    steps_buf[idx] = steps_new;
                    unsigned long long slot = atomicAdd(&counters->ev_count, 1ULL);
                    if (slot < (unsigned long long)max_events) {
                        events[slot].walk_idx = idx;
                        events[slot].kind = EVENT_DP;
                        events[slot].t = t_buf[idx];
                        events[slot].steps = steps_new;
                        events[slot].a = u140_to_u192_packed(a_new);
                        events[slot].b = u140_to_u192_packed(b_new);
                        events[slot].x = u140_to_u192_packed(x3_norm);
                        events[slot].y = u140_to_u192_packed(mont_reduce28(y3_m, p, n0inv28));
                    } else {
                        atomicExch(&counters->overflow, 1u);
                    }
                }
            } else {
                uint64_t steps_new = steps_buf[idx] + 1ULL;
                steps_buf[idx] = steps_new;
                bool hit_cp = (steps_new & v_mask) == 0ULL;
                if (hit_dp || steps_new >= max_len || hit_cp) {
                    uint32_t kind = hit_dp ? EVENT_DP : (steps_new >= max_len ? EVENT_ABANDONED : EVENT_CHECKPOINT);
                    if (kind != EVENT_CHECKPOINT) {
                        if (use_reg_active) active_mask &= ~(1u << i);
                        active_buf[idx] = 0u;
                    }
                    unsigned long long slot = atomicAdd(&counters->ev_count, 1ULL);
                    if (slot < (unsigned long long)max_events) {
                        events[slot].walk_idx = idx;
                        events[slot].kind = kind;
                        events[slot].t = t_buf[idx];
                        events[slot].steps = steps_new;
                        events[slot].a = u140_to_u192_packed(a_new);
                        events[slot].b = u140_to_u192_packed(b_new);
                        events[slot].x = u140_to_u192_packed(x3_norm);
                        events[slot].y = u140_to_u192_packed(mont_reduce28(y3_m, p, n0inv28));
                    } else {
                        atomicExch(&counters->overflow, 1u);
                    }
                }
            }
        }
        if (fast_step) deferred_steps++;
    }

    if (deferred_steps > 0u) {
        for (uint32_t i = 0u; i < B; i++) {
            uint32_t idx = i * nthreads + tid;
            bool is_act = use_reg_active ? (((active_mask >> i) & 1u) != 0u) : (active_buf[idx] != 0u);
            if (is_act) steps_buf[idx] += (uint64_t)deferred_steps;
        }
    }

    if (local_steps > 0ULL) {
        atomicAdd(&counters->steps_total, local_steps);
    }
}

/* ==========================================================================
 * SLOT PATCH / READ HELPER KERNELS
 * ========================================================================== */

__global__ void rhonet_apply_patches_kernel(
    const SlotPatch * __restrict__ patches,
    uint32_t count,
    uint32_t limbs,
    uint32_t * __restrict__ x_m_buf,
    uint32_t * __restrict__ y_m_buf,
    uint32_t * __restrict__ a_buf,
    uint32_t * __restrict__ b_buf,
    uint64_t * __restrict__ t_buf,
    uint64_t * __restrict__ steps_buf,
    uint8_t * __restrict__ active_buf,
    uint8_t * __restrict__ branch_buf
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    const SlotPatch p = patches[tid];
    uint32_t idx = p.idx;
    if (limbs == 4u) {
        reinterpret_cast<uint4 *>(x_m_buf)[idx] = make_uint4(p.x_m.v[0], p.x_m.v[1], p.x_m.v[2], p.x_m.v[3]);
        reinterpret_cast<uint4 *>(y_m_buf)[idx] = make_uint4(p.y_m.v[0], p.y_m.v[1], p.y_m.v[2], p.y_m.v[3]);
        reinterpret_cast<uint4 *>(a_buf)[idx]   = make_uint4(p.a.v[0],   p.a.v[1],   p.a.v[2],   p.a.v[3]);
        reinterpret_cast<uint4 *>(b_buf)[idx]   = make_uint4(p.b.v[0],   p.b.v[1],   p.b.v[2],   p.b.v[3]);
    } else {
        uint32_t tile = idx >> 5;
        uint32_t lane = idx & 31u;
        uint32_t off = tile * 160u;
        reinterpret_cast<uint4 *>(x_m_buf + off)[lane] = make_uint4(p.x_m.v[0], p.x_m.v[1], p.x_m.v[2], p.x_m.v[3]);
        reinterpret_cast<uint4 *>(y_m_buf + off)[lane] = make_uint4(p.y_m.v[0], p.y_m.v[1], p.y_m.v[2], p.y_m.v[3]);
        reinterpret_cast<uint4 *>(a_buf + off)[lane]   = make_uint4(p.a.v[0],   p.a.v[1],   p.a.v[2],   p.a.v[3]);
        reinterpret_cast<uint4 *>(b_buf + off)[lane]   = make_uint4(p.b.v[0],   p.b.v[1],   p.b.v[2],   p.b.v[3]);
        x_m_buf[off + 128u + lane] = p.x_m.v[4];
        y_m_buf[off + 128u + lane] = p.y_m.v[4];
        a_buf[off + 128u + lane]   = p.a.v[4];
        b_buf[off + 128u + lane]   = p.b.v[4];
    }
    t_buf[idx]      = p.t;
    steps_buf[idx]  = p.steps;
    active_buf[idx] = p.active;
    branch_buf[idx] = p.branch_j;
}

__global__ void rhonet_read_slot_kernel(
    uint32_t idx,
    uint32_t limbs,
    const uint32_t * __restrict__ x_m_buf,
    const uint32_t * __restrict__ y_m_buf,
    const uint32_t * __restrict__ a_buf,
    const uint32_t * __restrict__ b_buf,
    const uint64_t * __restrict__ t_buf,
    const uint64_t * __restrict__ steps_buf,
    const uint8_t * __restrict__ active_buf,
    const uint8_t * __restrict__ branch_buf,
    SlotPatch * __restrict__ out_slot
) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    SlotPatch p = {};
    p.idx = idx;
    if (limbs == 4u) {
        uint4 xm = reinterpret_cast<const uint4 *>(x_m_buf)[idx];
        uint4 ym = reinterpret_cast<const uint4 *>(y_m_buf)[idx];
        uint4 av = reinterpret_cast<const uint4 *>(a_buf)[idx];
        uint4 bv = reinterpret_cast<const uint4 *>(b_buf)[idx];
        p.x_m.v[0] = xm.x; p.x_m.v[1] = xm.y; p.x_m.v[2] = xm.z; p.x_m.v[3] = xm.w;
        p.y_m.v[0] = ym.x; p.y_m.v[1] = ym.y; p.y_m.v[2] = ym.z; p.y_m.v[3] = ym.w;
        p.a.v[0]   = av.x; p.a.v[1]   = av.y; p.a.v[2]   = av.z; p.a.v[3]   = av.w;
        p.b.v[0]   = bv.x; p.b.v[1]   = bv.y; p.b.v[2]   = bv.z; p.b.v[3]   = bv.w;
    } else {
        uint32_t tile = idx >> 5;
        uint32_t lane = idx & 31u;
        uint32_t off = tile * 160u;
        uint4 xm = reinterpret_cast<const uint4 *>(x_m_buf + off)[lane];
        uint4 ym = reinterpret_cast<const uint4 *>(y_m_buf + off)[lane];
        uint4 av = reinterpret_cast<const uint4 *>(a_buf + off)[lane];
        uint4 bv = reinterpret_cast<const uint4 *>(b_buf + off)[lane];
        p.x_m.v[0] = xm.x; p.x_m.v[1] = xm.y; p.x_m.v[2] = xm.z; p.x_m.v[3] = xm.w;
        p.y_m.v[0] = ym.x; p.y_m.v[1] = ym.y; p.y_m.v[2] = ym.z; p.y_m.v[3] = ym.w;
        p.a.v[0]   = av.x; p.a.v[1]   = av.y; p.a.v[2]   = av.z; p.a.v[3]   = av.w;
        p.b.v[0]   = bv.x; p.b.v[1]   = bv.y; p.b.v[2]   = bv.z; p.b.v[3]   = bv.w;
        p.x_m.v[4] = x_m_buf[off + 128u + lane];
        p.y_m.v[4] = y_m_buf[off + 128u + lane];
        p.a.v[4]   = a_buf[off + 128u + lane];
        p.b.v[4]   = b_buf[off + 128u + lane];
    }
    p.t        = t_buf[idx];
    p.steps    = steps_buf[idx];
    p.active   = active_buf[idx];
    p.branch_j = branch_buf[idx];
    *out_slot  = p;
}

/* ==========================================================================
 * HOST CONTEXT & C ABI
 * ========================================================================== */

typedef struct {
    int device_id;
    cudaStream_t stream;
    void *d_table;
    uint32_t *d_x_m;
    uint32_t *d_y_m;
    uint32_t *d_a;
    uint32_t *d_b;
    uint64_t *d_t;
    uint64_t *d_steps;
    uint8_t *d_active;
    uint8_t *d_branch;
    uint32_t *d_pref;
    WalkEvent *d_events;
    WalkEvent *h_events;
    RunCounters *d_counters;
    RunCounters *h_counters;
    SlotPatch *d_patches;
    SlotPatch *d_read_slot;
    SlotPatch *h_patches;
    int32_t *patch_pos;
    size_t d_patch_cap;
    size_t h_patch_cap;
    size_t patch_count;
    CudaCurveParams params;
    size_t total_walks;
    uint32_t table_len;
    uint32_t use_sh_pref;
    size_t shmem_bytes;
    int poisoned;
    char device_name[128];
} CudaContext;

static bool validate_u192_limbs(const u192m *x, uint32_t limbs, uint32_t limb_bits) {
    if (limbs == 4u) {
        return x->v[4] == 0u && x->v[5] == 0u;
    }
    uint32_t mask = (1u << limb_bits) - 1u;
    if (x->v[5] != 0u) return false;
    for (uint32_t i = 0; i < 5u; i++) {
        if ((x->v[i] & ~mask) != 0u) return false;
    }
    return true;
}

static uint32_t u192_bit_length(const u192m *x, uint32_t limbs, uint32_t limb_bits) {
    for (int i = (int)limbs - 1; i >= 0; i--) {
        uint32_t w = x->v[i];
        if (w != 0u) {
            uint32_t bits = 0u;
            while (w != 0u) {
                w >>= 1;
                bits++;
            }
            return (uint32_t)i * limb_bits + bits;
        }
    }
    return 0u;
}

static bool u192_lt(const u192m *a, const u192m *b, uint32_t limbs) {
    for (int i = (int)limbs - 1; i >= 0; i--) {
        if (a->v[i] != b->v[i]) return a->v[i] < b->v[i];
    }
    return false;
}

static bool u192_is_zero(const u192m *a, uint32_t limbs) {
    for (uint32_t i = 0; i < limbs; i++) {
        if (a->v[i] != 0u) return false;
    }
    return true;
}

static int rhonet_cuda_flush_patches(CudaContext *ctx) {
    if (ctx->patch_count == 0) return 0;
    size_t offset = 0;
    while (offset < ctx->patch_count) {
        size_t chunk = ctx->patch_count - offset;
        if (chunk > ctx->d_patch_cap) chunk = ctx->d_patch_cap;
        cudaError_t err = cudaMemcpyAsync(
            ctx->d_patches,
            ctx->h_patches + offset,
            chunk * sizeof(SlotPatch),
            cudaMemcpyHostToDevice,
            ctx->stream
        );
        if (err != cudaSuccess) {
            fprintf(stderr, "[rhonet_cuda] patch H2D failed: %s\n", cudaGetErrorString(err));
            return -1;
        }
        uint32_t n = (uint32_t)chunk;
        uint32_t block = n < 256u ? n : 256u;
        uint32_t grid = (n + block - 1u) / block;
        rhonet_apply_patches_kernel<<<grid, block, 0, ctx->stream>>>(
            ctx->d_patches, n, ctx->params.limbs,
            ctx->d_x_m, ctx->d_y_m, ctx->d_a, ctx->d_b,
            ctx->d_t, ctx->d_steps, ctx->d_active, ctx->d_branch
        );
        err = cudaGetLastError();
        if (err != cudaSuccess) {
            fprintf(stderr, "[rhonet_cuda] apply_patches launch failed: %s\n", cudaGetErrorString(err));
            return -1;
        }
        offset += chunk;
    }
    for (size_t k = 0; k < ctx->patch_count; k++) {
        ctx->patch_pos[ctx->h_patches[k].idx] = -1;
    }
    ctx->patch_count = 0;
    return 0;
}

struct CudaDeviceGuard {
    int prev_dev;
    bool switched;
    bool ok;

    explicit CudaDeviceGuard(int target_dev) : prev_dev(-1), switched(false), ok(true) {
        if (cudaGetDevice(&prev_dev) != cudaSuccess) {
            (void)cudaGetLastError();
            ok = false;
            return;
        }
        if (prev_dev != target_dev) {
            if (cudaSetDevice(target_dev) != cudaSuccess) {
                ok = false;
            } else {
                switched = true;
            }
        }
    }

    ~CudaDeviceGuard() {
        if (switched) {
            cudaError_t err = cudaSetDevice(prev_dev);
            if (err != cudaSuccess) {
                fprintf(stderr, "[rhonet_cuda] failed to restore CUDA device %d: %s\n",
                        prev_dev, cudaGetErrorString(err));
            }
        }
    }
};

/*
 * Note on concurrency: CudaContext is not internally locked. Callers must
 * serialize all operations (set_slot, get_slot, run, destroy) on a given context.
 * After an unrecoverable dispatch error or event overflow, the context is marked
 * poisoned and rejects all subsequent operations except rhonet_cuda_destroy().
 */
extern "C" {

void rhonet_cuda_destroy(void *vctx);

uint32_t rhonet_cuda_abi_version(void) {
    return RHONET_CUDA_ABI_VERSION;
}

uint32_t rhonet_cuda_params_size(void) {
    return (uint32_t)sizeof(CudaCurveParams);
}

int rhonet_cuda_has_device(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return 0;
    }
    return count > 0 ? 1 : 0;
}

void *rhonet_cuda_create(
    const CudaCurveParams *params,
    const TableEntryWire *table,
    uint32_t table_len
) {
    if (!params || !table ||
        table_len < 2 || table_len > 256 || (table_len & (table_len - 1)) != 0 ||
        params->r_mask != table_len - 1 ||
        params->w < 1u || params->w > 63u ||
        params->dp_mask != ((1ULL << params->w) - 1ULL) ||
        params->v_mask == 0ULL || params->v_mask == UINT64_MAX ||
        (params->v_mask & (params->v_mask + 1ULL)) != 0ULL ||
        params->max_len == 0ULL ||
        !((params->limbs == 4 && params->limb_bits == 32 && params->p_bits >= 1 && params->p_bits <= 127) ||
          (params->limbs == 5 && params->limb_bits == 28 && params->p_bits >= 1 && params->p_bits <= 136)) ||
        params->num_threads == 0 || params->batch_per_thread == 0 ||
        params->batch_per_thread > (uint32_t)INT32_MAX ||
        params->max_events == 0) {
        fprintf(stderr, "[rhonet_cuda] invalid create parameters\n");
        return NULL;
    }

    if (!validate_u192_limbs(&params->p, params->limbs, params->limb_bits) ||
        !validate_u192_limbs(&params->n, params->limbs, params->limb_bits) ||
        !validate_u192_limbs(&params->one_m, params->limbs, params->limb_bits) ||
        !validate_u192_limbs(&params->r3_m, params->limbs, params->limb_bits)) {
        fprintf(stderr, "[rhonet_cuda] noncanonical curve parameter limbs\n");
        return NULL;
    }
    uint32_t actual_p_bits = u192_bit_length(&params->p, params->limbs, params->limb_bits);
    uint32_t actual_n_bits = u192_bit_length(&params->n, params->limbs, params->limb_bits);
    uint32_t max_p_bits = params->limbs == 4u ? 127u : 136u;
    uint32_t max_n_bits = params->limbs == 4u ? 128u : 136u;
    if ((params->p.v[0] & 1u) == 0u || actual_p_bits < 2u || actual_p_bits > max_p_bits ||
        params->p_bits < actual_p_bits || params->p_bits > max_p_bits ||
        actual_n_bits < 2u || actual_n_bits > max_n_bits) {
        fprintf(stderr, "[rhonet_cuda] invalid modulus or group order\n");
        return NULL;
    }
    uint32_t p_lo32 = (params->limbs == 4u)
        ? params->p.v[0]
        : (params->p.v[0] | ((params->p.v[1] & 0xfu) << 28));
    if ((uint32_t)(p_lo32 * params->n0inv32) != 0xffffffffu) {
        fprintf(stderr, "[rhonet_cuda] invalid Montgomery constant n0inv32\n");
        return NULL;
    }
    if (u192_is_zero(&params->one_m, params->limbs) || !u192_lt(&params->one_m, &params->p, params->limbs) ||
        u192_is_zero(&params->r3_m, params->limbs) || !u192_lt(&params->r3_m, &params->p, params->limbs)) {
        fprintf(stderr, "[rhonet_cuda] invalid Montgomery residue constants\n");
        return NULL;
    }
    for (uint32_t i = 0; i < table_len; i++) {
        if (!validate_u192_limbs(&table[i].rx_m, params->limbs, params->limb_bits) ||
            !validate_u192_limbs(&table[i].ry_m, params->limbs, params->limb_bits) ||
            !validate_u192_limbs(&table[i].cj, params->limbs, params->limb_bits) ||
            !validate_u192_limbs(&table[i].dj, params->limbs, params->limb_bits) ||
            !u192_lt(&table[i].rx_m, &params->p, params->limbs) ||
            !u192_lt(&table[i].ry_m, &params->p, params->limbs) ||
            !u192_lt(&table[i].cj, &params->n, params->limbs) ||
            !u192_lt(&table[i].dj, &params->n, params->limbs)) {
            fprintf(stderr, "[rhonet_cuda] noncanonical walk table entry\n");
            return NULL;
        }
    }

    uint64_t total_walks_u64 = (uint64_t)params->num_threads * (uint64_t)params->batch_per_thread;
    uint64_t padded_walks_u64 = (total_walks_u64 + 31ULL) & ~31ULL;
    size_t elem_size = params->limbs == 4 ? sizeof(u128m) : sizeof(u140m);
    size_t table_entry_size = params->limbs == 4 ? sizeof(TableEntry4) : sizeof(TableEntry5);
    if (total_walks_u64 == 0 || padded_walks_u64 > (uint64_t)UINT32_MAX / (uint64_t)params->limbs ||
        total_walks_u64 > (uint64_t)INT32_MAX ||
        padded_walks_u64 > SIZE_MAX / elem_size ||
        total_walks_u64 > SIZE_MAX / sizeof(uint64_t) ||
        total_walks_u64 > SIZE_MAX / sizeof(SlotPatch) ||
        (uint64_t)table_len > SIZE_MAX / table_entry_size ||
        (uint64_t)params->max_events > SIZE_MAX / sizeof(WalkEvent)) {
        fprintf(stderr, "[rhonet_cuda] allocation size overflow\n");
        return NULL;
    }

    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count <= 0) {
        fprintf(stderr, "[rhonet_cuda] no CUDA device found\n");
        (void)cudaGetLastError();
        return NULL;
    }

    int dev = 0;
    err = cudaGetDevice(&dev);
    if (err != cudaSuccess) {
        dev = 0;
        err = cudaSetDevice(dev);
        if (err != cudaSuccess) {
            fprintf(stderr, "[rhonet_cuda] cudaSetDevice failed: %s\n", cudaGetErrorString(err));
            return NULL;
        }
    }

    cudaDeviceProp prop;
    err = cudaGetDeviceProperties(&prop, dev);
    if (err != cudaSuccess) {
        fprintf(stderr, "[rhonet_cuda] cudaGetDeviceProperties failed: %s\n", cudaGetErrorString(err));
        return NULL;
    }

    size_t total_walks = (size_t)total_walks_u64;
    size_t padded_walks = (size_t)padded_walks_u64;

    CudaContext *ctx = (CudaContext *)calloc(1, sizeof(CudaContext));
    if (!ctx) {
        fprintf(stderr, "[rhonet_cuda] out of memory\n");
        return NULL;
    }
    ctx->device_id = dev;
    ctx->params = *params;
    ctx->total_walks = total_walks;
    ctx->table_len = table_len;
    size_t nlen = strlen(prop.name);
    if (nlen >= sizeof(ctx->device_name)) nlen = sizeof(ctx->device_name) - 1;
    memcpy(ctx->device_name, prop.name, nlen);
    ctx->device_name[nlen] = '\0';

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        fprintf(stderr, "[rhonet_cuda] cudaStreamCreate failed\n");
        rhonet_cuda_destroy(ctx);
        return NULL;
    }

    uint32_t block = params->num_threads < WALK_BLOCK_SIZE ? params->num_threads : WALK_BLOCK_SIZE;
    size_t table_bytes = (size_t)table_len * table_entry_size;
    size_t pref_sh_bytes = (params->batch_per_thread > 1u)
        ? (size_t)(params->batch_per_thread - 1u) * (size_t)params->limbs * (size_t)block * sizeof(uint32_t)
        : 0u;

    if (table_bytes + pref_sh_bytes <= SHMEM_PREF_CAP) {
        ctx->use_sh_pref = 1u;
        ctx->shmem_bytes = table_bytes + pref_sh_bytes;
    } else {
        ctx->use_sh_pref = 0u;
        ctx->shmem_bytes = table_bytes;
    }

    size_t limb_bytes = (params->limbs == 4 ? total_walks : padded_walks) * elem_size;
    size_t pref_bytes = ctx->use_sh_pref ? sizeof(uint32_t) : limb_bytes;
    size_t events_bytes = (size_t)params->max_events * sizeof(WalkEvent);
    ctx->d_patch_cap = total_walks < PATCH_CHUNK_MAX ? total_walks : PATCH_CHUNK_MAX;
    ctx->h_patch_cap = total_walks;

    if (cudaMalloc(&ctx->d_table, table_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_x_m, limb_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_y_m, limb_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_a, limb_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_b, limb_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_t, total_walks * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_steps, total_walks * sizeof(uint64_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_active, total_walks * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_branch, total_walks * sizeof(uint8_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_pref, pref_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_events, events_bytes) != cudaSuccess ||
        cudaMallocHost(&ctx->h_events, events_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_counters, sizeof(RunCounters)) != cudaSuccess ||
        cudaMallocHost(&ctx->h_counters, sizeof(RunCounters)) != cudaSuccess ||
        cudaMalloc(&ctx->d_patches, ctx->d_patch_cap * sizeof(SlotPatch)) != cudaSuccess ||
        cudaMalloc(&ctx->d_read_slot, sizeof(SlotPatch)) != cudaSuccess) {
        fprintf(stderr, "[rhonet_cuda] CUDA buffer allocation failed\n");
        rhonet_cuda_destroy(ctx);
        return NULL;
    }

    ctx->h_patches = (SlotPatch *)malloc(ctx->h_patch_cap * sizeof(SlotPatch));
    ctx->patch_pos = (int32_t *)malloc(total_walks * sizeof(int32_t));
    if (!ctx->h_patches || !ctx->patch_pos) {
        fprintf(stderr, "[rhonet_cuda] host staging allocation failed\n");
        rhonet_cuda_destroy(ctx);
        return NULL;
    }
    for (size_t i = 0; i < total_walks; i++) {
        ctx->patch_pos[i] = -1;
    }

    void *h_table = malloc(table_bytes);
    if (!h_table) {
        fprintf(stderr, "[rhonet_cuda] out of memory for walk table\n");
        rhonet_cuda_destroy(ctx);
        return NULL;
    }
    if (params->limbs == 4) {
        TableEntry4 *dst = (TableEntry4 *)h_table;
        for (uint32_t i = 0; i < table_len; i++) {
            memcpy(dst[i].rx_m.v, table[i].rx_m.v, 16);
            memcpy(dst[i].ry_m.v, table[i].ry_m.v, 16);
            memcpy(dst[i].cj.v, table[i].cj.v, 16);
            memcpy(dst[i].dj.v, table[i].dj.v, 16);
        }
    } else {
        TableEntry5 *dst = (TableEntry5 *)h_table;
        for (uint32_t i = 0; i < table_len; i++) {
            memcpy(dst[i].rx_m.v, table[i].rx_m.v, 20);
            memcpy(dst[i].ry_m.v, table[i].ry_m.v, 20);
            memcpy(dst[i].cj.v, table[i].cj.v, 20);
            memcpy(dst[i].dj.v, table[i].dj.v, 20);
        }
    }
    err = cudaMemcpyAsync(ctx->d_table, h_table, table_bytes, cudaMemcpyHostToDevice, ctx->stream);
    if (err == cudaSuccess) {
        if (cudaMemsetAsync(ctx->d_x_m, 0, limb_bytes, ctx->stream) != cudaSuccess ||
            cudaMemsetAsync(ctx->d_y_m, 0, limb_bytes, ctx->stream) != cudaSuccess ||
            cudaMemsetAsync(ctx->d_a, 0, limb_bytes, ctx->stream) != cudaSuccess ||
            cudaMemsetAsync(ctx->d_b, 0, limb_bytes, ctx->stream) != cudaSuccess ||
            cudaMemsetAsync(ctx->d_t, 0, total_walks * sizeof(uint64_t), ctx->stream) != cudaSuccess ||
            cudaMemsetAsync(ctx->d_steps, 0, total_walks * sizeof(uint64_t), ctx->stream) != cudaSuccess ||
            cudaMemsetAsync(ctx->d_active, 0, total_walks, ctx->stream) != cudaSuccess ||
            cudaMemsetAsync(ctx->d_branch, 0, total_walks, ctx->stream) != cudaSuccess) {
            err = cudaErrorInvalidValue;
        }
    }
    cudaError_t sync_err = cudaStreamSynchronize(ctx->stream);
    if (err == cudaSuccess) err = sync_err;
    free(h_table);
    if (err != cudaSuccess) {
        fprintf(stderr, "[rhonet_cuda] device initialization failed: %s\n", cudaGetErrorString(err));
        rhonet_cuda_destroy(ctx);
        return NULL;
    }

    return (void *)ctx;
}

int rhonet_cuda_set_slot(
    void *vctx,
    uint32_t idx,
    const u192m *x_m,
    const u192m *y_m,
    const u192m *a,
    const u192m *b,
    uint64_t t,
    uint64_t steps,
    uint8_t active,
    uint8_t branch_j
) {
    if (!vctx || !x_m || !y_m || !a || !b) return -1;
    CudaContext *ctx = (CudaContext *)vctx;
    if (ctx->poisoned) return -1;
    if ((size_t)idx >= ctx->total_walks || (uint32_t)branch_j >= ctx->table_len) return -1;
    if (active > 1u) return -1;
    if (active != 0u && steps >= ctx->params.max_len) return -1;
    if (!validate_u192_limbs(x_m, ctx->params.limbs, ctx->params.limb_bits) ||
        !validate_u192_limbs(y_m, ctx->params.limbs, ctx->params.limb_bits) ||
        !validate_u192_limbs(a, ctx->params.limbs, ctx->params.limb_bits) ||
        !validate_u192_limbs(b, ctx->params.limbs, ctx->params.limb_bits) ||
        !u192_lt(x_m, &ctx->params.p, ctx->params.limbs) ||
        !u192_lt(y_m, &ctx->params.p, ctx->params.limbs) ||
        !u192_lt(a, &ctx->params.n, ctx->params.limbs) ||
        !u192_lt(b, &ctx->params.n, ctx->params.limbs)) {
        return -1;
    }

    SlotPatch p;
    memset(&p, 0, sizeof(SlotPatch));
    p.idx = idx;
    p.active = active;
    p.branch_j = branch_j;
    p.t = t;
    p.steps = steps;
    p.x_m = *x_m;
    p.y_m = *y_m;
    p.a = *a;
    p.b = *b;

    int32_t pos = ctx->patch_pos[idx];
    if (pos >= 0) {
        ctx->h_patches[pos] = p;
    } else {
        ctx->patch_pos[idx] = (int32_t)ctx->patch_count;
        ctx->h_patches[ctx->patch_count++] = p;
    }
    return 0;
}

int rhonet_cuda_get_slot(
    void *vctx,
    uint32_t idx,
    u192m *x_m,
    u192m *y_m,
    u192m *a,
    u192m *b,
    uint64_t *t,
    uint64_t *steps,
    uint8_t *active,
    uint8_t *branch_j
) {
    if (!vctx) return -1;
    CudaContext *ctx = (CudaContext *)vctx;
    if (ctx->poisoned) return -1;
    if ((size_t)idx >= ctx->total_walks) return -1;

    SlotPatch p;
    int32_t pos = ctx->patch_pos[idx];
    if (pos >= 0) {
        p = ctx->h_patches[pos];
    } else {
        CudaDeviceGuard dev_guard(ctx->device_id);
        if (!dev_guard.ok) return -1;
        rhonet_read_slot_kernel<<<1, 1, 0, ctx->stream>>>(
            idx, ctx->params.limbs,
            ctx->d_x_m, ctx->d_y_m, ctx->d_a, ctx->d_b,
            ctx->d_t, ctx->d_steps, ctx->d_active, ctx->d_branch,
            ctx->d_read_slot
        );
        if (cudaGetLastError() != cudaSuccess) return -1;
        if (cudaMemcpyAsync(&p, ctx->d_read_slot, sizeof(SlotPatch),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -1;
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -1;
    }

    uint32_t limbs = ctx->params.limbs;
    if (x_m) {
        memset(x_m, 0, sizeof(u192m));
        for (uint32_t l = 0; l < limbs; l++) x_m->v[l] = p.x_m.v[l];
    }
    if (y_m) {
        memset(y_m, 0, sizeof(u192m));
        for (uint32_t l = 0; l < limbs; l++) y_m->v[l] = p.y_m.v[l];
    }
    if (a) {
        memset(a, 0, sizeof(u192m));
        for (uint32_t l = 0; l < limbs; l++) a->v[l] = p.a.v[l];
    }
    if (b) {
        memset(b, 0, sizeof(u192m));
        for (uint32_t l = 0; l < limbs; l++) b->v[l] = p.b.v[l];
    }
    if (t) *t = p.t;
    if (steps) *steps = p.steps;
    if (active) *active = p.active;
    if (branch_j) *branch_j = p.branch_j;
    return 0;
}

void *rhonet_cuda_events_ptr(void *vctx) {
    if (!vctx) return NULL;
    CudaContext *ctx = (CudaContext *)vctx;
    return (void *)ctx->h_events;
}

const char *rhonet_cuda_device_name(void *vctx) {
    if (!vctx) return "";
    CudaContext *ctx = (CudaContext *)vctx;
    return ctx->device_name;
}

uint64_t rhonet_cuda_run(void *vctx, uint32_t num_steps, uint32_t *out_events, int *out_err) {
    if (out_events) *out_events = 0;
    if (out_err) *out_err = 0;
    if (!vctx) {
        if (out_err) *out_err = -1;
        return 0;
    }

    CudaContext *ctx = (CudaContext *)vctx;
    if (ctx->poisoned) {
        if (out_err) *out_err = -1;
        return 0;
    }
    CudaDeviceGuard dev_guard(ctx->device_id);
    if (!dev_guard.ok) {
        if (out_err) *out_err = -1;
        return 0;
    }

    if (rhonet_cuda_flush_patches(ctx) != 0) {
        ctx->poisoned = 1;
        if (out_err) *out_err = -1;
        return 0;
    }

    if (cudaMemsetAsync(ctx->d_counters, 0, sizeof(RunCounters), ctx->stream) != cudaSuccess) {
        ctx->poisoned = 1;
        if (out_err) *out_err = -1;
        return 0;
    }

    CudaCurveParams p = ctx->params;
    p.num_steps = num_steps;

    uint32_t nthreads = p.num_threads;
    uint32_t block = nthreads < WALK_BLOCK_SIZE ? nthreads : WALK_BLOCK_SIZE;
    uint32_t grid = (nthreads + block - 1u) / block;

    if (p.limbs == 4u) {
        if (ctx->use_sh_pref) {
            rhonet_walk_kernel_4x32<true><<<grid, block, ctx->shmem_bytes, ctx->stream>>>(
                p, (const TableEntry4 *)ctx->d_table,
                ctx->d_x_m, ctx->d_y_m, ctx->d_a, ctx->d_b,
                ctx->d_t, ctx->d_steps, ctx->d_active, ctx->d_branch,
                ctx->d_pref, ctx->d_events, ctx->d_counters
            );
        } else {
            rhonet_walk_kernel_4x32<false><<<grid, block, ctx->shmem_bytes, ctx->stream>>>(
                p, (const TableEntry4 *)ctx->d_table,
                ctx->d_x_m, ctx->d_y_m, ctx->d_a, ctx->d_b,
                ctx->d_t, ctx->d_steps, ctx->d_active, ctx->d_branch,
                ctx->d_pref, ctx->d_events, ctx->d_counters
            );
        }
    } else {
        if (ctx->use_sh_pref) {
            rhonet_walk_kernel_5x28<true><<<grid, block, ctx->shmem_bytes, ctx->stream>>>(
                p, (const TableEntry5 *)ctx->d_table,
                ctx->d_x_m, ctx->d_y_m, ctx->d_a, ctx->d_b,
                ctx->d_t, ctx->d_steps, ctx->d_active, ctx->d_branch,
                ctx->d_pref, ctx->d_events, ctx->d_counters
            );
        } else {
            rhonet_walk_kernel_5x28<false><<<grid, block, ctx->shmem_bytes, ctx->stream>>>(
                p, (const TableEntry5 *)ctx->d_table,
                ctx->d_x_m, ctx->d_y_m, ctx->d_a, ctx->d_b,
                ctx->d_t, ctx->d_steps, ctx->d_active, ctx->d_branch,
                ctx->d_pref, ctx->d_events, ctx->d_counters
            );
        }
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        ctx->poisoned = 1;
        fprintf(stderr, "[rhonet_cuda] kernel launch failed: %s\n", cudaGetErrorString(err));
        if (out_err) *out_err = -1;
        return 0;
    }

    err = cudaMemcpyAsync(ctx->h_counters, ctx->d_counters, sizeof(RunCounters),
                          cudaMemcpyDeviceToHost, ctx->stream);
    if (err == cudaSuccess) {
        err = cudaStreamSynchronize(ctx->stream);
    }
    if (err != cudaSuccess) {
        ctx->poisoned = 1;
        fprintf(stderr, "[rhonet_cuda] kernel execution failed: %s\n", cudaGetErrorString(err));
        if (out_err) *out_err = -1;
        return 0;
    }

    uint64_t ev = (uint64_t)ctx->h_counters->ev_count;
    uint32_t overflow = ctx->h_counters->overflow;
    uint64_t total_steps = (uint64_t)ctx->h_counters->steps_total;

    if (overflow != 0u || ev > (uint64_t)ctx->params.max_events) {
        ctx->poisoned = 1;
        fprintf(stderr, "[rhonet_cuda] event buffer overflow: count=%llu max=%u sticky=%u\n",
                (unsigned long long)ev, ctx->params.max_events, overflow);
        if (out_events) *out_events = 0;
        if (out_err) *out_err = -2;
        return total_steps;
    }

    if (ev > 0ULL) {
        err = cudaMemcpyAsync(ctx->h_events, ctx->d_events, (size_t)ev * sizeof(WalkEvent),
                              cudaMemcpyDeviceToHost, ctx->stream);
        if (err == cudaSuccess) {
            err = cudaStreamSynchronize(ctx->stream);
        }
        if (err != cudaSuccess) {
            ctx->poisoned = 1;
            fprintf(stderr, "[rhonet_cuda] event D2H failed: %s\n", cudaGetErrorString(err));
            if (out_events) *out_events = 0;
            if (out_err) *out_err = -1;
            return 0;
        }
    }

    if (out_events) *out_events = (uint32_t)ev;
    return total_steps;
}

void rhonet_cuda_destroy(void *vctx) {
    CudaContext *ctx = (CudaContext *)vctx;
    if (!ctx) return;
    CudaDeviceGuard dev_guard(ctx->device_id);
    if (dev_guard.ok) {
        if (ctx->stream) {
            (void)cudaStreamSynchronize(ctx->stream);
            (void)cudaStreamDestroy(ctx->stream);
        }
        if (ctx->d_table)     cudaFree(ctx->d_table);
        if (ctx->d_x_m)       cudaFree(ctx->d_x_m);
        if (ctx->d_y_m)       cudaFree(ctx->d_y_m);
        if (ctx->d_a)         cudaFree(ctx->d_a);
        if (ctx->d_b)         cudaFree(ctx->d_b);
        if (ctx->d_t)         cudaFree(ctx->d_t);
        if (ctx->d_steps)     cudaFree(ctx->d_steps);
        if (ctx->d_active)    cudaFree(ctx->d_active);
        if (ctx->d_branch)    cudaFree(ctx->d_branch);
        if (ctx->d_pref)      cudaFree(ctx->d_pref);
        if (ctx->d_events)    cudaFree(ctx->d_events);
        if (ctx->h_events)    cudaFreeHost(ctx->h_events);
        if (ctx->d_counters)  cudaFree(ctx->d_counters);
        if (ctx->h_counters)  cudaFreeHost(ctx->h_counters);
        if (ctx->d_patches)   cudaFree(ctx->d_patches);
        if (ctx->d_read_slot) cudaFree(ctx->d_read_slot);
    } else {
        fprintf(stderr, "[rhonet_cuda] warning: unable to select device %d during destroy\n",
                ctx->device_id);
    }
    free(ctx->h_patches);
    free(ctx->patch_pos);
    free(ctx);
}

} /* extern "C" */
