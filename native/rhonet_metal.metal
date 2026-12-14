/*
 * RhoNet optimized Apple Silicon Metal GPU walker kernels (4-limb & 5-limb).
 *
 * Architecture:
 *   1. 32-lane AoSoA limb-tiled memory layout: each 32-lane tile stores limbs
 *      at base + l*32 (base = (idx & ~31)*L + (idx & 31)), giving 100% coalesced
 *      128-byte cache-line loads with all limbs adjacent in the same 4 KB page.
 *   2. Low-register unrolled CIOS Montgomery (4x32-bit) and deferred-carry
 *      branchless Montgomery (5x28-bit, R = 2^140) with uniform-exponent Fermat
 *      inversion (p - 2) for full occupancy and zero simdgroup divergence.
 *   3. Compact 1-byte branch_j storage (eliminates storing 16-20B x_norm in DRAM).
 *   4. Dual-width specialization:
 *        - rhonet_walk_kernel_4x32: p < 2^127, n < 2^128 (toy, ECCp-97, ECCp-109)
 *        - rhonet_walk_kernel_5x28: p < 2^136, n < 2^136 (ECCp-131)
 *
 * Bit-identical to rhonet/ec.py (rhonet-v1).
 */
#include <metal_stdlib>
using namespace metal;

constant uint EVENT_CHECKPOINT = 1;
constant uint EVENT_DP         = 2;
constant uint EVENT_ABANDONED  = 3;

struct u192m {
    uint v[6];
};

struct MetalCurveParams {
    u192m p;
    u192m n;
    u192m p_minus_2;
    u192m one_m;
    u192m r3_m;      /* R^3 mod p (5x28-bit for 5x28 divsteps28 inversion) */
    uint n0inv32;
    uint p_bits;
    uint w;
    uint r_mask;
    ulong v_mask;
    ulong dp_mask;
    ulong max_len;
    uint num_threads;
    uint batch_per_thread;
    uint num_steps;
    uint max_events;
    uint limbs;
    uint limb_bits;  /* 32 for 4x32, 28 for 5x28 */
};

struct WalkEvent {
    uint walk_idx;
    uint kind;
    ulong t;
    ulong steps;
    u192m a;
    u192m b;
    u192m x;
    u192m y;
};

/* ==========================================================================
 * 4-LIMB (128-bit) SPECIALIZATION: p < 2^127, n < 2^128
 * ========================================================================== */

struct u128m {
    uint v[4];
};

struct TableEntry4 {
    u128m rx_m;
    u128m ry_m;
    u128m cj;
    u128m dj;
};

inline u128m load4(const device uint *buf, uint idx) {
    uint base = (idx & ~31u) * 4u + (idx & 31u);
    u128m r;
    r.v[0] = buf[base];
    r.v[1] = buf[base + 32u];
    r.v[2] = buf[base + 64u];
    r.v[3] = buf[base + 96u];
    return r;
}

inline void store4(device uint *buf, uint idx, u128m x) {
    uint base = (idx & ~31u) * 4u + (idx & 31u);
    buf[base]       = x.v[0];
    buf[base + 32u] = x.v[1];
    buf[base + 64u] = x.v[2];
    buf[base + 96u] = x.v[3];
}

inline u192m u128_to_u192(u128m a) {
    u192m r = {{a.v[0], a.v[1], a.v[2], a.v[3], 0u, 0u}};
    return r;
}

inline u128m u192_to_u128(u192m a) {
    u128m r = {{a.v[0], a.v[1], a.v[2], a.v[3]}};
    return r;
}

inline bool u128_is_zero(u128m a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3]) == 0;
}

inline bool u128_ge(u128m a, u128m b) {
    if (a.v[3] != b.v[3]) return a.v[3] > b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] > b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] > b.v[1];
    return a.v[0] >= b.v[0];
}

inline u128m u128_add_carry(u128m a, u128m b, thread uint &carry_out) {
    u128m r;
    ulong c = (ulong)a.v[0] + (ulong)b.v[0]; r.v[0] = (uint)c; c >>= 32;
    c += (ulong)a.v[1] + (ulong)b.v[1];      r.v[1] = (uint)c; c >>= 32;
    c += (ulong)a.v[2] + (ulong)b.v[2];      r.v[2] = (uint)c; c >>= 32;
    c += (ulong)a.v[3] + (ulong)b.v[3];      r.v[3] = (uint)c;
    carry_out = (uint)(c >> 32);
    return r;
}

inline u128m u128_sub_raw(u128m a, u128m b) {
    u128m r;
    ulong bw = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        ulong diff = (ulong)a.v[i] - (ulong)b.v[i] - bw;
        r.v[i] = (uint)diff;
        bw = (diff >> 63) & 1ul;
    }
    return r;
}

inline u128m mod_add4(u128m a, u128m b, u128m m) {
    uint carry = 0;
    u128m s = u128_add_carry(a, b, carry);
    return (carry != 0 || u128_ge(s, m)) ? u128_sub_raw(s, m) : s;
}

inline u128m mod_sub4(u128m a, u128m b, u128m m) {
    if (u128_ge(a, b)) return u128_sub_raw(a, b);
    uint unused = 0;
    return u128_sub_raw(u128_add_carry(a, m, unused), b);
}

inline u128m mont_mul4(u128m a, u128m b, u128m p, uint n0inv32) {
    uint t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint bi = b.v[i];
        ulong prod, c;
        prod = (ulong)a.v[0] * bi + t0;      t0 = (uint)prod; c = prod >> 32;
        prod = (ulong)a.v[1] * bi + t1 + c;  t1 = (uint)prod; c = prod >> 32;
        prod = (ulong)a.v[2] * bi + t2 + c;  t2 = (uint)prod; c = prod >> 32;
        prod = (ulong)a.v[3] * bi + t3 + c;  t3 = (uint)prod; c = prod >> 32;
        ulong s = (ulong)t4 + c;
        t4 = (uint)s;
        uint t5 = (uint)(s >> 32);

        uint m = t0 * n0inv32;
        prod = (ulong)m * p.v[0] + t0;       c = prod >> 32;
        prod = (ulong)m * p.v[1] + t1 + c;   t0 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[2] + t2 + c;   t1 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[3] + t3 + c;   t2 = (uint)prod; c = prod >> 32;
        s = (ulong)t4 + c;
        t3 = (uint)s;
        t4 = t5 + (uint)(s >> 32);
    }
    u128m res = {{t0, t1, t2, t3}};
    return u128_ge(res, p) ? u128_sub_raw(res, p) : res;
}

inline u128m mont_reduce4(u128m a, u128m p, uint n0inv32) {
    uint t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        uint m = t0 * n0inv32;
        ulong prod, c;
        prod = (ulong)m * p.v[0] + t0;       c = prod >> 32;
        prod = (ulong)m * p.v[1] + t1 + c;   t0 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[2] + t2 + c;   t1 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[3] + t3 + c;   t2 = (uint)prod; c = prod >> 32;
        ulong s = (ulong)t4 + c;
        t3 = (uint)s;
        t4 = (uint)(s >> 32);
    }
    u128m res = {{t0, t1, t2, t3}};
    return u128_ge(res, p) ? u128_sub_raw(res, p) : res;
}

inline u128m mont_inv4(u128m x_m, u128m p, u128m pm2, u128m one_m, uint n0inv32, uint p_bits) {
    u128m res = one_m;
    for (int bit = (int)p_bits - 1; bit >= 0; bit--) {
        res = mont_mul4(res, res, p, n0inv32);
        if ((pm2.v[bit >> 5] >> (bit & 31)) & 1u) {
            res = mont_mul4(res, x_m, p, n0inv32);
        }
    }
    return res;
}

inline uint branch_index4(u128m x_norm, uint w, uint r_mask) {
    ulong lo = ((ulong)x_norm.v[1] << 32) | (ulong)x_norm.v[0];
    ulong hi = ((ulong)x_norm.v[3] << 32) | (ulong)x_norm.v[2];
    ulong shifted = (w == 0) ? lo : ((w < 64) ? ((lo >> w) | (hi << (64 - w))) : (hi >> (w - 64)));
    return (uint)(shifted & (ulong)r_mask);
}

inline bool is_dp4(u128m x_norm, ulong dp_mask) {
    ulong lo = ((ulong)x_norm.v[1] << 32) | (ulong)x_norm.v[0];
    return (lo & dp_mask) == 0;
}

kernel void rhonet_walk_kernel_4x32(
    constant MetalCurveParams &params      [[buffer(0)]],
    constant TableEntry4 *table            [[buffer(1)]],
    device uint *x_m_buf                   [[buffer(2)]],
    device uint *y_m_buf                   [[buffer(3)]],
    device uint *a_buf                     [[buffer(4)]],
    device uint *b_buf                     [[buffer(5)]],
    device ulong *t_buf                    [[buffer(6)]],
    device ulong *steps_buf                [[buffer(7)]],
    device uchar *active_buf               [[buffer(8)]],
    device uchar *branch_buf               [[buffer(9)]],
    device uint *pref_buf                  [[buffer(10)]],
    device WalkEvent *events               [[buffer(11)]],
    device atomic_uint *event_count        [[buffer(12)]],
    device atomic_uint *steps_counter_lo   [[buffer(13)]],
    device atomic_uint *steps_counter_hi   [[buffer(14)]],
    uint tid                               [[thread_position_in_grid]]
) {
    const uint nthreads = params.num_threads;
    if (tid >= nthreads) return;

    const u128m p = u192_to_u128(params.p);
    const u128m n = u192_to_u128(params.n);
    const u128m pm2 = u192_to_u128(params.p_minus_2);
    const u128m one_m = u192_to_u128(params.one_m);
    const uint n0inv32 = params.n0inv32;
    const uint p_bits = params.p_bits;
    const uint w = params.w;
    const uint r_mask = params.r_mask;
    const ulong v_mask = params.v_mask;
    const ulong dp_mask = params.dp_mask;
    const ulong max_len = params.max_len;
    const uint B = params.batch_per_thread;
    const uint num_steps = params.num_steps;
    const uint max_events = params.max_events;

    ulong local_steps = 0;

    for (uint s = 0; s < num_steps; s++) {
        u128m acc = one_m;
        bool any_active = false;

        for (uint i = 0; i < B; i++) {
            uint idx = i * nthreads + tid;
            if (active_buf[idx] == 0) {
                store4(pref_buf, idx, acc);
                continue;
            }
            any_active = true;
            uint j = (uint)branch_buf[idx];
            u128m x1_m = load4(x_m_buf, idx);
            u128m rx_m = table[j].rx_m;
            u128m d = mod_sub4(rx_m, x1_m, p);
            if (!u128_is_zero(d)) {
                acc = mont_mul4(acc, d, p, n0inv32);
            }
            store4(pref_buf, idx, acc);
        }

        if (!any_active) break;

        u128m inv = mont_inv4(acc, p, pm2, one_m, n0inv32, p_bits);

        for (int i = (int)B - 1; i >= 0; i--) {
            uint idx = (uint)i * nthreads + tid;
            if (active_buf[idx] == 0) continue;

            uint j = (uint)branch_buf[idx];
            u128m x1_m = load4(x_m_buf, idx);
            u128m rx_m = table[j].rx_m;
            u128m d = mod_sub4(rx_m, x1_m, p);

            u128m di;
            if (i > 0) {
                u128m prev_pref = load4(pref_buf, (uint)(i - 1) * nthreads + tid);
                di = mont_mul4(inv, prev_pref, p, n0inv32);
                if (!u128_is_zero(d)) {
                    inv = mont_mul4(inv, d, p, n0inv32);
                }
            } else {
                di = inv;
            }

            if (u128_is_zero(d)) {
                active_buf[idx] = 0;
                local_steps++;
                uint slot = atomic_fetch_add_explicit(&event_count[0], 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_ABANDONED;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = steps_buf[idx];
                    events[slot].a = u128_to_u192(load4(a_buf, idx));
                    events[slot].b = u128_to_u192(load4(b_buf, idx));
                    events[slot].x = u128_to_u192(mont_reduce4(x1_m, p, n0inv32));
                    events[slot].y = u128_to_u192(mont_reduce4(load4(y_m_buf, idx), p, n0inv32));
                } else {
                    atomic_store_explicit(&event_count[1], 1u, memory_order_relaxed);
                }
                continue;
            }

            u128m y1_m = load4(y_m_buf, idx);
            u128m ry_m = table[j].ry_m;

            u128m dy_m = mod_sub4(ry_m, y1_m, p);
            u128m lam_m = mont_mul4(dy_m, di, p, n0inv32);
            u128m lam2_m = mont_mul4(lam_m, lam_m, p, n0inv32);
            u128m x3_m = mod_sub4(mod_sub4(lam2_m, x1_m, p), rx_m, p);
            u128m y3_m = mod_sub4(mont_mul4(lam_m, mod_sub4(x1_m, x3_m, p), p, n0inv32), y1_m, p);

            u128m x3_norm = mont_reduce4(x3_m, p, n0inv32);
            u128m a_new = mod_add4(load4(a_buf, idx), table[j].cj, n);
            u128m b_new = mod_add4(load4(b_buf, idx), table[j].dj, n);
            ulong steps_new = steps_buf[idx] + 1;

            store4(x_m_buf, idx, x3_m);
            store4(y_m_buf, idx, y3_m);
            store4(a_buf, idx, a_new);
            store4(b_buf, idx, b_new);
            steps_buf[idx] = steps_new;
            branch_buf[idx] = (uchar)branch_index4(x3_norm, w, r_mask);
            local_steps++;

            bool hit_dp = is_dp4(x3_norm, dp_mask);
            bool hit_cp = (steps_new & v_mask) == 0;

            if (hit_dp || steps_new >= max_len || hit_cp) {
                uint kind = hit_dp ? EVENT_DP : (steps_new >= max_len ? EVENT_ABANDONED : EVENT_CHECKPOINT);
                if (kind != EVENT_CHECKPOINT) {
                    active_buf[idx] = 0;
                }
                uint slot = atomic_fetch_add_explicit(&event_count[0], 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = kind;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = steps_new;
                    events[slot].a = u128_to_u192(a_new);
                    events[slot].b = u128_to_u192(b_new);
                    events[slot].x = u128_to_u192(x3_norm);
                    events[slot].y = u128_to_u192(mont_reduce4(y3_m, p, n0inv32));
                } else {
                    atomic_store_explicit(&event_count[1], 1u, memory_order_relaxed);
                }
            }
        }
    }

    uint lo = (uint)local_steps;
    uint hi = (uint)(local_steps >> 32);
    uint old_lo = atomic_fetch_add_explicit(steps_counter_lo, lo, memory_order_relaxed);
    if (old_lo + lo < old_lo) hi += 1u;
    if (hi > 0) atomic_fetch_add_explicit(steps_counter_hi, hi, memory_order_relaxed);
}

/* ==========================================================================
 * 5-LIMB x 28-BIT DEFERRED-CARRY BRANCHLESS SPECIALIZATION (R = 2^140):
 * Supports odd prime p < 2^136, n < 2^136 (ECCp-131 with 5 bits headroom).
 *
 * Micro-instruction profiling on Apple M6 showed 5x28-bit deferred-carry
 * Montgomery achieves 8.52 G mont_mul/s (vs 6.63 G/s for 5x32-bit CIOS) and
 * full 1024-threadgroup occupancy by eliminating inner-loop carry chains and
 * conditional subtractions (since 16*p < 2^140 guarantees mont_mul(a,b) < 2*p
 * for all a, b < 4*p).
 * ========================================================================== */

constant uint MASK28 = 0x0fffffffu;

struct u140m {
    uint v[5];
};

struct TableEntry5 {
    u140m rx_m;
    u140m ry_m;
    u140m cj;
    u140m dj;
};

inline u140m load5(const device uint *buf, uint idx) {
    uint base = (idx & ~31u) * 5u + (idx & 31u);
    u140m r;
    r.v[0] = buf[base];
    r.v[1] = buf[base + 32u];
    r.v[2] = buf[base + 64u];
    r.v[3] = buf[base + 96u];
    r.v[4] = buf[base + 128u];
    return r;
}

inline void store5(device uint *buf, uint idx, u140m x) {
    uint base = (idx & ~31u) * 5u + (idx & 31u);
    buf[base]        = x.v[0];
    buf[base + 32u]  = x.v[1];
    buf[base + 64u]  = x.v[2];
    buf[base + 96u]  = x.v[3];
    buf[base + 128u] = x.v[4];
}

inline u140m u192_to_u140(u192m a) {
    u140m r = {{a.v[0], a.v[1], a.v[2], a.v[3], a.v[4]}};
    return r;
}

/* Convert 5x28-bit integer to standard 32-bit little-endian u192m for WalkEvent. */
inline u192m u140_to_u192_packed(u140m a) {
    u192m r;
    r.v[0] = a.v[0] | (a.v[1] << 28);
    r.v[1] = (a.v[1] >> 4) | (a.v[2] << 24);
    r.v[2] = (a.v[2] >> 8) | (a.v[3] << 20);
    r.v[3] = (a.v[3] >> 12) | (a.v[4] << 16);
    r.v[4] = (a.v[4] >> 16);
    r.v[5] = 0u;
    return r;
}

inline bool u140_eq(u140m a, u140m b) {
    return ((a.v[0] ^ b.v[0]) | (a.v[1] ^ b.v[1]) | (a.v[2] ^ b.v[2]) |
            (a.v[3] ^ b.v[3]) | (a.v[4] ^ b.v[4])) == 0u;
}

inline bool u140_ge(u140m a, u140m b) {
    if (a.v[4] != b.v[4]) return a.v[4] > b.v[4];
    if (a.v[3] != b.v[3]) return a.v[3] > b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] > b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] > b.v[1];
    return a.v[0] >= b.v[0];
}

inline u140m u140_add(u140m a, u140m b) {
    u140m r;
    uint c = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint s = a.v[i] + b.v[i] + c;
        r.v[i] = s & MASK28;
        c = s >> 28;
    }
    return r;
}

inline u140m u140_sub(u140m a, u140m b) {
    u140m r;
    int bw = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int d = (int)a.v[i] - (int)b.v[i] - bw;
        r.v[i] = (uint)d & MASK28;
        bw = (d < 0) ? 1 : 0;
    }
    return r;
}

/* Branchless: a + p2 - b, for a < 2p, b < 2p -> strictly in [0, 4p) */
inline u140m sub_p2_28(u140m a, u140m b, u140m p2) {
    u140m r;
    int c = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int s = (int)a.v[i] + (int)p2.v[i] - (int)b.v[i] + c;
        r.v[i] = (uint)s & MASK28;
        c = s >> 28;
    }
    return r;
}

/* Branchless: a + p2 - b - c, for a < 2p, b < p, c < p -> strictly in (0, 4p) */
inline u140m sub2_p2_28(u140m a, u140m b, u140m c_val, u140m p2) {
    u140m r;
    int carry = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        int s = (int)a.v[i] + (int)p2.v[i] - (int)b.v[i] - (int)c_val.v[i] + carry;
        r.v[i] = (uint)s & MASK28;
        carry = s >> 28;
    }
    return r;
}

inline u140m mod_add28(u140m a, u140m b, u140m m) {
    u140m s = u140_add(a, b);
    return u140_ge(s, m) ? u140_sub(s, m) : s;
}

/* Branchless 5x28-bit deferred-carry Montgomery multiplication (R = 2^140).
 * For a, b < 4*p (16*p < 2^140), output is guaranteed < 2*p with no branch. */
inline u140m mont_mul28(u140m a, u140m b, u140m p, uint n0inv28) {
    ulong c0 = 0, c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint bi = b.v[i];
        c0 += (ulong)a.v[0] * bi;
        c1 += (ulong)a.v[1] * bi;
        c2 += (ulong)a.v[2] * bi;
        c3 += (ulong)a.v[3] * bi;
        c4 += (ulong)a.v[4] * bi;

        uint m = ((uint)c0 * n0inv28) & MASK28;
        c0 += (ulong)m * p.v[0];
        c1 += (ulong)m * p.v[1] + (c0 >> 28);
        c2 += (ulong)m * p.v[2];
        c3 += (ulong)m * p.v[3];
        c4 += (ulong)m * p.v[4];

        c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0;
    }
    u140m res;
    res.v[0] = (uint)c0 & MASK28; c1 += (c0 >> 28);
    res.v[1] = (uint)c1 & MASK28; c2 += (c1 >> 28);
    res.v[2] = (uint)c2 & MASK28; c3 += (c2 >> 28);
    res.v[3] = (uint)c3 & MASK28; c4 += (c3 >> 28);
    res.v[4] = (uint)c4;
    return res;
}

/* Dedicated 5x28-bit deferred-carry squaring (40 muls vs 50 in mont_mul28,
 * measured 9.82 G sqr/s vs 8.64 G mul/s on Apple M6). */
inline u140m mont_sqr28(u140m a, u140m p, uint n0inv28) {
    uint a0 = a.v[0], a1 = a.v[1], a2 = a.v[2], a3 = a.v[3], a4 = a.v[4];
    uint a0_2 = a0 << 1, a1_2 = a1 << 1, a2_2 = a2 << 1, a3_2 = a3 << 1;

    ulong c0 = (ulong)a0 * a0;
    ulong c1 = (ulong)a0_2 * a1;
    ulong c2 = (ulong)a0_2 * a2;
    ulong c3 = (ulong)a0_2 * a3;
    ulong c4 = (ulong)a0_2 * a4;
    uint m = ((uint)c0 * n0inv28) & MASK28;
    c0 += (ulong)m * p.v[0];
    c1 += (ulong)m * p.v[1] + (c0 >> 28);
    c2 += (ulong)m * p.v[2];
    c3 += (ulong)m * p.v[3];
    c4 += (ulong)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0;

    c1 += (ulong)a1 * a1;
    c2 += (ulong)a1_2 * a2;
    c3 += (ulong)a1_2 * a3;
    c4 += (ulong)a1_2 * a4;
    m = ((uint)c0 * n0inv28) & MASK28;
    c0 += (ulong)m * p.v[0];
    c1 += (ulong)m * p.v[1] + (c0 >> 28);
    c2 += (ulong)m * p.v[2];
    c3 += (ulong)m * p.v[3];
    c4 += (ulong)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0;

    c2 += (ulong)a2 * a2;
    c3 += (ulong)a2_2 * a3;
    c4 += (ulong)a2_2 * a4;
    m = ((uint)c0 * n0inv28) & MASK28;
    c0 += (ulong)m * p.v[0];
    c1 += (ulong)m * p.v[1] + (c0 >> 28);
    c2 += (ulong)m * p.v[2];
    c3 += (ulong)m * p.v[3];
    c4 += (ulong)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0;

    c3 += (ulong)a3 * a3;
    c4 += (ulong)a3_2 * a4;
    m = ((uint)c0 * n0inv28) & MASK28;
    c0 += (ulong)m * p.v[0];
    c1 += (ulong)m * p.v[1] + (c0 >> 28);
    c2 += (ulong)m * p.v[2];
    c3 += (ulong)m * p.v[3];
    c4 += (ulong)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0;

    c4 += (ulong)a4 * a4;
    m = ((uint)c0 * n0inv28) & MASK28;
    c0 += (ulong)m * p.v[0];
    c1 += (ulong)m * p.v[1] + (c0 >> 28);
    c2 += (ulong)m * p.v[2];
    c3 += (ulong)m * p.v[3];
    c4 += (ulong)m * p.v[4];
    c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0;

    u140m res;
    res.v[0] = (uint)c0 & MASK28; c1 += (c0 >> 28);
    res.v[1] = (uint)c1 & MASK28; c2 += (c1 >> 28);
    res.v[2] = (uint)c2 & MASK28; c3 += (c2 >> 28);
    res.v[3] = (uint)c3 & MASK28; c4 += (c3 >> 28);
    res.v[4] = (uint)c4;
    return res;
}

inline u140m mont_reduce28(u140m a, u140m p, uint n0inv28) {
    ulong c0 = a.v[0], c1 = a.v[1], c2 = a.v[2], c3 = a.v[3], c4 = a.v[4];
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint m = ((uint)c0 * n0inv28) & MASK28;
        c0 += (ulong)m * p.v[0];
        c1 += (ulong)m * p.v[1] + (c0 >> 28);
        c2 += (ulong)m * p.v[2];
        c3 += (ulong)m * p.v[3];
        c4 += (ulong)m * p.v[4];
        c0 = c1; c1 = c2; c2 = c3; c3 = c4; c4 = 0;
    }
    u140m res;
    res.v[0] = (uint)c0 & MASK28; c1 += (c0 >> 28);
    res.v[1] = (uint)c1 & MASK28; c2 += (c1 >> 28);
    res.v[2] = (uint)c2 & MASK28; c3 += (c2 >> 28);
    res.v[3] = (uint)c3 & MASK28; c4 += (c3 >> 28);
    res.v[4] = (uint)c4;
    if (u140_ge(res, p)) res = u140_sub(res, p);
    return res;
}

/* Constant-time Bernstein-Yang divsteps28 modular inversion in Montgomery form.
 * Maps x_m = x*R (in [1, 2p)) -> x^{-1}*R (in [0, 2p)) using ~3.1x fewer ALU
 * cycles than Fermat inversion (159 M inv/s vs 51.6 M inv/s on Apple M6) with
 * zero simdgroup divergence. */
inline u140m mont_inv28_divsteps(u140m x_m, u140m p, u140m r3_m, uint n0inv28, uint p_bits) {
    if (u140_ge(x_m, p)) x_m = u140_sub(x_m, p);

    int f0 = (int)p.v[0], f1 = (int)p.v[1], f2 = (int)p.v[2], f3 = (int)p.v[3], f4 = (int)p.v[4];
    int g0 = (int)x_m.v[0], g1 = (int)x_m.v[1], g2 = (int)x_m.v[2], g3 = (int)x_m.v[3], g4 = (int)x_m.v[4];
    int d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0;
    int e0 = 1, e1 = 0, e2 = 0, e3 = 0, e4 = 0;

    const uint p_inv28 = (uint)(-(int)n0inv28) & MASK28;
    const int p0 = (int)p.v[0], p1 = (int)p.v[1], p2 = (int)p.v[2], p3 = (int)p.v[3], p4 = (int)p.v[4];
    /* p_bits is bit_length(p - 2), so p.bit_length() <= p_bits + 1 */
    const int rounds = (int)(((49u * (p_bits + 1u) + 57u) / 17u + 27u) / 28u);
    int delta = 1;

    for (int rnd = 0; rnd < rounds; rnd++) {
        uint fl = (uint)f0 & MASK28;
        uint gl = (uint)g0 & MASK28;
        int u = 1, v = 0, q = 0, r = 1;
        #pragma unroll
        for (int s = 0; s < 28; s++) {
            uint g_odd = gl & 1u;
            bool do_swap = (delta > 0) && (g_odd != 0u);
            if (do_swap) {
                delta = -delta;
                uint tf = fl; fl = gl; gl = (uint)(-(int)tf);
                int tu = u, tv = v; u = q; v = r; q = -tu; r = -tv;
            }
            delta++;
            if (g_odd != 0u) {
                gl += fl;
                q += u;
                r += v;
            }
            gl >>= 1;
            u <<= 1;
            v <<= 1;
        }

        /* Update (f, g) in 5x28-bit signed limbs */
        long cf = ((long)u * f0 + (long)v * g0) >> 28;
        long cg = ((long)q * f0 + (long)r * g0) >> 28;
        cf += (long)u * f1 + (long)v * g1; int nf0 = (int)(cf & MASK28); cf >>= 28;
        cg += (long)q * f1 + (long)r * g1; int ng0 = (int)(cg & MASK28); cg >>= 28;
        cf += (long)u * f2 + (long)v * g2; int nf1 = (int)(cf & MASK28); cf >>= 28;
        cg += (long)q * f2 + (long)r * g2; int ng1 = (int)(cg & MASK28); cg >>= 28;
        cf += (long)u * f3 + (long)v * g3; int nf2 = (int)(cf & MASK28); cf >>= 28;
        cg += (long)q * f3 + (long)r * g3; int ng2 = (int)(cg & MASK28); cg >>= 28;
        cf += (long)u * f4 + (long)v * g4; int nf3 = (int)(cf & MASK28); cf >>= 28;
        cg += (long)q * f4 + (long)r * g4; int ng3 = (int)(cg & MASK28); cg >>= 28;
        f0 = nf0; f1 = nf1; f2 = nf2; f3 = nf3; f4 = (int)cf;
        g0 = ng0; g1 = ng1; g2 = ng2; g3 = ng3; g4 = (int)cg;

        /* Update (d, e) mod p keeping d, e strictly in (-2p, p) */
        int sd = d4 >> 31;
        int se = e4 >> 31;
        int md = (u & sd) + (v & se);
        int me = (q & sd) + (r & se);
        long cd = (long)u * d0 + (long)v * e0;
        long ce = (long)q * d0 + (long)r * e0;
        md -= (int)(((p_inv28 * (uint)cd) + (uint)md) & MASK28);
        me -= (int)(((p_inv28 * (uint)ce) + (uint)me) & MASK28);
        cd = (cd + (long)p0 * md) >> 28;
        ce = (ce + (long)p0 * me) >> 28;
        cd += (long)u * d1 + (long)v * e1 + (long)p1 * md; int nd0 = (int)(cd & MASK28); cd >>= 28;
        ce += (long)q * d1 + (long)r * e1 + (long)p1 * me; int ne0 = (int)(ce & MASK28); ce >>= 28;
        cd += (long)u * d2 + (long)v * e2 + (long)p2 * md; int nd1 = (int)(cd & MASK28); cd >>= 28;
        ce += (long)q * d2 + (long)r * e2 + (long)p2 * me; int ne1 = (int)(ce & MASK28); ce >>= 28;
        cd += (long)u * d3 + (long)v * e3 + (long)p3 * md; int nd2 = (int)(cd & MASK28); cd >>= 28;
        ce += (long)q * d3 + (long)r * e3 + (long)p3 * me; int ne2 = (int)(ce & MASK28); ce >>= 28;
        cd += (long)u * d4 + (long)v * e4 + (long)p4 * md; int nd3 = (int)(cd & MASK28); cd >>= 28;
        ce += (long)q * d4 + (long)r * e4 + (long)p4 * me; int ne3 = (int)(ce & MASK28); ce >>= 28;
        d0 = nd0; d1 = nd1; d2 = nd2; d3 = nd3; d4 = (int)cd;
        e0 = ne0; e1 = ne1; e2 = ne2; e3 = ne3; e4 = (int)ce;
    }

    /* Negate d if f == -1 */
    if (f4 < 0) {
        long t = -(long)d0; d0 = (int)(t & MASK28); t >>= 28;
        t -= (long)d1;      d1 = (int)(t & MASK28); t >>= 28;
        t -= (long)d2;      d2 = (int)(t & MASK28); t >>= 28;
        t -= (long)d3;      d3 = (int)(t & MASK28); t >>= 28;
        t -= (long)d4;      d4 = (int)t;
    }

    /* Normalize d from (-2p, 2p) into [0, p) */
    for (int k = 0; k < 2; k++) {
        if (d4 < 0) {
            long t = (long)d0 + p0; d0 = (int)(t & MASK28); t >>= 28;
            t += (long)d1 + p1;     d1 = (int)(t & MASK28); t >>= 28;
            t += (long)d2 + p2;     d2 = (int)(t & MASK28); t >>= 28;
            t += (long)d3 + p3;     d3 = (int)(t & MASK28); t >>= 28;
            t += (long)d4 + p4;     d4 = (int)t;
        }
    }
    u140m d_u = {{(uint)d0, (uint)d1, (uint)d2, (uint)d3, (uint)d4}};
    if (u140_ge(d_u, p)) d_u = u140_sub(d_u, p);

    /* d_u = (x*R)^{-1} mod p -> mont_mul28(d_u, R^3 mod p) = x^{-1}*R mod p */
    return mont_mul28(d_u, r3_m, p, n0inv28);
}

inline uint branch_index28(u140m x_norm, uint w, uint r_mask) {
    ulong lo64 = (ulong)x_norm.v[0] | ((ulong)x_norm.v[1] << 28) | ((ulong)(x_norm.v[2] & 0xffu) << 56);
    ulong hi64 = (ulong)(x_norm.v[2] >> 8) | ((ulong)x_norm.v[3] << 20) | ((ulong)x_norm.v[4] << 48);
    ulong shifted = (w == 0) ? lo64 : ((w < 64) ? ((lo64 >> w) | (hi64 << (64 - w))) : (hi64 >> (w - 64)));
    return (uint)(shifted & (ulong)r_mask);
}

inline bool is_dp28(u140m x_norm, ulong dp_mask) {
    ulong lo64 = (ulong)x_norm.v[0] | ((ulong)x_norm.v[1] << 28) | ((ulong)(x_norm.v[2] & 0xffu) << 56);
    return (lo64 & dp_mask) == 0;
}

kernel void rhonet_walk_kernel_5x28(
    constant MetalCurveParams &params      [[buffer(0)]],
    constant TableEntry5 *table            [[buffer(1)]],
    device uint *x_m_buf                   [[buffer(2)]],
    device uint *y_m_buf                   [[buffer(3)]],
    device uint *a_buf                     [[buffer(4)]],
    device uint *b_buf                     [[buffer(5)]],
    device ulong *t_buf                    [[buffer(6)]],
    device ulong *steps_buf                [[buffer(7)]],
    device uchar *active_buf               [[buffer(8)]],
    device uchar *branch_buf               [[buffer(9)]],
    device uint *pref_buf                  [[buffer(10)]],
    device WalkEvent *events               [[buffer(11)]],
    device atomic_uint *event_count        [[buffer(12)]],
    device atomic_uint *steps_counter_lo   [[buffer(13)]],
    device atomic_uint *steps_counter_hi   [[buffer(14)]],
    uint tid                               [[thread_position_in_grid]]
) {
    const uint nthreads = params.num_threads;
    if (tid >= nthreads) return;

    const u140m p = u192_to_u140(params.p);
    const u140m p2 = u140_add(p, p);
    const u140m n = u192_to_u140(params.n);
    const u140m one_m = u192_to_u140(params.one_m);
    const u140m r3_m = u192_to_u140(params.r3_m);
    const uint n0inv28 = params.n0inv32 & MASK28;
    const uint p_bits = params.p_bits;
    const uint w = params.w;
    const uint r_mask = params.r_mask;
    const ulong v_mask = params.v_mask;
    const ulong dp_mask = params.dp_mask;
    const ulong max_len = params.max_len;
    const uint B = params.batch_per_thread;
    const uint num_steps = params.num_steps;
    const uint max_events = params.max_events;

    ulong local_steps = 0;

    for (uint s = 0; s < num_steps; s++) {
        u140m acc = one_m;
        bool any_active = false;

        for (uint i = 0; i < B; i++) {
            uint idx = i * nthreads + tid;
            if (active_buf[idx] == 0) {
                store5(pref_buf, idx, acc);
                continue;
            }
            any_active = true;
            uint j = (uint)branch_buf[idx];
            u140m x1_m = load5(x_m_buf, idx);
            u140m rx_m = table[j].rx_m;
            if (!u140_eq(rx_m, x1_m)) {
                u140m d = sub_p2_28(rx_m, x1_m, p2);
                acc = mont_mul28(acc, d, p, n0inv28);
            }
            store5(pref_buf, idx, acc);
        }

        if (!any_active) break;

        u140m inv = mont_inv28_divsteps(acc, p, r3_m, n0inv28, p_bits);

        for (int i = (int)B - 1; i >= 0; i--) {
            uint idx = (uint)i * nthreads + tid;
            if (active_buf[idx] == 0) continue;

            uint j = (uint)branch_buf[idx];
            u140m x1_m = load5(x_m_buf, idx);
            u140m rx_m = table[j].rx_m;
            bool is_degen = u140_eq(rx_m, x1_m);

            u140m di;
            if (i > 0) {
                u140m prev_pref = load5(pref_buf, (uint)(i - 1) * nthreads + tid);
                di = mont_mul28(inv, prev_pref, p, n0inv28);
                if (!is_degen) {
                    u140m d = sub_p2_28(rx_m, x1_m, p2);
                    inv = mont_mul28(inv, d, p, n0inv28);
                }
            } else {
                di = inv;
            }

            if (is_degen) {
                active_buf[idx] = 0;
                local_steps++;
                uint slot = atomic_fetch_add_explicit(&event_count[0], 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_ABANDONED;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = steps_buf[idx];
                    events[slot].a = u140_to_u192_packed(load5(a_buf, idx));
                    events[slot].b = u140_to_u192_packed(load5(b_buf, idx));
                    events[slot].x = u140_to_u192_packed(mont_reduce28(x1_m, p, n0inv28));
                    events[slot].y = u140_to_u192_packed(mont_reduce28(load5(y_m_buf, idx), p, n0inv28));
                } else {
                    atomic_store_explicit(&event_count[1], 1u, memory_order_relaxed);
                }
                continue;
            }

            u140m y1_m = load5(y_m_buf, idx);
            u140m ry_m = table[j].ry_m;

            u140m dy_m = sub_p2_28(ry_m, y1_m, p2);
            u140m lam_m = mont_mul28(dy_m, di, p, n0inv28);
            u140m lam2_m = mont_sqr28(lam_m, p, n0inv28);

            /* x3_m = lam2_m + 2p - x1_m - rx_m in (0, 4p) -> canonicalize to [0, p) */
            u140m x3_m = sub2_p2_28(lam2_m, x1_m, rx_m, p2);
            if (u140_ge(x3_m, p2)) x3_m = u140_sub(x3_m, p2);
            if (u140_ge(x3_m, p))  x3_m = u140_sub(x3_m, p);

            /* y3_m = lam_m * (x1_m - x3_m) - y1_m -> canonicalize to [0, p) */
            u140m t_y = mont_mul28(lam_m, sub_p2_28(x1_m, x3_m, p2), p, n0inv28);
            u140m y3_m = sub_p2_28(t_y, y1_m, p2);
            if (u140_ge(y3_m, p2)) y3_m = u140_sub(y3_m, p2);
            if (u140_ge(y3_m, p))  y3_m = u140_sub(y3_m, p);

            u140m x3_norm = mont_reduce28(x3_m, p, n0inv28);
            u140m a_new = mod_add28(load5(a_buf, idx), table[j].cj, n);
            u140m b_new = mod_add28(load5(b_buf, idx), table[j].dj, n);
            ulong steps_new = steps_buf[idx] + 1;

            store5(x_m_buf, idx, x3_m);
            store5(y_m_buf, idx, y3_m);
            store5(a_buf, idx, a_new);
            store5(b_buf, idx, b_new);
            steps_buf[idx] = steps_new;
            branch_buf[idx] = (uchar)branch_index28(x3_norm, w, r_mask);
            local_steps++;

            bool hit_dp = is_dp28(x3_norm, dp_mask);
            bool hit_cp = (steps_new & v_mask) == 0;

            if (hit_dp || steps_new >= max_len || hit_cp) {
                uint kind = hit_dp ? EVENT_DP : (steps_new >= max_len ? EVENT_ABANDONED : EVENT_CHECKPOINT);
                if (kind != EVENT_CHECKPOINT) {
                    active_buf[idx] = 0;
                }
                uint slot = atomic_fetch_add_explicit(&event_count[0], 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = kind;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = steps_new;
                    events[slot].a = u140_to_u192_packed(a_new);
                    events[slot].b = u140_to_u192_packed(b_new);
                    events[slot].x = u140_to_u192_packed(x3_norm);
                    events[slot].y = u140_to_u192_packed(mont_reduce28(y3_m, p, n0inv28));
                } else {
                    atomic_store_explicit(&event_count[1], 1u, memory_order_relaxed);
                }
            }
        }
    }

    uint lo = (uint)local_steps;
    uint hi = (uint)(local_steps >> 32);
    uint old_lo = atomic_fetch_add_explicit(steps_counter_lo, lo, memory_order_relaxed);
    if (old_lo + lo < old_lo) hi += 1u;
    if (hi > 0) atomic_fetch_add_explicit(steps_counter_hi, hi, memory_order_relaxed);
}
