/*
 * RhoNet optimized Apple Silicon Metal GPU walker kernels (4-limb & 5-limb).
 *
 * Architecture:
 *   1. Limb-planar Structure-of-Arrays (SoA): each limb of x_m, y_m, a, b, pref
 *      is stored in its own contiguous uint32_t plane [limb * total_walks + idx],
 *      giving 100% coalesced 128-byte simdgroup cache-line loads/stores.
 *   2. Low-register unrolled CIOS Montgomery multiplication & 1-bit uniform
 *      Fermat inversion (p - 2) for maximum SIMD occupancy and zero divergence.
 *   3. Compact 1-byte branch_j storage (eliminates storing 16-20B x_norm in DRAM).
 *   4. Dual-width specialization:
 *        - rhonet_walk_kernel_4limb: p < 2^127, n < 2^128 (toy, ECCp-97, ECCp-109)
 *        - rhonet_walk_kernel_5limb: p < 2^159, n < 2^160 (ECCp-131)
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
    uint _pad;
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

kernel void rhonet_walk_kernel_4limb(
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
                uint slot = atomic_fetch_add_explicit(event_count, 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_ABANDONED;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = steps_buf[idx];
                    events[slot].a = u128_to_u192(load4(a_buf, idx));
                    events[slot].b = u128_to_u192(load4(b_buf, idx));
                    events[slot].x = u128_to_u192(mont_reduce4(x1_m, p, n0inv32));
                    events[slot].y = u128_to_u192(mont_reduce4(load4(y_m_buf, idx), p, n0inv32));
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
                uint slot = atomic_fetch_add_explicit(event_count, 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = kind;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = steps_new;
                    events[slot].a = u128_to_u192(a_new);
                    events[slot].b = u128_to_u192(b_new);
                    events[slot].x = u128_to_u192(x3_norm);
                    events[slot].y = u128_to_u192(mont_reduce4(y3_m, p, n0inv32));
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
 * 5-LIMB (160-bit) SPECIALIZATION: p < 2^159, n < 2^160 (ECCp-131!)
 * ========================================================================== */

struct u160m {
    uint v[5];
};

struct TableEntry5 {
    u160m rx_m;
    u160m ry_m;
    u160m cj;
    u160m dj;
};

inline u160m load5(const device uint *buf, uint idx) {
    uint base = (idx & ~31u) * 5u + (idx & 31u);
    u160m r;
    r.v[0] = buf[base];
    r.v[1] = buf[base + 32u];
    r.v[2] = buf[base + 64u];
    r.v[3] = buf[base + 96u];
    r.v[4] = buf[base + 128u];
    return r;
}

inline void store5(device uint *buf, uint idx, u160m x) {
    uint base = (idx & ~31u) * 5u + (idx & 31u);
    buf[base]        = x.v[0];
    buf[base + 32u]  = x.v[1];
    buf[base + 64u]  = x.v[2];
    buf[base + 96u]  = x.v[3];
    buf[base + 128u] = x.v[4];
}

inline u192m u160_to_u192(u160m a) {
    u192m r = {{a.v[0], a.v[1], a.v[2], a.v[3], a.v[4], 0u}};
    return r;
}

inline u160m u192_to_u160(u192m a) {
    u160m r = {{a.v[0], a.v[1], a.v[2], a.v[3], a.v[4]}};
    return r;
}

inline bool u160_is_zero(u160m a) {
    return (a.v[0] | a.v[1] | a.v[2] | a.v[3] | a.v[4]) == 0;
}

inline bool u160_ge(u160m a, u160m b) {
    if (a.v[4] != b.v[4]) return a.v[4] > b.v[4];
    if (a.v[3] != b.v[3]) return a.v[3] > b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] > b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] > b.v[1];
    return a.v[0] >= b.v[0];
}

inline u160m u160_add_carry(u160m a, u160m b, thread uint &carry_out) {
    u160m r;
    ulong c = (ulong)a.v[0] + (ulong)b.v[0]; r.v[0] = (uint)c; c >>= 32;
    c += (ulong)a.v[1] + (ulong)b.v[1];      r.v[1] = (uint)c; c >>= 32;
    c += (ulong)a.v[2] + (ulong)b.v[2];      r.v[2] = (uint)c; c >>= 32;
    c += (ulong)a.v[3] + (ulong)b.v[3];      r.v[3] = (uint)c; c >>= 32;
    c += (ulong)a.v[4] + (ulong)b.v[4];      r.v[4] = (uint)c;
    carry_out = (uint)(c >> 32);
    return r;
}

inline u160m u160_sub_raw(u160m a, u160m b) {
    u160m r;
    ulong bw = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        ulong diff = (ulong)a.v[i] - (ulong)b.v[i] - bw;
        r.v[i] = (uint)diff;
        bw = (diff >> 63) & 1ul;
    }
    return r;
}

inline u160m mod_add5(u160m a, u160m b, u160m m) {
    uint carry = 0;
    u160m s = u160_add_carry(a, b, carry);
    return (carry != 0 || u160_ge(s, m)) ? u160_sub_raw(s, m) : s;
}

inline u160m mod_sub5(u160m a, u160m b, u160m m) {
    if (u160_ge(a, b)) return u160_sub_raw(a, b);
    uint unused = 0;
    return u160_sub_raw(u160_add_carry(a, m, unused), b);
}

inline u160m mont_mul5(u160m a, u160m b, u160m p, uint n0inv32) {
    uint t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint bi = b.v[i];
        ulong prod, c;
        prod = (ulong)a.v[0] * bi + t0;      t0 = (uint)prod; c = prod >> 32;
        prod = (ulong)a.v[1] * bi + t1 + c;  t1 = (uint)prod; c = prod >> 32;
        prod = (ulong)a.v[2] * bi + t2 + c;  t2 = (uint)prod; c = prod >> 32;
        prod = (ulong)a.v[3] * bi + t3 + c;  t3 = (uint)prod; c = prod >> 32;
        prod = (ulong)a.v[4] * bi + t4 + c;  t4 = (uint)prod; c = prod >> 32;
        ulong s = (ulong)t5 + c;
        t5 = (uint)s;
        uint t6 = (uint)(s >> 32);

        uint m = t0 * n0inv32;
        prod = (ulong)m * p.v[0] + t0;       c = prod >> 32;
        prod = (ulong)m * p.v[1] + t1 + c;   t0 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[2] + t2 + c;   t1 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[3] + t3 + c;   t2 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[4] + t4 + c;   t3 = (uint)prod; c = prod >> 32;
        s = (ulong)t5 + c;
        t4 = (uint)s;
        t5 = t6 + (uint)(s >> 32);
    }
    u160m res = {{t0, t1, t2, t3, t4}};
    return u160_ge(res, p) ? u160_sub_raw(res, p) : res;
}

inline u160m mont_reduce5(u160m a, u160m p, uint n0inv32) {
    uint t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = a.v[4], t5 = 0;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        uint m = t0 * n0inv32;
        ulong prod, c;
        prod = (ulong)m * p.v[0] + t0;       c = prod >> 32;
        prod = (ulong)m * p.v[1] + t1 + c;   t0 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[2] + t2 + c;   t1 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[3] + t3 + c;   t2 = (uint)prod; c = prod >> 32;
        prod = (ulong)m * p.v[4] + t4 + c;   t3 = (uint)prod; c = prod >> 32;
        ulong s = (ulong)t5 + c;
        t4 = (uint)s;
        t5 = (uint)(s >> 32);
    }
    u160m res = {{t0, t1, t2, t3, t4}};
    return u160_ge(res, p) ? u160_sub_raw(res, p) : res;
}

inline u160m mont_inv5(u160m x_m, u160m p, u160m pm2, u160m one_m, uint n0inv32, uint p_bits) {
    u160m res = one_m;
    for (int bit = (int)p_bits - 1; bit >= 0; bit--) {
        res = mont_mul5(res, res, p, n0inv32);
        if ((pm2.v[bit >> 5] >> (bit & 31)) & 1u) {
            res = mont_mul5(res, x_m, p, n0inv32);
        }
    }
    return res;
}

inline uint branch_index5(u160m x_norm, uint w, uint r_mask) {
    uint limb = w >> 5;
    uint shift = w & 31u;
    uint val = x_norm.v[limb] >> shift;
    if (shift != 0u && limb + 1u < 5u) {
        val |= x_norm.v[limb + 1u] << (32u - shift);
    }
    return val & r_mask;
}

inline bool is_dp5(u160m x_norm, ulong dp_mask) {
    ulong lo = ((ulong)x_norm.v[1] << 32) | (ulong)x_norm.v[0];
    return (lo & dp_mask) == 0;
}

kernel void rhonet_walk_kernel_5limb(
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

    const u160m p = u192_to_u160(params.p);
    const u160m n = u192_to_u160(params.n);
    const u160m pm2 = u192_to_u160(params.p_minus_2);
    const u160m one_m = u192_to_u160(params.one_m);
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
        u160m acc = one_m;
        bool any_active = false;

        for (uint i = 0; i < B; i++) {
            uint idx = i * nthreads + tid;
            if (active_buf[idx] == 0) {
                store5(pref_buf, idx, acc);
                continue;
            }
            any_active = true;
            uint j = (uint)branch_buf[idx];
            u160m x1_m = load5(x_m_buf, idx);
            u160m rx_m = table[j].rx_m;
            u160m d = mod_sub5(rx_m, x1_m, p);
            if (!u160_is_zero(d)) {
                acc = mont_mul5(acc, d, p, n0inv32);
            }
            store5(pref_buf, idx, acc);
        }

        if (!any_active) break;

        u160m inv = mont_inv5(acc, p, pm2, one_m, n0inv32, p_bits);

        for (int i = (int)B - 1; i >= 0; i--) {
            uint idx = (uint)i * nthreads + tid;
            if (active_buf[idx] == 0) continue;

            uint j = (uint)branch_buf[idx];
            u160m x1_m = load5(x_m_buf, idx);
            u160m rx_m = table[j].rx_m;
            u160m d = mod_sub5(rx_m, x1_m, p);

            u160m di;
            if (i > 0) {
                u160m prev_pref = load5(pref_buf, (uint)(i - 1) * nthreads + tid);
                di = mont_mul5(inv, prev_pref, p, n0inv32);
                if (!u160_is_zero(d)) {
                    inv = mont_mul5(inv, d, p, n0inv32);
                }
            } else {
                di = inv;
            }

            if (u160_is_zero(d)) {
                active_buf[idx] = 0;
                local_steps++;
                uint slot = atomic_fetch_add_explicit(event_count, 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_ABANDONED;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = steps_buf[idx];
                    events[slot].a = u160_to_u192(load5(a_buf, idx));
                    events[slot].b = u160_to_u192(load5(b_buf, idx));
                    events[slot].x = u160_to_u192(mont_reduce5(x1_m, p, n0inv32));
                    events[slot].y = u160_to_u192(mont_reduce5(load5(y_m_buf, idx), p, n0inv32));
                }
                continue;
            }

            u160m y1_m = load5(y_m_buf, idx);
            u160m ry_m = table[j].ry_m;

            u160m dy_m = mod_sub5(ry_m, y1_m, p);
            u160m lam_m = mont_mul5(dy_m, di, p, n0inv32);
            u160m lam2_m = mont_mul5(lam_m, lam_m, p, n0inv32);
            u160m x3_m = mod_sub5(mod_sub5(lam2_m, x1_m, p), rx_m, p);
            u160m y3_m = mod_sub5(mont_mul5(lam_m, mod_sub5(x1_m, x3_m, p), p, n0inv32), y1_m, p);

            u160m x3_norm = mont_reduce5(x3_m, p, n0inv32);
            u160m a_new = mod_add5(load5(a_buf, idx), table[j].cj, n);
            u160m b_new = mod_add5(load5(b_buf, idx), table[j].dj, n);
            ulong steps_new = steps_buf[idx] + 1;

            store5(x_m_buf, idx, x3_m);
            store5(y_m_buf, idx, y3_m);
            store5(a_buf, idx, a_new);
            store5(b_buf, idx, b_new);
            steps_buf[idx] = steps_new;
            branch_buf[idx] = (uchar)branch_index5(x3_norm, w, r_mask);
            local_steps++;

            bool hit_dp = is_dp5(x3_norm, dp_mask);
            bool hit_cp = (steps_new & v_mask) == 0;

            if (hit_dp || steps_new >= max_len || hit_cp) {
                uint kind = hit_dp ? EVENT_DP : (steps_new >= max_len ? EVENT_ABANDONED : EVENT_CHECKPOINT);
                if (kind != EVENT_CHECKPOINT) {
                    active_buf[idx] = 0;
                }
                uint slot = atomic_fetch_add_explicit(event_count, 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = kind;
                    events[slot].t = t_buf[idx];
                    events[slot].steps = steps_new;
                    events[slot].a = u160_to_u192(a_new);
                    events[slot].b = u160_to_u192(b_new);
                    events[slot].x = u160_to_u192(x3_norm);
                    events[slot].y = u160_to_u192(mont_reduce5(y3_m, p, n0inv32));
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
