/*
 * RhoNet Metal GPU walker kernel for Apple Silicon.
 *
 * Uses 4-limb (4 x uint32_t = 128-bit) CIOS Montgomery arithmetic with native
 * 32-bit GPU ALUs and uniform-exponent Fermat inversion (p - 2) for zero
 * simdgroup divergence.
 *
 * Bit-identical to rhonet/ec.py (rhonet-v1) for any odd prime p < 2^127.
 */
#include <metal_stdlib>
using namespace metal;

struct u128m {
    uint v[4];
};

struct WalkState {
    u128m x_m;       /* x * 2^128 mod p */
    u128m y_m;       /* y * 2^128 mod p */
    u128m x_norm;    /* x mod p */
    u128m a;         /* mod n */
    u128m b;         /* mod n */
    ulong t;
    ulong steps;
    uint active;     /* 1 = running, 0 = finished/abandoned */
    uint _pad;
};

struct TableEntry {
    u128m rx_m;
    u128m ry_m;
    u128m cj;
    u128m dj;
};

struct MetalCurveParams {
    u128m p;
    u128m n;
    u128m p_minus_2;
    u128m one_m;     /* 2^128 mod p */
    uint n0inv32;    /* -p^{-1} mod 2^32 */
    uint p_bits;     /* bit length of p - 2 */
    uint w;
    uint r_mask;     /* r - 1 */
    ulong v_mask;    /* (1ULL << v) - 1 */
    ulong dp_mask;   /* (1ULL << w) - 1 */
    ulong max_len;
    uint num_threads;
    uint batch_per_thread;
    uint num_steps;
    uint max_events;
};

constant uint EVENT_CHECKPOINT = 1;
constant uint EVENT_DP         = 2;
constant uint EVENT_ABANDONED  = 3;

struct WalkEvent {
    uint walk_idx;
    uint kind;
    ulong t;
    ulong steps;
    u128m a;
    u128m b;
    u128m x;
    u128m y;
};

inline bool u128_eq(u128m a, u128m b) {
    return (a.v[0] == b.v[0]) && (a.v[1] == b.v[1]) &&
           (a.v[2] == b.v[2]) && (a.v[3] == b.v[3]);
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
    ulong c = (ulong)a.v[0] + (ulong)b.v[0];
    r.v[0] = (uint)c; c >>= 32;
    c += (ulong)a.v[1] + (ulong)b.v[1];
    r.v[1] = (uint)c; c >>= 32;
    c += (ulong)a.v[2] + (ulong)b.v[2];
    r.v[2] = (uint)c; c >>= 32;
    c += (ulong)a.v[3] + (ulong)b.v[3];
    r.v[3] = (uint)c;
    carry_out = (uint)(c >> 32);
    return r;
}

inline u128m u128_sub_raw(u128m a, u128m b) {
    u128m r;
    ulong bw = 0;
    for (int i = 0; i < 4; i++) {
        ulong diff = (ulong)a.v[i] - (ulong)b.v[i] - bw;
        r.v[i] = (uint)diff;
        bw = (diff >> 63) & 1ul;
    }
    return r;
}

inline u128m mod_add(u128m a, u128m b, u128m m) {
    uint carry = 0;
    u128m s = u128_add_carry(a, b, carry);
    return (carry != 0 || u128_ge(s, m)) ? u128_sub_raw(s, m) : s;
}

inline u128m mod_sub(u128m a, u128m b, u128m m) {
    if (u128_ge(a, b)) {
        return u128_sub_raw(a, b);
    }
    uint unused_carry = 0;
    return u128_sub_raw(u128_add_carry(a, m, unused_carry), b);
}

/* 4-limb CIOS Montgomery multiplication: a * b * 2^{-128} mod p */
inline u128m mont_mul(u128m a, u128m b, u128m p, uint n0inv32) {
    uint t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;

    for (int i = 0; i < 4; i++) {
        uint bi = b.v[i];
        ulong prod, c;

        prod = (ulong)a.v[0] * (ulong)bi + (ulong)t0;
        t0 = (uint)prod; c = prod >> 32;

        prod = (ulong)a.v[1] * (ulong)bi + (ulong)t1 + c;
        t1 = (uint)prod; c = prod >> 32;

        prod = (ulong)a.v[2] * (ulong)bi + (ulong)t2 + c;
        t2 = (uint)prod; c = prod >> 32;

        prod = (ulong)a.v[3] * (ulong)bi + (ulong)t3 + c;
        t3 = (uint)prod; c = prod >> 32;

        ulong s = (ulong)t4 + c;
        t4 = (uint)s;
        uint t5 = (uint)(s >> 32);

        uint m = t0 * n0inv32;

        prod = (ulong)m * (ulong)p.v[0] + (ulong)t0;
        c = prod >> 32;

        prod = (ulong)m * (ulong)p.v[1] + (ulong)t1 + c;
        t0 = (uint)prod; c = prod >> 32;

        prod = (ulong)m * (ulong)p.v[2] + (ulong)t2 + c;
        t1 = (uint)prod; c = prod >> 32;

        prod = (ulong)m * (ulong)p.v[3] + (ulong)t3 + c;
        t2 = (uint)prod; c = prod >> 32;

        s = (ulong)t4 + c;
        t3 = (uint)s;
        t4 = t5 + (uint)(s >> 32);
    }

    u128m res = {{t0, t1, t2, t3}};
    return u128_ge(res, p) ? u128_sub_raw(res, p) : res;
}

/* Convert out of Montgomery form: a * 2^{-128} mod p */
inline u128m mont_reduce(u128m a, u128m p, uint n0inv32) {
    uint t0 = a.v[0], t1 = a.v[1], t2 = a.v[2], t3 = a.v[3], t4 = 0;

    for (int i = 0; i < 4; i++) {
        uint m = t0 * n0inv32;
        ulong prod, c;

        prod = (ulong)m * (ulong)p.v[0] + (ulong)t0;
        c = prod >> 32;

        prod = (ulong)m * (ulong)p.v[1] + (ulong)t1 + c;
        t0 = (uint)prod; c = prod >> 32;

        prod = (ulong)m * (ulong)p.v[2] + (ulong)t2 + c;
        t1 = (uint)prod; c = prod >> 32;

        prod = (ulong)m * (ulong)p.v[3] + (ulong)t3 + c;
        t2 = (uint)prod; c = prod >> 32;

        ulong s = (ulong)t4 + c;
        t3 = (uint)s;
        t4 = (uint)(s >> 32);
    }

    u128m res = {{t0, t1, t2, t3}};
    return u128_ge(res, p) ? u128_sub_raw(res, p) : res;
}

/* Uniform-exponent Fermat inversion in Montgomery form:
 * maps (x * R) -> (x^{-1} * R) mod p with zero simdgroup divergence. */
inline u128m mont_inv(u128m x_m, u128m p, u128m p_minus_2, u128m one_m, uint n0inv32, uint p_bits) {
    u128m res = one_m;
    for (int bit = (int)p_bits - 1; bit >= 0; bit--) {
        res = mont_mul(res, res, p, n0inv32);
        uint limb = p_minus_2.v[bit >> 5];
        if ((limb >> (bit & 31)) & 1u) {
            res = mont_mul(res, x_m, p, n0inv32);
        }
    }
    return res;
}

inline uint branch_index(u128m x_norm, uint w, uint r_mask) {
    ulong lo = ((ulong)x_norm.v[1] << 32) | (ulong)x_norm.v[0];
    ulong hi = ((ulong)x_norm.v[3] << 32) | (ulong)x_norm.v[2];
    ulong shifted;
    if (w == 0) {
        shifted = lo;
    } else if (w < 64) {
        shifted = (lo >> w) | (hi << (64 - w));
    } else {
        shifted = hi >> (w - 64);
    }
    return (uint)(shifted & (ulong)r_mask);
}

inline bool is_dp(u128m x_norm, ulong dp_mask) {
    ulong lo = ((ulong)x_norm.v[1] << 32) | (ulong)x_norm.v[0];
    return (lo & dp_mask) == 0;
}

kernel void rhonet_walk_kernel(
    constant MetalCurveParams &params      [[buffer(0)]],
    constant TableEntry *table             [[buffer(1)]],
    device WalkState *walks                [[buffer(2)]],
    device u128m *pref_buf                 [[buffer(3)]],
    device WalkEvent *events               [[buffer(4)]],
    device atomic_uint *event_count        [[buffer(5)]],
    device atomic_uint *steps_counter_lo   [[buffer(6)]],
    device atomic_uint *steps_counter_hi   [[buffer(7)]],
    uint tid                               [[thread_position_in_grid]]
) {
    const uint nthreads = params.num_threads;
    if (tid >= nthreads) return;

    const u128m p = params.p;
    const u128m n = params.n;
    const u128m p_minus_2 = params.p_minus_2;
    const u128m one_m = params.one_m;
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

        /* Forward pass: prefix products of denominators (Rx - x1) in Montgomery form */
        for (uint i = 0; i < B; i++) {
            uint idx = i * nthreads + tid;
            if (walks[idx].active == 0) {
                pref_buf[idx] = acc;
                continue;
            }
            any_active = true;
            u128m x_norm = walks[idx].x_norm;
            uint j = branch_index(x_norm, w, r_mask);
            u128m x1_m = walks[idx].x_m;
            u128m rx_m = table[j].rx_m;
            u128m d = mod_sub(rx_m, x1_m, p);
            if (!u128_is_zero(d)) {
                acc = mont_mul(acc, d, p, n0inv32);
            }
            pref_buf[idx] = acc;
        }

        if (!any_active) break;

        /* Single uniform-exponent modular inversion for all B walks of this thread */
        u128m inv = mont_inv(acc, p, p_minus_2, one_m, n0inv32, p_bits);

        /* Backward pass: recover each inverse and advance each walk */
        for (int i = (int)B - 1; i >= 0; i--) {
            uint idx = (uint)i * nthreads + tid;
            if (walks[idx].active == 0) {
                continue;
            }
            u128m x_norm = walks[idx].x_norm;
            uint j = branch_index(x_norm, w, r_mask);
            u128m x1_m = walks[idx].x_m;
            u128m rx_m = table[j].rx_m;
            u128m d = mod_sub(rx_m, x1_m, p);

            u128m di;
            if (i > 0) {
                u128m prev_pref = pref_buf[(uint)(i - 1) * nthreads + tid];
                di = mont_mul(inv, prev_pref, p, n0inv32);
                if (!u128_is_zero(d)) {
                    inv = mont_mul(inv, d, p, n0inv32);
                }
            } else {
                di = inv;
            }

            if (u128_is_zero(d)) {
                walks[idx].active = 0;
                local_steps++;
                uint slot = atomic_fetch_add_explicit(event_count, 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_ABANDONED;
                    events[slot].t = walks[idx].t;
                    events[slot].steps = walks[idx].steps;
                    events[slot].a = walks[idx].a;
                    events[slot].b = walks[idx].b;
                    events[slot].x = x_norm;
                    events[slot].y = mont_reduce(walks[idx].y_m, p, n0inv32);
                }
                continue;
            }

            u128m y1_m = walks[idx].y_m;
            u128m ry_m = table[j].ry_m;

            u128m dy_m = mod_sub(ry_m, y1_m, p);
            u128m lam_m = mont_mul(dy_m, di, p, n0inv32);
            u128m lam2_m = mont_mul(lam_m, lam_m, p, n0inv32);
            u128m x3_m = mod_sub(mod_sub(lam2_m, x1_m, p), rx_m, p);
            u128m y3_m = mod_sub(mont_mul(lam_m, mod_sub(x1_m, x3_m, p), p, n0inv32), y1_m, p);

            u128m x3_norm = mont_reduce(x3_m, p, n0inv32);
            u128m a_new = mod_add(walks[idx].a, table[j].cj, n);
            u128m b_new = mod_add(walks[idx].b, table[j].dj, n);
            ulong steps_new = walks[idx].steps + 1;

            walks[idx].x_m = x3_m;
            walks[idx].y_m = y3_m;
            walks[idx].x_norm = x3_norm;
            walks[idx].a = a_new;
            walks[idx].b = b_new;
            walks[idx].steps = steps_new;
            local_steps++;

            bool hit_dp = is_dp(x3_norm, dp_mask);
            bool hit_cp = (steps_new & v_mask) == 0;

            if (hit_dp) {
                walks[idx].active = 0;
                uint slot = atomic_fetch_add_explicit(event_count, 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_DP;
                    events[slot].t = walks[idx].t;
                    events[slot].steps = steps_new;
                    events[slot].a = a_new;
                    events[slot].b = b_new;
                    events[slot].x = x3_norm;
                    events[slot].y = mont_reduce(y3_m, p, n0inv32);
                }
            } else if (steps_new >= max_len) {
                walks[idx].active = 0;
                uint slot = atomic_fetch_add_explicit(event_count, 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_ABANDONED;
                    events[slot].t = walks[idx].t;
                    events[slot].steps = steps_new;
                    events[slot].a = a_new;
                    events[slot].b = b_new;
                    events[slot].x = x3_norm;
                    events[slot].y = mont_reduce(y3_m, p, n0inv32);
                }
            } else if (hit_cp) {
                uint slot = atomic_fetch_add_explicit(event_count, 1u, memory_order_relaxed);
                if (slot < max_events) {
                    events[slot].walk_idx = idx;
                    events[slot].kind = EVENT_CHECKPOINT;
                    events[slot].t = walks[idx].t;
                    events[slot].steps = steps_new;
                    events[slot].a = a_new;
                    events[slot].b = b_new;
                    events[slot].x = x3_norm;
                    events[slot].y = mont_reduce(y3_m, p, n0inv32);
                }
            }
        }
    }

    /* Accumulate total steps into 64-bit split atomic counter */
    uint lo = (uint)local_steps;
    uint hi = (uint)(local_steps >> 32);
    uint old_lo = atomic_fetch_add_explicit(steps_counter_lo, lo, memory_order_relaxed);
    if (old_lo + lo < old_lo) {
        hi += 1u;
    }
    if (hi > 0) {
        atomic_fetch_add_explicit(steps_counter_hi, hi, memory_order_relaxed);
    }
}
