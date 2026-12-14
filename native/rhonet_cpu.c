/*
 * RhoNet fast 2-limb (<= 127-bit) Montgomery-arithmetic CPU walker kernel.
 *
 * Implements the exact rhonet-v1 r-adding walk with Montgomery batch inversion:
 *   j = (x >> w) & (r - 1)
 *   P <- P + R_j
 *   a <- (a + c_j) mod n
 *   b <- (b + d_j) mod n
 *
 * Supports any odd prime p < 2^127 (all toy curves, ECCp-97, ECCp-109).
 */
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <limits.h>
#include <pthread.h>

typedef unsigned __int128 u128;

typedef struct {
    uint64_t lo;
    uint64_t hi;
} u128_t;

typedef struct {
    u128_t x_m;      /* x * R mod p */
    u128_t y_m;      /* y * R mod p */
    u128_t x_norm;   /* x mod p */
    u128_t a;        /* mod n */
    u128_t b;        /* mod n */
    uint64_t t;
    uint64_t steps;
    uint32_t active; /* 1 = active, 0 = finished/abandoned */
    uint32_t _pad;
} WalkState;

typedef struct {
    u128_t rx_m;     /* R_j.x * R mod p */
    u128_t ry_m;     /* R_j.y * R mod p */
    u128_t cj;       /* c_j mod n */
    u128_t dj;       /* d_j mod n */
} TableEntry;

typedef struct {
    u128_t p;
    u128_t n;
    u128_t r2;       /* 2^256 mod p */
    u128_t one_m;    /* 2^128 mod p (Montgomery 1) */
    uint64_t n0inv;  /* -p^{-1} mod 2^64 */
    uint32_t w;
    uint32_t r_mask; /* r - 1 */
    uint64_t v_mask; /* (1ULL << v) - 1 */
    uint64_t dp_mask;/* (1ULL << w) - 1 */
    uint64_t max_len;
} CurveParams;

#define EVENT_CHECKPOINT 1
#define EVENT_DP         2
#define EVENT_ABANDONED  3

typedef struct {
    uint32_t walk_idx;
    uint32_t kind;
    uint64_t t;
    uint64_t steps;
    u128_t a;
    u128_t b;
    u128_t x;
    u128_t y;
} WalkEvent;

static inline u128 load_u128(u128_t v) {
    return ((u128)v.hi << 64) | (u128)v.lo;
}

static inline u128_t store_u128(u128 v) {
    u128_t out;
    out.lo = (uint64_t)v;
    out.hi = (uint64_t)(v >> 64);
    return out;
}

static inline u128 mod_add(u128 a, u128 b, u128 m) {
    u128 s = a + b;
    return (s < a || s >= m) ? s - m : s;
}

static inline u128 mod_sub(u128 a, u128 b, u128 m) {
    return a >= b ? a - b : a + m - b;
}

/* 2-limb CIOS Montgomery multiplication: returns a * b * 2^{-128} mod p.
 * Requires a, b < p < 2^127, p odd. */
static inline u128 mont_mul(u128 a, u128 b, u128 p, uint64_t n0inv) {
    uint64_t a0 = (uint64_t)a, a1 = (uint64_t)(a >> 64);
    uint64_t b0 = (uint64_t)b, b1 = (uint64_t)(b >> 64);
    uint64_t p0 = (uint64_t)p, p1 = (uint64_t)(p >> 64);

    /* Round 0: multiply by b0 and reduce */
    u128 t = (u128)a0 * b0;
    uint64_t t0 = (uint64_t)t;
    uint64_t c  = (uint64_t)(t >> 64);

    t = (u128)a1 * b0 + c;
    uint64_t t1 = (uint64_t)t;
    uint64_t t2 = (uint64_t)(t >> 64);

    uint64_t m = t0 * n0inv;
    t = (u128)m * p0 + t0;
    c = (uint64_t)(t >> 64);

    t = (u128)m * p1 + t1 + c;
    t0 = (uint64_t)t;
    t1 = t2 + (uint64_t)(t >> 64);

    /* Round 1: multiply by b1 and reduce */
    t = (u128)a0 * b1 + t0;
    t0 = (uint64_t)t;
    c  = (uint64_t)(t >> 64);

    t = (u128)a1 * b1 + t1 + c;
    t1 = (uint64_t)t;
    t2 = (uint64_t)(t >> 64);

    m = t0 * n0inv;
    t = (u128)m * p0 + t0;
    c = (uint64_t)(t >> 64);

    t = (u128)m * p1 + t1 + c;
    uint64_t r0 = (uint64_t)t;
    uint64_t r1 = t2 + (uint64_t)(t >> 64);

    u128 res = ((u128)r1 << 64) | r0;
    return res >= p ? res - p : res;
}

/* Convert out of Montgomery form: returns a * 2^{-128} mod p. */
static inline u128 mont_reduce(u128 a, u128 p, uint64_t n0inv) {
    uint64_t a0 = (uint64_t)a, a1 = (uint64_t)(a >> 64);
    uint64_t p0 = (uint64_t)p, p1 = (uint64_t)(p >> 64);

    uint64_t m = a0 * n0inv;
    u128 t = (u128)m * p0 + a0;
    uint64_t c = (uint64_t)(t >> 64);

    t = (u128)m * p1 + a1 + c;
    uint64_t t0 = (uint64_t)t;
    uint64_t t1 = (uint64_t)(t >> 64);

    m = t0 * n0inv;
    t = (u128)m * p0 + t0;
    c = (uint64_t)(t >> 64);

    t = (u128)m * p1 + t1 + c;
    uint64_t r0 = (uint64_t)t;
    uint64_t r1 = (uint64_t)(t >> 64);

    u128 res = ((u128)r1 << 64) | r0;
    return res >= p ? res - p : res;
}

/* Binary Extended GCD modular inverse: returns a^{-1} mod p (0 < a < p, p odd),
 * or 0 if a == 0, p is even/tiny, or gcd(a, p) != 1 (composite p). */
static inline u128 mod_inv(u128 a, u128 p) {
    if (a == 0 || p < 3 || (p & 1) == 0) return 0;
    u128 u = a, v = p;
    u128 x1 = 1, x2 = 0;
    u128 half_p_plus_1 = (p >> 1) + 1;
    while (u != 1 && v != 1) {
        if (u == 0 || v == 0) return 0;
        while ((u & 1) == 0) {
            u >>= 1;
            if (x1 & 1) x1 = (x1 >> 1) + half_p_plus_1;
            else x1 >>= 1;
        }
        while ((v & 1) == 0) {
            v >>= 1;
            if (x2 & 1) x2 = (x2 >> 1) + half_p_plus_1;
            else x2 >>= 1;
        }
        if (u >= v) {
            u -= v;
            x1 = (x1 >= x2) ? (x1 - x2) : (x1 + p - x2);
        } else {
            v -= u;
            x2 = (x2 >= x1) ? (x2 - x1) : (x2 + p - x1);
        }
    }
    return (u == 1) ? x1 : x2;
}

#define RHONET_CPU_ABI_VERSION 2u

uint32_t rhonet_cpu_abi_version(void) {
    return RHONET_CPU_ABI_VERSION;
}

uint32_t rhonet_cpu_params_size(void) {
    return (uint32_t)sizeof(CurveParams);
}

/*
 * Run up to `num_steps` lock-step iterations across `batch` walks.
 * Returns total walk-steps attempted across active walks (matching ec.BatchWalker).
 * Writes emitted events into `events` (up to `max_events`), event count into `*out_events`,
 * completed iterations into `*out_iters`, and status into `*out_err`:
 *   0 = ok, -1 = invalid arguments, -2 = allocation failure, -3 = non-invertible modulus.
 */
uint64_t rhonet_cpu_run_batch(
    const CurveParams *params,
    const TableEntry *table,
    WalkState *walks,
    uint32_t batch,
    uint32_t num_steps,
    WalkEvent *events,
    uint32_t max_events,
    uint32_t *out_events,
    uint32_t *out_iters,
    int *out_err
) {
    if (out_events) *out_events = 0;
    if (out_iters) *out_iters = 0;
    if (out_err) *out_err = 0;
    if (!params || !table || !walks || !events || !out_events ||
        batch == 0 || batch > (uint32_t)INT32_MAX || max_events < batch) {
        if (out_err) *out_err = -1;
        return 0;
    }

    const u128 p = load_u128(params->p);
    const u128 n = load_u128(params->n);
    const u128 r2 = load_u128(params->r2);
    const u128 one_m = load_u128(params->one_m);
    const uint64_t n0inv = params->n0inv;
    const uint32_t w = params->w;
    const uint32_t r_mask = params->r_mask;
    const uint64_t v_mask = params->v_mask;
    const uint64_t dp_mask = params->dp_mask;
    const uint64_t max_len = params->max_len;

    /* Stack-allocate scratch for typical batch sizes; fallback to heap if > 512 */
    u128 stack_dens[512];
    u128 stack_pref[512];
    uint32_t stack_js[512];
    u128 *dens = batch <= 512 ? stack_dens : (u128 *)malloc(batch * sizeof(u128));
    u128 *pref = batch <= 512 ? stack_pref : (u128 *)malloc(batch * sizeof(u128));
    uint32_t *js = batch <= 512 ? stack_js : (uint32_t *)malloc(batch * sizeof(uint32_t));
    if (!dens || !pref || !js) {
        if (batch > 512) {
            free(dens);
            free(pref);
            free(js);
        }
        if (out_err) *out_err = -2;
        return 0;
    }

    uint32_t ev_count = 0;
    uint32_t iters_done = 0;
    uint64_t total_steps = 0;

    for (uint32_t s = 0; s < num_steps; s++) {
        /* Reserve headroom using subtraction so uint32 addition cannot wrap */
        if (max_events - ev_count < batch) {
            break;
        }

        u128 acc = one_m;
        uint32_t any_active = 0;
        for (uint32_t i = 0; i < batch; i++) {
            if (!walks[i].active) {
                dens[i] = one_m;
                pref[i] = acc;
                continue;
            }
            any_active = 1;
            u128 x_norm = load_u128(walks[i].x_norm);
            uint32_t j = (uint32_t)((x_norm >> w) & r_mask);
            js[i] = j;
            u128 x1_m = load_u128(walks[i].x_m);
            u128 rx_m = load_u128(table[j].rx_m);
            u128 d = mod_sub(rx_m, x1_m, p);
            if (d == 0) {
                dens[i] = one_m;
            } else {
                dens[i] = d;
                acc = mont_mul(acc, d, p, n0inv);
            }
            pref[i] = acc;
        }

        if (!any_active) {
            break;
        }

        /* Single modular inversion for the entire batch:
         * acc = P * R mod p  =>  P = mont_reduce(acc)  =>  inv = P^{-1} * R mod p */
        u128 P_norm = mont_reduce(acc, p, n0inv);
        u128 P_inv = mod_inv(P_norm, p);
        if (P_inv == 0) {
            if (out_err) *out_err = -3;
            break;
        }
        u128 inv = mont_mul(P_inv, r2, p, n0inv);

        for (int i = (int)batch - 1; i >= 0; i--) {
            if (!walks[i].active) {
                continue;
            }
            u128 d_i = dens[i];
            u128 di;
            if (i > 0) {
                di = mont_mul(inv, pref[i - 1], p, n0inv);
                if (d_i != one_m) {
                    inv = mont_mul(inv, d_i, p, n0inv);
                }
            } else {
                di = inv;
            }

            uint32_t j = js[i];
            u128 x1_m = load_u128(walks[i].x_m);
            u128 rx_m = load_u128(table[j].rx_m);

            if (rx_m == x1_m) {
                walks[i].active = 0;
                total_steps++;
                WalkEvent *ev = &events[ev_count++];
                ev->walk_idx = (uint32_t)i;
                ev->kind = EVENT_ABANDONED;
                ev->t = walks[i].t;
                ev->steps = walks[i].steps;
                ev->a = walks[i].a;
                ev->b = walks[i].b;
                ev->x = walks[i].x_norm;
                ev->y = store_u128(mont_reduce(load_u128(walks[i].y_m), p, n0inv));
                continue;
            }

            u128 y1_m = load_u128(walks[i].y_m);
            u128 ry_m = load_u128(table[j].ry_m);

            u128 dy_m = mod_sub(ry_m, y1_m, p);
            u128 lam_m = mont_mul(dy_m, di, p, n0inv);
            u128 lam2_m = mont_mul(lam_m, lam_m, p, n0inv);
            u128 x3_m = mod_sub(mod_sub(lam2_m, x1_m, p), rx_m, p);
            u128 y3_m = mod_sub(mont_mul(lam_m, mod_sub(x1_m, x3_m, p), p, n0inv), y1_m, p);

            u128 x3_norm = mont_reduce(x3_m, p, n0inv);
            u128 a_new = mod_add(load_u128(walks[i].a), load_u128(table[j].cj), n);
            u128 b_new = mod_add(load_u128(walks[i].b), load_u128(table[j].dj), n);
            uint64_t steps_new = walks[i].steps + 1;

            walks[i].x_m = store_u128(x3_m);
            walks[i].y_m = store_u128(y3_m);
            walks[i].x_norm = store_u128(x3_norm);
            walks[i].a = store_u128(a_new);
            walks[i].b = store_u128(b_new);
            walks[i].steps = steps_new;
            total_steps++;

            int hit_dp = (((uint64_t)x3_norm) & dp_mask) == 0;
            int hit_cp = (steps_new & v_mask) == 0;

            if (hit_dp) {
                walks[i].active = 0;
                WalkEvent *ev = &events[ev_count++];
                ev->walk_idx = (uint32_t)i;
                ev->kind = EVENT_DP;
                ev->t = walks[i].t;
                ev->steps = steps_new;
                ev->a = walks[i].a;
                ev->b = walks[i].b;
                ev->x = walks[i].x_norm;
                ev->y = store_u128(mont_reduce(y3_m, p, n0inv));
            } else if (steps_new >= max_len) {
                walks[i].active = 0;
                WalkEvent *ev = &events[ev_count++];
                ev->walk_idx = (uint32_t)i;
                ev->kind = EVENT_ABANDONED;
                ev->t = walks[i].t;
                ev->steps = steps_new;
                ev->a = walks[i].a;
                ev->b = walks[i].b;
                ev->x = walks[i].x_norm;
                ev->y = store_u128(mont_reduce(y3_m, p, n0inv));
            } else if (hit_cp) {
                WalkEvent *ev = &events[ev_count++];
                ev->walk_idx = (uint32_t)i;
                ev->kind = EVENT_CHECKPOINT;
                ev->t = walks[i].t;
                ev->steps = steps_new;
                ev->a = walks[i].a;
                ev->b = walks[i].b;
                ev->x = walks[i].x_norm;
                ev->y = store_u128(mont_reduce(y3_m, p, n0inv));
            }
        }
        iters_done++;
    }

    if (batch > 512) {
        free(dens);
        free(pref);
        free(js);
    }
    *out_events = ev_count;
    if (out_iters) *out_iters = iters_done;
    return total_steps;
}

/* Multi-threaded helper for benchmarking or running N independent batches in parallel. */
typedef struct {
    const CurveParams *params;
    const TableEntry *table;
    WalkState *walks;
    uint32_t batch;
    uint32_t num_steps;
    WalkEvent *events;
    uint32_t max_events;
    uint32_t out_events;
    uint32_t out_iters;
    int out_err;
    uint64_t steps_done;
} ThreadArg;

static void *thread_fn(void *arg) {
    ThreadArg *a = (ThreadArg *)arg;
    a->steps_done = rhonet_cpu_run_batch(
        a->params, a->table, a->walks, a->batch, a->num_steps,
        a->events, a->max_events, &a->out_events, &a->out_iters, &a->out_err
    );
    return NULL;
}

uint64_t rhonet_cpu_run_mt(
    const CurveParams *params,
    const TableEntry *table,
    WalkState *walks,
    uint32_t nthreads,
    uint32_t batch_per_thread,
    uint32_t num_steps,
    WalkEvent *events,
    uint32_t max_events_per_thread,
    uint32_t *out_events_per_thread
) {
    if (nthreads == 0) return 0;
    pthread_t *threads = (pthread_t *)malloc(nthreads * sizeof(pthread_t));
    ThreadArg *args = (ThreadArg *)malloc(nthreads * sizeof(ThreadArg));
    int *created = (int *)calloc(nthreads, sizeof(int));
    if (!threads || !args || !created) {
        free(threads);
        free(args);
        free(created);
        return 0;
    }
    for (uint32_t t = 0; t < nthreads; t++) {
        args[t].params = params;
        args[t].table = table;
        args[t].walks = walks + (size_t)t * batch_per_thread;
        args[t].batch = batch_per_thread;
        args[t].num_steps = num_steps;
        args[t].events = events + (size_t)t * max_events_per_thread;
        args[t].max_events = max_events_per_thread;
        args[t].out_events = 0;
        args[t].out_iters = 0;
        args[t].out_err = 0;
        args[t].steps_done = 0;
        if (pthread_create(&threads[t], NULL, thread_fn, &args[t]) == 0) {
            created[t] = 1;
        } else {
            /* Fallback: execute inline if thread creation fails */
            thread_fn(&args[t]);
        }
    }
    uint64_t total = 0;
    for (uint32_t t = 0; t < nthreads; t++) {
        if (created[t]) {
            pthread_join(threads[t], NULL);
        }
        if (out_events_per_thread) {
            out_events_per_thread[t] = args[t].out_events;
        }
        total += args[t].steps_done;
    }
    free(threads);
    free(args);
    free(created);
    return total;
}
