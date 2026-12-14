/*
 * Objective-C Metal host wrapper for RhoNet optimized Apple Silicon GPU walkers.
 *
 * Uses 32-lane AoSoA limb-tiled unified-memory buffers (MTLResourceStorageModeShared)
 * and dispatches either rhonet_walk_kernel_4x32 (p < 2^127) or
 * rhonet_walk_kernel_5x28 (p < 2^136, including ECCp-131).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef struct {
    uint32_t v[6];
} u192m;

typedef struct {
    uint32_t v[4];
} u128m;

typedef struct {
    uint32_t v[5];
} u160m;

typedef struct {
    u128m rx_m;
    u128m ry_m;
    u128m cj;
    u128m dj;
} TableEntry4;

typedef struct {
    u160m rx_m;
    u160m ry_m;
    u160m cj;
    u160m dj;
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
    u192m r3_m;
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
    uint32_t limb_bits;
} MetalCurveParams;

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
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> params_buf;
    id<MTLBuffer> table_buf;
    id<MTLBuffer> x_m_buf;
    id<MTLBuffer> y_m_buf;
    id<MTLBuffer> a_buf;
    id<MTLBuffer> b_buf;
    id<MTLBuffer> t_buf;
    id<MTLBuffer> steps_buf;
    id<MTLBuffer> active_buf;
    id<MTLBuffer> branch_buf;
    id<MTLBuffer> pref_buf;
    id<MTLBuffer> events_buf;
    id<MTLBuffer> ev_count_buf;
    id<MTLBuffer> steps_lo_buf;
    id<MTLBuffer> steps_hi_buf;
    MetalCurveParams params;
    size_t total_walks;
    uint32_t table_len;
    char device_name[128];
} MetalContext;

void rhonet_metal_destroy(void *vctx);

#define RHONET_METAL_ABI_VERSION 2u

uint32_t rhonet_metal_abi_version(void) {
    return RHONET_METAL_ABI_VERSION;
}

uint32_t rhonet_metal_params_size(void) {
    return (uint32_t)sizeof(MetalCurveParams);
}

int rhonet_metal_has_device(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device != nil ? 1 : 0;
    }
}

void *rhonet_metal_create(
    const char *shader_path,
    const MetalCurveParams *params,
    const TableEntryWire *table,
    uint32_t table_len
) {
    if (!shader_path || !params || !table ||
        table_len < 2 || table_len > 256 || (table_len & (table_len - 1)) != 0 ||
        params->r_mask != table_len - 1 ||
        !((params->limbs == 4 && params->limb_bits == 32 && params->p_bits >= 1 && params->p_bits <= 127) ||
          (params->limbs == 5 && params->limb_bits == 28 && params->p_bits >= 1 && params->p_bits <= 136)) ||
        params->num_threads == 0 || params->batch_per_thread == 0 ||
        params->batch_per_thread > (uint32_t)INT32_MAX ||
        params->max_events == 0) {
        fprintf(stderr, "[rhonet_metal] invalid create parameters\n");
        return NULL;
    }
    uint64_t total_walks_u64 = (uint64_t)params->num_threads * (uint64_t)params->batch_per_thread;
    uint64_t padded_walks_u64 = (total_walks_u64 + 31ULL) & ~31ULL;
    size_t elem_size = params->limbs == 4 ? sizeof(u128m) : sizeof(u160m);
    size_t table_entry_size = params->limbs == 4 ? sizeof(TableEntry4) : sizeof(TableEntry5);
    /* Ensure 32-bit AoSoA word offsets (limbs * padded_walks) never wrap in the shader */
    if (total_walks_u64 == 0 || padded_walks_u64 > (uint64_t)UINT32_MAX / (uint64_t)params->limbs ||
        padded_walks_u64 > SIZE_MAX / elem_size ||
        total_walks_u64 > SIZE_MAX / sizeof(uint64_t) ||
        (uint64_t)table_len > SIZE_MAX / table_entry_size ||
        (uint64_t)params->max_events > SIZE_MAX / sizeof(WalkEvent)) {
        fprintf(stderr, "[rhonet_metal] allocation size overflow\n");
        return NULL;
    }

    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "[rhonet_metal] no Metal device found\n");
            return NULL;
        }

        NSError *err = nil;
        NSString *path = [NSString stringWithUTF8String:shader_path];
        NSString *src = [NSString stringWithContentsOfFile:path
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "[rhonet_metal] failed to read shader %s: %s\n",
                    shader_path, [[err localizedDescription] UTF8String]);
            return NULL;
        }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[rhonet_metal] shader compile failed: %s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        NSString *fn_name = params->limbs == 4 ? @"rhonet_walk_kernel_4x32"
                                               : @"rhonet_walk_kernel_5x28";
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (!fn) {
            fprintf(stderr, "[rhonet_metal] kernel function not found\n");
            return NULL;
        }

        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pipeline) {
            fprintf(stderr, "[rhonet_metal] pipeline failed: %s\n",
                    [[err localizedDescription] UTF8String]);
            return NULL;
        }

        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (!queue) {
            fprintf(stderr, "[rhonet_metal] failed to create command queue\n");
            return NULL;
        }

        size_t total_walks = (size_t)total_walks_u64;
        /* Pad AoSoA limb buffers to a multiple of 32 lanes */
        size_t padded_walks = (total_walks + 31u) & ~(size_t)31u;
        MTLResourceOptions shared = MTLResourceStorageModeShared;

        MetalContext *ctx = (MetalContext *)calloc(1, sizeof(MetalContext));
        if (!ctx) {
            fprintf(stderr, "[rhonet_metal] out of memory\n");
            return NULL;
        }
        ctx->device = device;
        ctx->queue = queue;
        ctx->pipeline = pipeline;
        ctx->params = *params;
        ctx->total_walks = total_walks;
        ctx->table_len = table_len;
        strncpy(ctx->device_name, [[device name] UTF8String], sizeof(ctx->device_name) - 1);

        ctx->params_buf = [device newBufferWithBytes:params
                                              length:sizeof(MetalCurveParams)
                                             options:shared];
        ctx->table_buf = [device newBufferWithLength:(size_t)table_len * table_entry_size
                                             options:shared];
        ctx->x_m_buf = [device newBufferWithLength:padded_walks * elem_size options:shared];
        ctx->y_m_buf = [device newBufferWithLength:padded_walks * elem_size options:shared];
        ctx->a_buf = [device newBufferWithLength:padded_walks * elem_size options:shared];
        ctx->b_buf = [device newBufferWithLength:padded_walks * elem_size options:shared];
        ctx->t_buf = [device newBufferWithLength:total_walks * sizeof(uint64_t) options:shared];
        ctx->steps_buf = [device newBufferWithLength:total_walks * sizeof(uint64_t) options:shared];
        ctx->active_buf = [device newBufferWithLength:total_walks * sizeof(uint8_t) options:shared];
        ctx->branch_buf = [device newBufferWithLength:total_walks * sizeof(uint8_t) options:shared];
        ctx->pref_buf = [device newBufferWithLength:padded_walks * elem_size
                                            options:MTLResourceStorageModePrivate];
        ctx->events_buf = [device newBufferWithLength:(size_t)params->max_events * sizeof(WalkEvent)
                                              options:shared];
        ctx->ev_count_buf = [device newBufferWithLength:2 * sizeof(uint32_t) options:shared];
        ctx->steps_lo_buf = [device newBufferWithLength:sizeof(uint32_t) options:shared];
        ctx->steps_hi_buf = [device newBufferWithLength:sizeof(uint32_t) options:shared];

        if (!ctx->params_buf || !ctx->table_buf || !ctx->x_m_buf || !ctx->y_m_buf ||
            !ctx->a_buf || !ctx->b_buf || !ctx->t_buf || !ctx->steps_buf ||
            !ctx->active_buf || !ctx->branch_buf || !ctx->pref_buf ||
            !ctx->events_buf || !ctx->ev_count_buf || !ctx->steps_lo_buf || !ctx->steps_hi_buf) {
            fprintf(stderr, "[rhonet_metal] Metal buffer allocation failed\n");
            rhonet_metal_destroy(ctx);
            return NULL;
        }

        /* Pack walk table into native 4-limb or 5-limb layout */
        if (params->limbs == 4) {
            TableEntry4 *dst = (TableEntry4 *)[ctx->table_buf contents];
            for (uint32_t i = 0; i < table_len; i++) {
                memcpy(dst[i].rx_m.v, table[i].rx_m.v, 16);
                memcpy(dst[i].ry_m.v, table[i].ry_m.v, 16);
                memcpy(dst[i].cj.v, table[i].cj.v, 16);
                memcpy(dst[i].dj.v, table[i].dj.v, 16);
            }
        } else {
            TableEntry5 *dst = (TableEntry5 *)[ctx->table_buf contents];
            for (uint32_t i = 0; i < table_len; i++) {
                memcpy(dst[i].rx_m.v, table[i].rx_m.v, 20);
                memcpy(dst[i].ry_m.v, table[i].ry_m.v, 20);
                memcpy(dst[i].cj.v, table[i].cj.v, 20);
                memcpy(dst[i].dj.v, table[i].dj.v, 20);
            }
        }

        memset([ctx->active_buf contents], 0, total_walks);
        memset([ctx->branch_buf contents], 0, total_walks);
        return (void *)ctx;
    }
}

int rhonet_metal_set_slot(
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
    MetalContext *ctx = (MetalContext *)vctx;
    if ((size_t)idx >= ctx->total_walks || (uint32_t)branch_j >= ctx->table_len) return -1;

    uint32_t limbs = ctx->params.limbs;
    size_t base = ((size_t)idx & ~(size_t)31u) * (size_t)limbs + ((size_t)idx & 31u);
    uint32_t *x_dst = (uint32_t *)[ctx->x_m_buf contents];
    uint32_t *y_dst = (uint32_t *)[ctx->y_m_buf contents];
    uint32_t *a_dst = (uint32_t *)[ctx->a_buf contents];
    uint32_t *b_dst = (uint32_t *)[ctx->b_buf contents];
    for (uint32_t l = 0; l < limbs; l++) {
        x_dst[base + (size_t)l * 32u] = x_m->v[l];
        y_dst[base + (size_t)l * 32u] = y_m->v[l];
        a_dst[base + (size_t)l * 32u] = a->v[l];
        b_dst[base + (size_t)l * 32u] = b->v[l];
    }
    ((uint64_t *)[ctx->t_buf contents])[idx] = t;
    ((uint64_t *)[ctx->steps_buf contents])[idx] = steps;
    ((uint8_t *)[ctx->active_buf contents])[idx] = active;
    ((uint8_t *)[ctx->branch_buf contents])[idx] = branch_j;
    return 0;
}

int rhonet_metal_get_slot(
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
    MetalContext *ctx = (MetalContext *)vctx;
    if ((size_t)idx >= ctx->total_walks) return -1;

    uint32_t limbs = ctx->params.limbs;
    size_t base = ((size_t)idx & ~(size_t)31u) * (size_t)limbs + ((size_t)idx & 31u);
    if (x_m) {
        memset(x_m, 0, sizeof(u192m));
        const uint32_t *src = (const uint32_t *)[ctx->x_m_buf contents];
        for (uint32_t l = 0; l < limbs; l++) x_m->v[l] = src[base + (size_t)l * 32u];
    }
    if (y_m) {
        memset(y_m, 0, sizeof(u192m));
        const uint32_t *src = (const uint32_t *)[ctx->y_m_buf contents];
        for (uint32_t l = 0; l < limbs; l++) y_m->v[l] = src[base + (size_t)l * 32u];
    }
    if (a) {
        memset(a, 0, sizeof(u192m));
        const uint32_t *src = (const uint32_t *)[ctx->a_buf contents];
        for (uint32_t l = 0; l < limbs; l++) a->v[l] = src[base + (size_t)l * 32u];
    }
    if (b) {
        memset(b, 0, sizeof(u192m));
        const uint32_t *src = (const uint32_t *)[ctx->b_buf contents];
        for (uint32_t l = 0; l < limbs; l++) b->v[l] = src[base + (size_t)l * 32u];
    }
    if (t) *t = ((const uint64_t *)[ctx->t_buf contents])[idx];
    if (steps) *steps = ((const uint64_t *)[ctx->steps_buf contents])[idx];
    if (active) *active = ((const uint8_t *)[ctx->active_buf contents])[idx];
    if (branch_j) *branch_j = ((const uint8_t *)[ctx->branch_buf contents])[idx];
    return 0;
}

void *rhonet_metal_events_ptr(void *vctx) {
    if (!vctx) return NULL;
    MetalContext *ctx = (MetalContext *)vctx;
    return [ctx->events_buf contents];
}

const char *rhonet_metal_device_name(void *vctx) {
    if (!vctx) return "";
    MetalContext *ctx = (MetalContext *)vctx;
    return ctx->device_name;
}

uint64_t rhonet_metal_run(void *vctx, uint32_t num_steps, uint32_t *out_events, int *out_err) {
    if (out_events) *out_events = 0;
    if (out_err) *out_err = 0;
    if (!vctx) {
        if (out_err) *out_err = -1;
        return 0;
    }
    @autoreleasepool {
        MetalContext *ctx = (MetalContext *)vctx;
        MetalCurveParams *p = (MetalCurveParams *)[ctx->params_buf contents];
        p->num_steps = num_steps;

        uint32_t *ev_meta = (uint32_t *)[ctx->ev_count_buf contents];
        ev_meta[0] = 0;
        ev_meta[1] = 0;
        *(uint32_t *)[ctx->steps_lo_buf contents] = 0;
        *(uint32_t *)[ctx->steps_hi_buf contents] = 0;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (!cmd) {
            if (out_err) *out_err = -1;
            return 0;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            if (out_err) *out_err = -1;
            return 0;
        }
        [enc setComputePipelineState:ctx->pipeline];
        [enc setBuffer:ctx->params_buf offset:0 atIndex:0];
        [enc setBuffer:ctx->table_buf offset:0 atIndex:1];
        [enc setBuffer:ctx->x_m_buf offset:0 atIndex:2];
        [enc setBuffer:ctx->y_m_buf offset:0 atIndex:3];
        [enc setBuffer:ctx->a_buf offset:0 atIndex:4];
        [enc setBuffer:ctx->b_buf offset:0 atIndex:5];
        [enc setBuffer:ctx->t_buf offset:0 atIndex:6];
        [enc setBuffer:ctx->steps_buf offset:0 atIndex:7];
        [enc setBuffer:ctx->active_buf offset:0 atIndex:8];
        [enc setBuffer:ctx->branch_buf offset:0 atIndex:9];
        [enc setBuffer:ctx->pref_buf offset:0 atIndex:10];
        [enc setBuffer:ctx->events_buf offset:0 atIndex:11];
        [enc setBuffer:ctx->ev_count_buf offset:0 atIndex:12];
        [enc setBuffer:ctx->steps_lo_buf offset:0 atIndex:13];
        [enc setBuffer:ctx->steps_hi_buf offset:0 atIndex:14];

        NSUInteger nthreads = ctx->params.num_threads;
        NSUInteger tg_size = [ctx->pipeline maxTotalThreadsPerThreadgroup];
        if (tg_size > 256) tg_size = 256;
        if (tg_size > nthreads) tg_size = nthreads;

        MTLSize grid = MTLSizeMake(nthreads, 1, 1);
        MTLSize tg = MTLSizeMake(tg_size, 1, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if ([cmd status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "[rhonet_metal] command buffer failed (status %lu): %s\n",
                    (unsigned long)[cmd status],
                    [[[cmd error] localizedDescription] UTF8String]);
            if (out_err) *out_err = -1;
            return 0;
        }

        uint32_t ev = ev_meta[0];
        uint32_t overflow = ev_meta[1];
        if (overflow != 0 || ev > ctx->params.max_events) {
            fprintf(stderr, "[rhonet_metal] event buffer overflow: count=%u max=%u sticky=%u\n",
                    ev, ctx->params.max_events, overflow);
            if (out_events) *out_events = 0;
            if (out_err) *out_err = -2;
        } else {
            if (out_events) *out_events = ev;
        }

        uint32_t lo = *(uint32_t *)[ctx->steps_lo_buf contents];
        uint32_t hi = *(uint32_t *)[ctx->steps_hi_buf contents];
        return ((uint64_t)hi << 32) | (uint64_t)lo;
    }
}

void rhonet_metal_destroy(void *vctx) {
    @autoreleasepool {
        MetalContext *ctx = (MetalContext *)vctx;
        if (!ctx) return;
        ctx->device = nil;
        ctx->queue = nil;
        ctx->pipeline = nil;
        ctx->params_buf = nil;
        ctx->table_buf = nil;
        ctx->x_m_buf = nil;
        ctx->y_m_buf = nil;
        ctx->a_buf = nil;
        ctx->b_buf = nil;
        ctx->t_buf = nil;
        ctx->steps_buf = nil;
        ctx->active_buf = nil;
        ctx->branch_buf = nil;
        ctx->pref_buf = nil;
        ctx->events_buf = nil;
        ctx->ev_count_buf = nil;
        ctx->steps_lo_buf = nil;
        ctx->steps_hi_buf = nil;
        free(ctx);
    }
}
