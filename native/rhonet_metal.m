/*
 * Objective-C Metal host wrapper for RhoNet Apple Silicon GPU walker.
 *
 * Uses MTLResourceStorageModeShared (zero-copy unified memory) so the host
 * can read/write WalkState and WalkEvent buffers directly without copies.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>

typedef struct {
    uint32_t v[4];
} u128m;

typedef struct {
    u128m x_m;
    u128m y_m;
    u128m x_norm;
    u128m a;
    u128m b;
    uint64_t t;
    uint64_t steps;
    uint32_t active;
    uint32_t _pad;
} WalkState;

typedef struct {
    u128m rx_m;
    u128m ry_m;
    u128m cj;
    u128m dj;
} TableEntry;

typedef struct {
    u128m p;
    u128m n;
    u128m p_minus_2;
    u128m one_m;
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
} MetalCurveParams;

typedef struct {
    uint32_t walk_idx;
    uint32_t kind;
    uint64_t t;
    uint64_t steps;
    u128m a;
    u128m b;
    u128m x;
    u128m y;
} WalkEvent;

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> params_buf;
    id<MTLBuffer> table_buf;
    id<MTLBuffer> walks_buf;
    id<MTLBuffer> pref_buf;
    id<MTLBuffer> events_buf;
    id<MTLBuffer> ev_count_buf;
    id<MTLBuffer> steps_lo_buf;
    id<MTLBuffer> steps_hi_buf;
    MetalCurveParams params;
    char device_name[128];
} MetalContext;

void rhonet_metal_destroy(void *vctx);

int rhonet_metal_has_device(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        return device != nil ? 1 : 0;
    }
}

void *rhonet_metal_create(
    const char *shader_path,
    const MetalCurveParams *params,
    const TableEntry *table,
    uint32_t table_len
) {
    if (!shader_path || !params || !table || table_len == 0 ||
        params->num_threads == 0 || params->batch_per_thread == 0 ||
        params->batch_per_thread > (uint32_t)INT32_MAX ||
        params->max_events == 0) {
        fprintf(stderr, "[rhonet_metal] invalid create parameters\n");
        return NULL;
    }
    uint64_t total_walks_u64 = (uint64_t)params->num_threads * (uint64_t)params->batch_per_thread;
    if (total_walks_u64 == 0 || total_walks_u64 > (uint64_t)UINT32_MAX ||
        total_walks_u64 > SIZE_MAX / sizeof(WalkState) ||
        (uint64_t)table_len > SIZE_MAX / sizeof(TableEntry) ||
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

        id<MTLFunction> fn = [lib newFunctionWithName:@"rhonet_walk_kernel"];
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

        size_t total_walks = (size_t)params->num_threads * (size_t)params->batch_per_thread;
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
        strncpy(ctx->device_name, [[device name] UTF8String], sizeof(ctx->device_name) - 1);

        ctx->params_buf = [device newBufferWithBytes:params
                                              length:sizeof(MetalCurveParams)
                                             options:shared];
        ctx->table_buf = [device newBufferWithBytes:table
                                             length:(size_t)table_len * sizeof(TableEntry)
                                            options:shared];
        ctx->walks_buf = [device newBufferWithLength:total_walks * sizeof(WalkState)
                                             options:shared];
        ctx->pref_buf = [device newBufferWithLength:total_walks * sizeof(u128m)
                                            options:MTLResourceStorageModePrivate];
        ctx->events_buf = [device newBufferWithLength:(size_t)params->max_events * sizeof(WalkEvent)
                                              options:shared];
        ctx->ev_count_buf = [device newBufferWithLength:sizeof(uint32_t) options:shared];
        ctx->steps_lo_buf = [device newBufferWithLength:sizeof(uint32_t) options:shared];
        ctx->steps_hi_buf = [device newBufferWithLength:sizeof(uint32_t) options:shared];

        if (!ctx->params_buf || !ctx->table_buf || !ctx->walks_buf || !ctx->pref_buf ||
            !ctx->events_buf || !ctx->ev_count_buf || !ctx->steps_lo_buf || !ctx->steps_hi_buf) {
            fprintf(stderr, "[rhonet_metal] Metal buffer allocation failed\n");
            rhonet_metal_destroy(ctx);
            return NULL;
        }

        memset([ctx->walks_buf contents], 0, total_walks * sizeof(WalkState));
        return (void *)ctx;
    }
}

void *rhonet_metal_walks_ptr(void *vctx) {
    if (!vctx) return NULL;
    MetalContext *ctx = (MetalContext *)vctx;
    return [ctx->walks_buf contents];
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

        *(uint32_t *)[ctx->ev_count_buf contents] = 0;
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
        [enc setBuffer:ctx->walks_buf offset:0 atIndex:2];
        [enc setBuffer:ctx->pref_buf offset:0 atIndex:3];
        [enc setBuffer:ctx->events_buf offset:0 atIndex:4];
        [enc setBuffer:ctx->ev_count_buf offset:0 atIndex:5];
        [enc setBuffer:ctx->steps_lo_buf offset:0 atIndex:6];
        [enc setBuffer:ctx->steps_hi_buf offset:0 atIndex:7];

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

        uint32_t ev = *(uint32_t *)[ctx->ev_count_buf contents];
        if (out_events) *out_events = ev;
        if (ev > ctx->params.max_events) {
            fprintf(stderr, "[rhonet_metal] event buffer overflow: %u > %u\n",
                    ev, ctx->params.max_events);
            if (out_err) *out_err = -2;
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
        ctx->walks_buf = nil;
        ctx->pref_buf = nil;
        ctx->events_buf = nil;
        ctx->ev_count_buf = nil;
        ctx->steps_lo_buf = nil;
        ctx->steps_hi_buf = nil;
        free(ctx);
    }
}
