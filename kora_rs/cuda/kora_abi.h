#pragma once
#include <stddef.h>
#include <stdint.h>

// No C++ ownership, bool, or compiler-specific enum layouts in the public ABI.
struct KrConfig {
    int32_t vocab, d, layers, heads, kv, ff, context, bi, tri, mem;
    int32_t sem_heads, side, key, value, stride, depth, mtp, witness, confidence, pointer;
    float theta;
    int32_t static_count, static_layers[64];
};
struct KrRequest {
    int32_t len, max_tokens, echo_limit;
    float temperature;
    uint64_t seed;
    float top_p;
    uint32_t reserved;
};
struct KrResult { int32_t count, accepted, offered, main_calls; };
struct KrTimes { double prefill_s, decode_s; };
static_assert(sizeof(KrConfig)==86*4 && sizeof(KrRequest)==32 && offsetof(KrRequest,seed)==16 && sizeof(KrResult)==16 && sizeof(KrTimes)==16,
              "Rust/CUDA ABI mismatch");
extern "C" {
    const char* kr_error();
    int kr_create(const KrConfig* cfg, void** ctx);
    int kr_upload(void* ctx, const char* name, const float* values, size_t count);
    int kr_fences(void* ctx, const uint8_t* transitions, size_t bytes);
    int kr_generate(void* ctx, int32_t batch, int32_t flags, const KrRequest* requests,
                    const int32_t* prompts, const uint8_t* stops, int32_t* ids, KrResult* results, KrTimes* times);
    // Single-lane streaming. The caller advances only after consuming the
    // previous one or two committed IDs. No host buffers are retained.
    int kr_stream_start(void* ctx, int32_t flags, const KrRequest* request,
                        const int32_t* prompt, const uint8_t* stops);
    int kr_stream_step(void* ctx, int32_t offset, int32_t capacity, int32_t* ids, KrResult* result);
    void kr_destroy(void* ctx);
}
