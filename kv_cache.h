#pragma once
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <stdio.h>
#include <vector>

// saves K and V of old tokens
struct kv_cache{
    int max_tokens = 0;          // 2048 for now
    int saved_tokens = 0;

    std::vector<ggml_tensor*> k_tables;          // K table of each layer [512, max_tokens]
    std::vector<ggml_tensor*> v_tables;          // V table of each layer [512, max_tokens]

    ggml_context* ctx = nullptr;          // table info
    ggml_backend_buffer_t buf = nullptr;          // table data
};

// create K and V tables
// kv_dim = n_head_kv * head_dim (512)
bool kv_init(kv_cache& cache, ggml_backend* be, int n_layer, int kv_dim, int max_tokens){

    ggml_init_params params = {
        .mem_size = 2 * n_layer * ggml_tensor_overhead(),
        .mem_buffer = nullptr,
        .no_alloc = true          // data goes to buf
    };

    cache.ctx = ggml_init(params);
    cache.max_tokens = max_tokens;

    // one K and one V table for each layer
    for(int i = 0; i < n_layer; i++){
        ggml_tensor* k_table = ggml_new_tensor_2d(
            cache.ctx,
            GGML_TYPE_F16,
            kv_dim,
            max_tokens
        );

        ggml_tensor* v_table = ggml_new_tensor_2d(
            cache.ctx,
            GGML_TYPE_F16,
            kv_dim,
            max_tokens
        );

        cache.k_tables.push_back(k_table);
        cache.v_tables.push_back(v_table);
    }

    // allocate memory for tables
    cache.buf = ggml_backend_alloc_ctx_tensors(cache.ctx, be);

    if(!cache.buf){
        fprintf(stderr, "%s -- cache alloc failed\n", __func__);
        return false;
    }

    return true;
}

// free cache memory when program ends
void kv_free(kv_cache& cache){
    ggml_backend_buffer_free(cache.buf);
    ggml_free(cache.ctx);
}
