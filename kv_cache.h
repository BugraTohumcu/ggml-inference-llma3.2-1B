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

// write new rows to table, return all saved rows
// new_rows: K or V of new tokens [head_dim, n_head_kv, new_tokens]
ggml_tensor* kv_store(ggml_context* ctx, ggml_cgraph* cg, ggml_tensor* table, ggml_tensor* new_rows, int saved_tokens){
    int head_dim = new_rows->ne[0];
    int n_head_kv = new_rows->ne[1];
    int new_tokens = new_rows->ne[2];

    if(saved_tokens + new_tokens > table->ne[1]){
        fprintf(stderr, "%s -- cache is full\n", __func__);
        return nullptr;
    }

    size_t row_bytes = table->nb[1];          // bytes of one token

    // first empty rows
    ggml_tensor* empty_rows = ggml_view_2d(
        ctx,
        table,
        table->ne[0],
        new_tokens,
        row_bytes,
        saved_tokens * row_bytes
    );

    // write must run before read, so add it to graph here
    ggml_build_forward_expand(cg, ggml_cpy(ctx, new_rows, empty_rows));

    // old + new rows
    return ggml_view_3d(
        ctx,
        table,
        head_dim,
        n_head_kv,
        saved_tokens + new_tokens,
        head_dim * table->nb[0],
        row_bytes,
        0
    );
}

// free cache memory when program ends
void kv_free(kv_cache& cache){
    ggml_backend_buffer_free(cache.buf);
    ggml_free(cache.ctx);
}
