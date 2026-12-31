#include "kv_cache.h"
#include "ggml-cpu.h"

using namespace std;

// llama 3.2 1b sizes
const int n_layer = 16;
const int kv_dim = 512;
const int max_tokens = 2048;

int n_failed = 0;

void check(bool ok, const char* name){
    printf("%s: %s\n", ok ? "ok" : "FAILED", name);
    if(!ok) n_failed++;
}

// fake K numbers: token 0 -> 0..511, token 1 -> 512..1023, ...
vector<float> fake_k(int first_token, int n_tokens){
    vector<float> numbers(n_tokens * kv_dim);

    for(int i = 0; i < n_tokens * kv_dim; i++){
        numbers[i] = first_token * kv_dim + i;
    }

    return numbers;
}

// write new tokens with kv_store, return all saved numbers
vector<float> write_and_read(ggml_backend* be, ggml_tensor* table, vector<float> numbers, int saved_tokens){
    ggml_init_params params = {
        .mem_size = 1024 * 1024,
        .mem_buffer = nullptr,
        .no_alloc = true
    };

    ggml_context* ctx = ggml_init(params);
    ggml_cgraph* cg = ggml_new_graph(ctx);

    // define graph
    int n_tokens = numbers.size() / kv_dim;
    ggml_tensor* new_rows = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 8, n_tokens);
    ggml_tensor* all_rows = kv_store(ctx, cg, table, new_rows, saved_tokens);

    if(!all_rows){
        ggml_free(ctx);
        return {};
    }

    all_rows = ggml_cast(ctx, all_rows, GGML_TYPE_F32);
    ggml_build_forward_expand(cg, all_rows);

    // run graph
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    ggml_backend_tensor_set(new_rows, numbers.data(), 0, ggml_nbytes(new_rows));
    ggml_backend_graph_compute(be, cg);

    // read result
    vector<float> result(ggml_nelements(all_rows));
    ggml_backend_tensor_get(all_rows, result.data(), 0, ggml_nbytes(all_rows));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

// write numbers to compare with ref/kv_cache.py
void dump_numbers(vector<float> numbers, const char* path){
    FILE* f = fopen(path, "wb");
    if(!f){
        fprintf(stderr, "%s -- cannot open %s\n", __func__, path);
        return;
    }

    fwrite(numbers.data(), sizeof(float), numbers.size(), f);
    fclose(f);
}

// test kv cache without model file
int main(){
    ggml_backend* be = ggml_backend_cpu_init();

    // kv_init
    kv_cache cache;
    if(!kv_init(cache, be, n_layer, kv_dim, max_tokens)) return 1;

    check(cache.k_tables.size() == 16, "16 K tables");
    check(cache.v_tables.size() == 16, "16 V tables");
    check(ggml_backend_buffer_get_size(cache.buf) == 64 * 1024 * 1024, "cache is 64 MiB");

    // kv_store
    ggml_tensor* table = cache.k_tables[0];

    vector<float> result = write_and_read(be, table, fake_k(0, 3), 0);
    check(result == fake_k(0, 3), "write 3 tokens, read 3 tokens");

    result = write_and_read(be, table, fake_k(3, 1), 3);
    check(result == fake_k(0, 4), "write 1 more, read 4 tokens");
    dump_numbers(result, "dump/kv_store.bin");

    result = write_and_read(be, table, fake_k(0, 1), max_tokens);
    check(result.empty(), "full cache gives error");

    kv_free(cache);
    ggml_backend_free(be);

    printf("failed: %d\n", n_failed);
    return n_failed;
}
