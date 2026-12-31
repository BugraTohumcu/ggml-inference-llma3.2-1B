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

// test kv cache without model file
int main(){
    ggml_backend* be = ggml_backend_cpu_init();

    // kv_init
    kv_cache cache;
    if(!kv_init(cache, be, n_layer, kv_dim, max_tokens)) return 1;

    check(cache.k_tables.size() == 16, "16 K tables");
    check(cache.v_tables.size() == 16, "16 V tables");
    check(ggml_backend_buffer_get_size(cache.buf) == 64 * 1024 * 1024, "cache is 64 MiB");

    kv_free(cache);
    ggml_backend_free(be);

    printf("failed: %d\n", n_failed);
    return n_failed;
}
