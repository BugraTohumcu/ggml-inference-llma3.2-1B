#include "gguf.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <string>
#include <stdio.h>
#include <vector>
#include <utility>
#include <time.h>
#include <chrono>
#include <memory>
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <thread>
#include <cmath>
#include <atomic>

#define MiB(s) ((s) << 20)

#define i64 int64_t
#define i32 int32_t
#define u32 uint32_t
#define u8  uint8_t

struct file_closer { void operator()(FILE* f){if(f) fclose(f); }};
using file_ptr = std::unique_ptr<FILE, file_closer>;

struct model_hparams{    
    u32 n_block;    // number of transformer layers / decode blocks (16)
    u32 n_ctx;      // max context size
    u32 n_hidden;   // token embedding length (2048)
    u32 n_ff;       // intermediate size 2048 -> 8192 -> 2048
    u32 n_head;     // number of heads for 'q' (32)
    u32 n_head_kv;  // number of heads for 'k' and 'v' (8)
    u32 head_dim;   // n_hidden / n_head (64) dimension for each attention head. [head_dim, n_head, n_tokens]
    u32 n_vocab;    // vocab size
    u32 rope_dim;   // rope_dimension_count
    
    // y = x / sqrt(mean(x^2) + eps) * y
    // it is the eps in equation above.
    float rms_norm_eps;     // rms norm prevents very high number or 0 division by normalizing vectors
    float rope_freq_base;   // rotation speed for Q and K vectors
    
};

struct model_layers{
    ggml_tensor* attn_norm  = nullptr; // attn_norm
    ggml_tensor* wq         = nullptr; // attn_q
    ggml_tensor* wk         = nullptr; // attn_k
    ggml_tensor* wv         = nullptr; // attn_v
    ggml_tensor* wo         = nullptr; // attn_output

    ggml_tensor* ffn_norm   = nullptr;
    ggml_tensor* ffn_gate   = nullptr; 
    ggml_tensor* ffn_up     = nullptr;
    ggml_tensor* ffn_down   = nullptr;

};

struct model{
    model_hparams hparams{};
    ggml_tensor* token_embd = nullptr;
    ggml_tensor* rope_freq  = nullptr;
    ggml_tensor* out_norm   = nullptr;
    ggml_tensor* lm_head    = nullptr;

    std::vector<model_layers> layers;
};

// utils
i64 get_kv_id(gguf_context* g, const char* key){
    i64 id = gguf_find_key(g, key);
    if(id < 0){
        fprintf(stderr, "%s -- gguf key not found for %s\n", __func__, key);
        exit(1);
    }

    return id;
}

u32 get_kv_u32(gguf_context* g, const char* key){
    return gguf_get_val_u32(g, get_kv_id(g, key));
}

float get_kv_f32(gguf_context* g, const char* key){
    return gguf_get_val_f32(g, get_kv_id(g, key));
}

ggml_tensor* get_tensor(ggml_context* ctx, const char* tname){
    ggml_tensor* t = ggml_get_tensor(ctx, tname);
    if(!t){
        fprintf(stderr, "%s -- Tensor not found for name: %s\n", __func__, tname);
        exit(1);
    }

    return t;
}

void expect_shape(ggml_tensor* t, i64 ne0, i64 ne1 = 1){
    if(t->ne[0] != ne0 || t->ne[1] != ne1){
        fprintf(stderr, "%s -- bad shape for %s: got [%lld, %lld], expected: [%lld, %lld]",
        __func__, t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) ne0, (long long) ne1);
        exit(1);
    }
} 

// partial read for multithreading
bool pread_exact(int fd, void* buffer, size_t n_bytes, off_t file_pos){
    size_t total_read = 0;
    auto* dst = static_cast<u8*>(buffer);

    while(total_read < n_bytes){
        ssize_t n = pread(
            fd,
            dst + total_read,     // buffer
            n_bytes - total_read, // size_t
            file_pos + total_read // off_t
        );

        if(n < 0){
            // if interrupted try again
            if(errno == EINTR) continue;

            perror("pread");
            return false;
        }

        if(n == 0){
            fprintf(stderr, "Unexpected EOF\n");
            return false;
        }

        total_read += static_cast<size_t>(n);
    }
    
    return true;
}


// model operations
model_hparams read_model(gguf_context* g, ggml_context* ctx){
    if(!g){ return model_hparams{}; }
    
    std::string architecture = gguf_get_val_str(g, get_kv_id(g, "general.architecture")); 
    
    char key[128];
    auto make_key = [&](const char* suffix) -> const char* {
        snprintf(key, sizeof(key), "%s.%s", architecture.c_str(), suffix);
        return key;
    };
    
    model_hparams mh{};
    mh.n_block      = get_kv_u32(g, make_key("block_count"));
    mh.n_ctx        = get_kv_u32(g, make_key("context_length"));
    mh.n_hidden     = get_kv_u32(g, make_key("embedding_length"));
    mh.n_ff         = get_kv_u32(g, make_key("feed_forward_length"));
    mh.n_head       = get_kv_u32(g, make_key("attention.head_count"));
    mh.n_head_kv    = get_kv_u32(g, make_key("attention.head_count_kv"));
    mh.rope_dim     = get_kv_u32(g, make_key("rope.dimension_count"));
    mh.n_vocab      = ggml_get_tensor(ctx,"token_embd.weight")->ne[1];
    mh.head_dim     = mh.n_hidden / mh.n_head;
    
    mh.rms_norm_eps     = get_kv_f32(g, make_key("attention.layer_norm_rms_epsilon"));
    mh.rope_freq_base   = get_kv_f32(g, make_key("rope.freq_base"));

    return mh;
}

model bind_tensors(ggml_context* ctx, model_hparams* hparams){

    model m{};
    m.hparams       = *hparams;
    m.token_embd    = get_tensor(ctx, "token_embd.weight");
    m.out_norm      = get_tensor(ctx, "output_norm.weight");
    m.rope_freq     = ggml_get_tensor(ctx, "rope_freqs.weight");
    m.lm_head       = ggml_get_tensor(ctx, "output.weight");

    expect_shape(m.token_embd, hparams->n_hidden, hparams->n_vocab);
    expect_shape(m.out_norm,   hparams->n_hidden);

    if(!m.lm_head){
        m.lm_head = m.token_embd;
    }

    // get ne[1] of Q, K, V for validation
    i64 n_q = hparams->n_head * hparams->head_dim;
    i64 n_kv = hparams->n_head_kv * hparams->head_dim;
    
    char tensor_name[128];
    auto k = [&](const char* name, long long i){
        snprintf(tensor_name, sizeof(tensor_name), "blk.%lld.%s.weight", i, name);
        return tensor_name;
    };
        
    m.layers.resize(hparams->n_block);
    for(long long i = 0; i < hparams->n_block; i++){
        model_layers& ml = m.layers[i];

        ml.attn_norm    = get_tensor(ctx, k("attn_norm", i));
        ml.wq           = get_tensor(ctx, k("attn_q", i));
        ml.wk           = get_tensor(ctx, k("attn_k", i));
        ml.wv           = get_tensor(ctx, k("attn_v", i));
        ml.wo           = get_tensor(ctx, k("attn_output", i));
        ml.ffn_norm     = get_tensor(ctx, k("ffn_norm", i));
        ml.ffn_gate     = get_tensor(ctx, k("ffn_gate", i));
        ml.ffn_up       = get_tensor(ctx, k("ffn_up", i));
        ml.ffn_down     = get_tensor(ctx, k("ffn_down", i));

        expect_shape(ml.attn_norm, hparams->n_hidden);
        expect_shape(ml.wq,        hparams->n_hidden, n_q);
        expect_shape(ml.wk,        hparams->n_hidden, n_kv);
        expect_shape(ml.wv,        hparams->n_hidden, n_kv);
        expect_shape(ml.wo,        n_q, hparams->n_hidden);
        expect_shape(ml.ffn_norm,  hparams->n_hidden);
        expect_shape(ml.ffn_gate,  hparams->n_hidden, hparams->n_ff);
        expect_shape(ml.ffn_up,    hparams->n_hidden, hparams->n_ff);
        expect_shape(ml.ffn_down,  hparams->n_ff,     hparams->n_hidden);

    }

    return m;
}

bool load_weights(gguf_context* gtx, ggml_context* ctx, const char* fname, i32 n_threads = 4){
    if(n_threads <= 0) n_threads = 1;

    int fd = open(fname, O_RDONLY);

    if(fd == -1){
        perror("open");
        return false;
    }

    i64 n_tensors = gguf_get_n_tensors(gtx);
    i64 data_offset = gguf_get_data_offset(gtx);

    std::atomic<i64> next_tensor{0};
    std::atomic<bool> failed{false};

    auto worker = [&](){
        while (!failed.load()){
            i64 tensor_id = next_tensor.fetch_add(1);
            if(tensor_id >= n_tensors) break;
            
            const char* name = gguf_get_tensor_name(gtx, tensor_id);
            ggml_tensor* t = ggml_get_tensor(ctx, name);

            if(!t || !t->data){
                failed.store(true);
                break;
            }

            off_t file_pos = data_offset + gguf_get_tensor_offset(gtx, tensor_id);
            size_t n_bytes = ggml_nbytes(t);

            if(!pread_exact(fd, t->data, n_bytes, file_pos)){
                fprintf(stderr, "%s -- pread failed for %s\n", __func__, name);
                failed.store(true);
                break;
            }
        }
        
    };

    {
        std::vector<std::thread> workers;
        for(i32 i = 0; i < n_threads; i++){
            workers.emplace_back(worker);
        }

        worker();

        for(i32 i = 0; i < n_threads; i++){
            workers[i].join();
        }
    }

    close(fd);
    return !failed.load();
}

void print_kv(gguf_context* g){
    i64 n_kv = gguf_get_n_kv(g);
    for(i64 i = 0; i  < n_kv; i++){
        const char* kv_type = gguf_type_name(gguf_get_kv_type(g, i));
        printf("%s type: %s\n", gguf_get_key(g, i), kv_type);
        
    }
}

void print_tensors(gguf_context* g, ggml_context* ctx){
    if(!g || !ctx){ return; }

    i64 n_tensors = gguf_get_n_tensors(g);
    for(i64 i = 0; i < n_tensors; i++){
        ggml_tensor* t = ggml_get_tensor(ctx, gguf_get_tensor_name(g, i));
        printf("%-32s %s [%lld, %lld] %zu\n",
        t->name, ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1], ggml_nbytes(t) / MiB(1));
    }
}

// write tensor to compare with reference
void dump_tensor(ggml_tensor* t, const std::string& fname){
    size_t n_bytes = ggml_nbytes(t);
    std::vector<u8> data(n_bytes);
    ggml_backend_tensor_get(t, data.data(), 0, n_bytes);

    file_ptr f(fopen(("dump/" + fname).c_str(), "wb"));
    if(!f){
        fprintf(stderr, "%s -- cannot open %s\n", __func__, fname.c_str());
        return;
    }
    fwrite(data.data(), 1, n_bytes, f.get());
}

// compute context
ggml_context* create_compute_ctx(){
    ggml_init_params p = {
        .mem_size = MiB(16),
        .mem_buffer = nullptr,
        .no_alloc = true
    };
    
    return ggml_init(p);
}

ggml_tensor* embedding_lookup(ggml_context* ctx, ggml_tensor* tokens, model* m){
    
    // embedding lookup
    // params --> ctx, embds, tokens
    // wei_addr + token_id * n_hidden * size
    // base_addr + token_id * wei->nb[1]
    // this only defines computation, so x is still empty
    ggml_tensor* x = ggml_get_rows(
        ctx,
        m->token_embd,
        tokens
    );
    
    ggml_set_name(x, "input_embds");
    
    return x;
}

ggml_tensor* rms_norm(ggml_context* ctx, ggml_tensor* t, ggml_tensor* gamma, float eps){
    
    ggml_tensor* norm = ggml_rms_norm(ctx, t, eps);
    
    return ggml_mul(ctx, norm, gamma);
}

// RoPE
ggml_tensor* apply_rope(ggml_context* ctx, ggml_tensor* x, ggml_tensor* pos, const model& m){

    // chatgpt suggested this value
    // TO DO: study why this value
    constexpr int original_ctx = 8192;

    return ggml_rope_ext(
        ctx,
        x,
        pos,
        m.rope_freq,
        m.hparams.rope_dim,
        0, // Normal mode [x[2*i], x[2*i+1]]
        original_ctx,
        m.hparams.rope_freq_base,
        // rest is YaRN related values,  llama 3.2 1b does not uses yarn
        1.0f,   
        0.0f,
        1.0f,
        0.0f,
        0.0f
    );

}

// Attention(Q, K, V) = softmax((Q * K^T) / sqrt(d) + M) * V 
ggml_tensor* attention_wei(ggml_context* ctx, ggml_tensor* q, ggml_tensor* k, int head_dim){

    // to achive GQA(Grouped Querry Attention) permute the tensors 
    // current -> [head_dim, n_head, n_tokens]
    // permute -> [head_dim, n_tokens, n_head]

    q = ggml_permute(ctx, q, 0, 2, 1, 3);
    k = ggml_permute(ctx, k, 0, 2, 1, 3);

    // Q * K^T
    // TO DO: ref engine needed k_attn.repeated_interleave() before multiplication but ggml didn't. Study why?
    ggml_tensor* scores = ggml_mul_mat(ctx, k, q);

    // 1 / sqrt(d) = scale
    // d = head_dim
    float scale = 1 / std::sqrt(static_cast<float>(head_dim));
    
    // score / sqrt(d) --> score * scale
    scores = ggml_scale(ctx, scores, scale);


    // score + M 
    // M = causal mask, lower triangular matrix, upper values are -inf
    scores = ggml_diag_mask_inf(ctx, scores, 0);

    return ggml_soft_max(ctx, scores);
}

// TO DO: implement forward pass without kv cahce
// Forward Pass: compute outpus logits form learned weights
void forward(ggml_context* compute_ctx, model& m, ggml_backend* be, std::vector<i32>& token_ids){

    ggml_tensor* tokens = ggml_new_tensor_1d(
            compute_ctx, 
            GGML_TYPE_I32,
            token_ids.size()
        );

    // get embeddings
    ggml_tensor* x = embedding_lookup(compute_ctx, tokens, &m);
        
    // first attn layer: attn_norm.wei
    model_layers& l1 = m.layers[0];

    // first normalization
    ggml_tensor* x_norm = rms_norm(compute_ctx, x, l1.attn_norm, m.hparams.rms_norm_eps); 

    // Q, K, V projection
    // AB^T = (BA^T)^T
    ggml_tensor* q = ggml_mul_mat(compute_ctx, l1.wq, x_norm);
    ggml_tensor* k = ggml_mul_mat(compute_ctx, l1.wk, x_norm);
    ggml_tensor* v = ggml_mul_mat(compute_ctx, l1.wv, x_norm);

    // reshape q,k,v to get attention heads
    // now  Q -> [2048,n_tokens], K and V -> [512, n_tokens]
    // desired dimensions -> [head_dim, n_head, n_tokens]
    // q = [64, 32, n_tokens]
    // k and v = [64, 8, n_tokens]
    q = ggml_reshape_3d(
        compute_ctx,
        q,
        m.hparams.head_dim,
        m.hparams.n_head,
        token_ids.size()
    );

    k = ggml_reshape_3d(
        compute_ctx,
        k,
        m.hparams.head_dim,
        m.hparams.n_head_kv,
        token_ids.size()
    );

    v = ggml_reshape_3d(
        compute_ctx,
        v,
        m.hparams.head_dim,
        m.hparams.n_head_kv,
        token_ids.size()
    );

    // RoPE: Rotary Position Embedding
    // with rope location changes the meaning of a token
    // rope achives this by rotating the vectors
    std::vector<i32> positions(token_ids.size());
    for(size_t i = 0; i < positions.size(); i++){
        positions[i] = static_cast<i32>(i);
    }

    ggml_tensor* pos = ggml_new_tensor_1d(
        compute_ctx,
        GGML_TYPE_I32,
        positions.size()
    );

    ggml_tensor* q_rope = apply_rope(compute_ctx, q, pos, m);
    ggml_tensor* k_rope = apply_rope(compute_ctx, k, pos, m);

    // compute attention wei
    ggml_tensor* attn_wei = attention_wei(compute_ctx, q_rope, k_rope, m.hparams.head_dim);

    // score_aggregation = attn_wei * V


    // create compute graph
    ggml_cgraph* cg = ggml_new_graph(compute_ctx);

    ggml_build_forward_expand(cg, attn_wei);
    ggml_build_forward_expand(cg, v);

    // alocate memory for tensor
    ggml_backend_buffer_t compute_buf = ggml_backend_alloc_ctx_tensors(compute_ctx, be);

    if(!compute_buf){
        fprintf(stderr, "%s -- compute alloc failed", __func__);
        return;
    }

    // set tensors
    ggml_backend_tensor_set(
        tokens,
        token_ids.data(),
        0,
        token_ids.size() * sizeof(i32)
    );
    
    ggml_backend_tensor_set(
        pos,
        positions.data(),
        0, 
        positions.size() * sizeof(132)
    );

    // execute graph
    ggml_status status = ggml_backend_graph_compute(be, cg);

    if(status != GGML_STATUS_SUCCESS){
        fprintf(stderr, "%s -- computation failed", __func__);
        ggml_backend_buffer_free(compute_buf);
        return;
    }
    
    // write results
    dump_tensor(q, "l0_q.bin");
    dump_tensor(k, "l0_k.bin");
    dump_tensor(v, "l0_v.bin");

    dump_tensor(q_rope, "l0_q_rope.bin");
    dump_tensor(k_rope, "l0_k_rope.bin");

    dump_tensor(m.rope_freq, "rope_freqs.bin");
    dump_tensor(attn_wei, "l0_attn_weights.bin");

    dump_tensor(x, "embed.bin");
    dump_tensor(x_norm, "l0_attn_norm.bin");
    
    ggml_backend_buffer_free(compute_buf);
}


// bechmark
template<typename F, typename... Args>
// retrun bool for now
bool cpu_and_elaped_time(F&& f, Args&&... args){

    auto wall_start = std::chrono::steady_clock::now();
    auto cpu_start = std::clock();
    auto res = std::forward<F>(f)(std::forward<Args>(args)...);

    auto wall_end = std::chrono::steady_clock::now();
    auto cpu_end  = std::clock();

    double cpu_time = static_cast<double>(cpu_end - cpu_start) / CLOCKS_PER_SEC;
    double elapsed_time = std::chrono::duration<double>(
        wall_end - wall_start
    ).count();

    double cpu_usage = (elapsed_time) > 0 ? (cpu_time / elapsed_time) * 100 : 0.0;

    printf("Cpu time: %lf\n", cpu_time);
    printf("Elapsed time: %lf\n", elapsed_time);
    printf("Cpu usage %lf\n", cpu_usage);

    return res;
}


int main(){
    const char* model_path = "/home/bugra/Desktop/models/Llama-3.2-1B-Instruct.F32.gguf";

    ggml_context* ctx = nullptr;

    gguf_init_params gparams = {
        .no_alloc = true,
        .ctx = &ctx
    };

    gguf_context* g = gguf_init_from_file(model_path, gparams);

    if(!g){
        fprintf(stderr, "gguf context init failed\n");
        return 1;
    }

    // load model
    printf("Reading hparams..\n");
    model_hparams hparams = read_model(g, ctx);

    // Create backend and alloc tensors for laoding weights
    ggml_backend* be = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);

    printf("Loading weigths..\n");
    if(!cpu_and_elaped_time(load_weights, g, ctx, model_path, 4)){
        fprintf(stderr, "Weight loading failed");

        ggml_backend_buffer_free(buf);
        gguf_free(g);
        ggml_free(ctx);
        ggml_backend_free(be);
        exit(1);
    }

    printf("Bind Tensors..\n");
    model m = bind_tensors(ctx, &hparams);


    // transformer
    ggml_context* compute_ctx = create_compute_ctx();
    std::vector<i32> token_ids = {15, 42, 71};

    forward(compute_ctx, m, be, token_ids);

    print_kv(g);

    // free memory 
    ggml_backend_buffer_free(buf);
    gguf_free(g);
    ggml_free(compute_ctx);
    ggml_free(ctx);
    ggml_backend_free(be);
    return 0;
}