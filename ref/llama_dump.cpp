// build: g++ -O2 -std=c++17 ref/llama_dump.cpp -I ~/llama.cpp/include -I ~/llama.cpp/ggml/include -L ~/llama.cpp/build/bin -lllama -lggml-base -Wl,-rpath,$HOME/llama.cpp/build/bin -o build/llama_dump
// run:   ./build/engine, then ./build/llama_dump model.gguf

#include "llama.h"
#include <stdio.h>
#include <string>
#include <vector>
#include <cmath>

using namespace std;

// same file names as main.cpp
const vector<string> fnames = {
    "embed.bin",
    "l0_attn_norm.bin",
    "l0_q.bin",
    "l0_k.bin",
    "l0_v.bin",
    "l0_q_rope.bin",
    "l0_k_rope.bin"
};

const float max_diff = 1e-4;          // biggest difference we accept

// llama.cpp tensor -> our dump file name, empty if we don't need it
string get_fname(ggml_tensor* t){
    string name = t->name;

    if(name == "embd") return "embed.bin";
    if(name == "attn_norm-0") return "l0_attn_norm.bin";

    // Q, K, V before rope
    if(t->op == GGML_OP_MUL_MAT){
        if(name == "Qcur-0") return "l0_q.bin";
        if(name == "Kcur-0") return "l0_k.bin";
        if(name == "Vcur-0") return "l0_v.bin";
    }

    // Q, K after rope
    if(t->op == GGML_OP_ROPE){
        if(name == "Qcur-0") return "l0_q_rope.bin";
        if(name == "Kcur-0") return "l0_k_rope.bin";
    }

    return "";
}

// llama.cpp calls this for each tensor
// first with ask = true, then again when tensor is computed
bool dump_tensor(ggml_tensor* t, bool ask, void* user_data){
    string fname = get_fname(t);

    if(ask) return !fname.empty();

    size_t n_bytes = ggml_nbytes(t);
    vector<char> data(n_bytes);
    ggml_backend_tensor_get(t, data.data(), 0, n_bytes);

    FILE* f = fopen(("dump/llama_" + fname).c_str(), "wb");
    if(!f){
        fprintf(stderr, "%s -- cannot open %s\n", __func__, fname.c_str());
        return true;
    }

    fwrite(data.data(), 1, n_bytes, f);
    fclose(f);
    return true;
}

// read dump file, empty if file is missing
vector<float> read_numbers(const string& path){
    FILE* f = fopen(path.c_str(), "rb");
    if(!f) return {};

    vector<float> numbers;
    float x;
    while(fread(&x, sizeof(float), 1, f) == 1){
        numbers.push_back(x);
    }

    fclose(f);
    return numbers;
}

// compare main.cpp dumps with llama.cpp dumps, return failed count
int compare_dumps(){
    int n_failed = 0;

    for(const string& fname : fnames){
        vector<float> mine = read_numbers("dump/" + fname);
        vector<float> ref = read_numbers("dump/llama_" + fname);

        if(mine.empty() || mine.size() != ref.size()){
            printf("%-18s missing or wrong size\n", fname.c_str());
            n_failed++;
            continue;
        }

        float diff = 0;
        for(size_t i = 0; i < mine.size(); i++){
            float d = abs(mine[i] - ref[i]);
            if(d > diff) diff = d;
        }

        bool ok = diff < max_diff;
        printf("%-18s max diff: %.8f  %s\n", fname.c_str(), diff, ok ? "ok" : "FAILED");
        if(!ok) n_failed++;
    }

    return n_failed;
}

int main(int argc, char** argv){
    if(argc < 2){
        fprintf(stderr, "usage: llama_dump model.gguf\n");
        return 1;
    }

    llama_backend_init();

    llama_model* model = llama_model_load_from_file(argv[1], llama_model_default_params());

    if(!model){
        fprintf(stderr, "model load failed\n");
        return 1;
    }

    llama_context_params params = llama_context_default_params();
    params.n_ctx = 512;          // default is 131072, too much memory
    params.cb_eval = dump_tensor;

    llama_context* ctx = llama_init_from_model(model, params);

    // same tokens as main.cpp, no BOS
    vector<llama_token> token_ids = {15, 42, 71};
    llama_batch batch = llama_batch_get_one(token_ids.data(), token_ids.size());

    if(llama_decode(ctx, batch) != 0){
        fprintf(stderr, "decode failed\n");
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    int n_failed = compare_dumps();
    printf("failed: %d\n", n_failed);
    return n_failed;
}
