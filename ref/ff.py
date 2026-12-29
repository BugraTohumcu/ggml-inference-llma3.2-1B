import torch
import numpy as np
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

model = AutoModelForCausalLM.from_pretrained(
    "/home/bugra/Desktop/models",
    gguf_file="Llama-3.2-1B-Instruct.F32.gguf",
    dtype=torch.float32,
).eval()

ids = torch.tensor([[15, 42, 71]])

n_tokens = ids.shape[1]
n_hidden = 2048
head_dim = 64
n_head = 32
n_head_kv = 8

layer = model.model.layers[0]
ln0 = layer.input_layernorm
attn = layer.self_attn


def read_tensor(name, shape):
    return np.fromfile(
        f"dump/{name}.bin",
        dtype=np.float32
    ).reshape(shape)


def compare(name, mine, ref):
    diff = np.abs(mine - ref)

    passed = np.allclose(
        mine, ref,
        atol=1e-5,
        rtol=1e-4
    )

    print(
        f"{name:15s} | "
        f"max: {diff.max():.8f} | "
        f"mean: {diff.mean():.8f} | "
        f"passed: {passed}"
    )


# HF split-half layout -> GGML adjacent-pair layout
def hf_to_ggml(x):
    x = x.reshape(*x.shape[:-1], 2, head_dim // 2)
    return x.transpose(-1, -2).reshape(
        *x.shape[:-2], head_dim
    )


# ----------------------
# Reference computation
# ----------------------

with torch.no_grad():

    # 1. Embedding
    emb = model.model.embed_tokens(ids)

    # 2. RMSNorm
    nrm = ln0(emb)

    # 3. QKV Projection + Reshape
    q = attn.q_proj(nrm).reshape(
        1, n_tokens, n_head, head_dim
    )

    k = attn.k_proj(nrm).reshape(
        1, n_tokens, n_head_kv, head_dim
    )

    v = attn.v_proj(nrm).reshape(
        1, n_tokens, n_head_kv, head_dim
    )

    # 4. RoPE frequencies
    positions = torch.arange(
        n_tokens, dtype=torch.float32
    )

    freq_base = 500000.0

    factors = torch.from_numpy(
        read_tensor("rope_freqs", (head_dim // 2,))
    )

    freqs = freq_base ** (
        -2.0 * torch.arange(head_dim // 2) / head_dim
    )

    freqs = freqs / factors

    theta = positions[:, None] * freqs[None, :]

    # HF uses split-half ordering
    theta = torch.cat((theta, theta), dim=-1)

    cos = theta.cos().unsqueeze(0)
    sin = theta.sin().unsqueeze(0)

    # 5. Hugging Face RoPE
    q_rope, k_rope = apply_rotary_pos_emb(
        q,
        k,
        cos,
        sin,
        unsqueeze_dim=2
    )

    # Convert Q/K to GGML layout
    ref_q = hf_to_ggml(q)[0].numpy()
    ref_k = hf_to_ggml(k)[0].numpy()

    ref_q_rope = hf_to_ggml(q_rope)[0].numpy()
    ref_k_rope = hf_to_ggml(k_rope)[0].numpy()

    ref_v = v[0].numpy()
    ref_e = emb[0].numpy()
    ref_n = nrm[0].numpy()


# ----------------------
# Read GGML outputs
# ----------------------

mine_e = read_tensor("embed", (n_tokens, n_hidden))
mine_n = read_tensor("l0_attn_norm", (n_tokens, n_hidden))

mine_q = read_tensor("l0_q", (n_tokens, n_head, head_dim))
mine_k = read_tensor("l0_k", (n_tokens, n_head_kv, head_dim))
mine_v = read_tensor("l0_v", (n_tokens, n_head_kv, head_dim))

mine_q_rope = read_tensor(
    "l0_q_rope", (n_tokens, n_head, head_dim)
)

mine_k_rope = read_tensor(
    "l0_k_rope", (n_tokens, n_head_kv, head_dim)
)


# ----------------------
# Compare results
# ----------------------

compare("Embedding", mine_e, ref_e)
compare("RMSNorm", mine_n, ref_n)

compare("Query", mine_q, ref_q)
compare("Key", mine_k, ref_k)
compare("Value", mine_v, ref_v)

compare("Query RoPE", mine_q_rope, ref_q_rope)
compare("Key RoPE", mine_k_rope, ref_k_rope)


# ----------------------
# Mathematical checks
# ----------------------

print("\nPosition zero check:")

print("Q:", np.abs(mine_q[0] - mine_q_rope[0]).max())
print("K:", np.abs(mine_k[0] - mine_k_rope[0]).max())

print("\nNorm preservation check:")

print("Q:", np.abs(
    np.linalg.norm(mine_q, axis=-1)
    - np.linalg.norm(mine_q_rope, axis=-1)
).max())

print("K:", np.abs(
    np.linalg.norm(mine_k, axis=-1)
    - np.linalg.norm(mine_k_rope, axis=-1)
).max())

gamma = ln0.weight.detach().numpy()

print("\nRMS(norm / gamma):",
    np.sqrt(((mine_n / gamma) ** 2).mean(1))
)