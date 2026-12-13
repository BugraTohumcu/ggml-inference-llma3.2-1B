import torch, numpy as np
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "/home/bugra/Desktop/models",
    gguf_file="Llama-3.2-1B-Instruct.F32.gguf",
    dtype=torch.float32,
).eval()

ids = torch.tensor([[15, 42, 71]])
ln0 = model.model.layers[0].input_layernorm
with torch.no_grad():
    emb = model.model.embed_tokens(ids)[0].numpy()
    nrm = ln0(torch.from_numpy(emb)).numpy()
gamma = ln0.weight.detach().numpy()

mine_e = np.fromfile("dump/embed.bin",        dtype=np.float32).reshape(3, 2048)
mine_n = np.fromfile("dump/l0_attn_norm.bin", dtype=np.float32).reshape(3, 2048)

print("embed diff :", np.abs(mine_e - emb).max())     # 0 
print("norm diff  :", np.abs(mine_n - nrm).max())     # ~1e-6
print("RMS(norm/γ):", np.sqrt(((mine_n / gamma)**2).mean(1)))   # ~1.0 