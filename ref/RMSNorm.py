import numpy as np
import torch
import torch.nn.functional as F

from transformers.models.llama.modeling_llama import LlamaRMSNorm

x = np.array([1, 2, 3, 4], dtype=np.float32)
gamma = np.array([1, 2, 0.5, 1], dtype=np.float32)

eps = 1e-5

np_result = x / np.sqrt(np.mean(x ** 2) + eps) * gamma

x_torch = torch.from_numpy(x)
gamma_torch = torch.from_numpy(gamma)

torch_result = F.rms_norm(
    x_torch,
    normalized_shape=(4,),
    weight=gamma_torch,
    eps=eps
)

llama_norm = LlamaRMSNorm(hidden_size=4, eps=eps)

with torch.no_grad():
    llama_norm.weight.copy_(gamma_torch)
    llama_result = llama_norm(x_torch)

print("NumPy:        ", np_result)
print("PyTorch:      ", torch_result.numpy())
print("Transformers: ", llama_result.numpy())