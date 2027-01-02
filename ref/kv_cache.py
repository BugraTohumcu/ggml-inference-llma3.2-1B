import torch
import numpy as np
from transformers import DynamicCache

# compares kv_store with Hugging Face cache
# run test_kv first, it writes dump/kv_store.bin

n_tokens = 4
n_head_kv = 8
head_dim = 64

# same fake K as test_kv.cpp: 0, 1, 2, ...
k = torch.arange(n_tokens * n_head_kv * head_dim, dtype=torch.float32)
k = k.reshape(1, n_tokens, n_head_kv, head_dim)

# HF layout: [batch, n_head_kv, n_tokens, head_dim]
k = k.transpose(1, 2)

# write 3 tokens, then 1 more
# HF wants K and V together, we only compare K
cache = DynamicCache()
cache.update(k[:, :, :3], k[:, :, :3], 0)
ref, _ = cache.update(k[:, :, 3:], k[:, :, 3:], 0)

# back to our layout: [n_tokens, n_head_kv, head_dim]
ref = ref.transpose(1, 2)[0].numpy()

mine = np.fromfile("dump/kv_store.bin", dtype=np.float32)
mine = mine.reshape(n_tokens, n_head_kv, head_dim)

print("saved tokens:", cache.get_seq_length())
print("max diff:", np.abs(mine - ref).max())
print("passed:", np.array_equal(mine, ref))
