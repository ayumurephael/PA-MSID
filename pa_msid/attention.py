"""Masked temporal attention and the attention primitive shared by both readouts."""
import torch
from torch import nn
from torch.nn import functional as F


def masked_rows(x, valid):
    return torch.where(valid.unsqueeze(-1), x, 0.0)


def bf16_autocast(x):
    return (x.dtype in (torch.float32, torch.bfloat16)
            and torch.is_autocast_enabled(x.device.type)
            and torch.get_autocast_dtype(x.device.type) == torch.bfloat16)


class StateLinear(nn.Linear):
    """Use BF16 GEMMs under autocast and carry biased residual states in FP32."""

    def forward(self, x):
        if bf16_autocast(x):
            y = F.linear(x, self.weight, None).float()
            return y if self.bias is None else y + self.bias.float()
        return super().forward(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.q_proj = StateLinear(dim, dim)
        self.k_proj = StateLinear(dim, dim)
        self.v_proj = StateLinear(dim, dim)
        self.out_proj = StateLinear(dim, dim)

    def _heads(self, x):
        return x.unflatten(-1, (self.heads, -1)).transpose(1, 2)

    def forward(self, query, memory, key_valid, query_valid, source_chunk=None, *, causal=False):
        q = self._heads(self.q_proj(query))
        k = self._heads(self.k_proj(memory))
        v = self._heads(self.v_proj(memory))
        if bf16_autocast(query):
            q, k, v = q.bfloat16(), k.bfloat16(), v.bfloat16()
        n_queries, n_keys = q.shape[-2], k.shape[-2]
        if causal and n_queries != n_keys:
            raise ValueError("Causal temporal attention requires the same query and memory timeline")
        keys = torch.arange(n_keys, device=q.device) if causal else None
        query_chunk = source_chunk or n_queries
        chunks = []
        for start in range(0, n_queries, query_chunk):
            stop = min(n_queries, start + query_chunk)
            mask = key_valid[:, None, None, :]
            if causal:
                times = torch.arange(start, stop, device=q.device)
                mask = mask & (keys[None, :] <= times[:, None])
            present = mask.any(dim=-1, keepdim=True)
            # A finite dummy row makes empty memory well-defined on all SDPA backends.
            part = F.scaled_dot_product_attention(q[:, :, start:stop], k, v,
                                                  attn_mask=mask | ~present, dropout_p=0.0)
            chunks.append(torch.where(present, part, 0.0).transpose(1, 2).flatten(-2))
        context = self.out_proj(torch.cat(chunks, dim=1).to(query.dtype))
        return masked_rows(context, query_valid & key_valid.any(dim=-1, keepdim=True))
