import math
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)

class SelfAttentionHead(nn.Module):
    def __init__(self, dim, dropout=0, seq_len=32):
        super(SelfAttentionHead, self).__init__()
        self.project_q = nn.Linear(dim, dim)
        self.project_k = nn.Linear(dim, dim)
        self.project_v = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=-1)

        causal_mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool()
        self.register_buffer("causal_mask", causal_mask)

    def forward(self, x, return_attention=False):
        q,k,v = self.project_q(x), self.project_k(x), self.project_v(x)       

        ## q @ k^T / sqrt(d_k)
        attn_scores = torch.matmul(q,k.transpose(-1, -2)) / torch.sqrt(torch.tensor(q.shape[-1], dtype=torch.float32))

        # Causal mask to the attention scores
        masked_attn_scores = attn_scores.masked_fill(self.causal_mask[:attn_scores.shape[-2], : attn_scores.shape[-1]], float('-inf'))

        # Softmax over the masked attention scores
        attention = self.softmax(masked_attn_scores)

        # Dropout on the attention scores
        attention = self.dropout(attention)

        output = torch.matmul(attention, v)

        if return_attention:
            return output, attention

        return output


class NaiveMultiHeadAttention(nn.Module):
    """
    A naive implementation of multi-head self-attention by 
    instantiating many Single-head modules
    """
    def __init__(self, dim, num_heads, dropout=0, seq_len=32):
        super(NaiveMultiHeadAttention, self).__init__()
        assert dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        self.heads = nn.ModuleList([SelfAttentionHead(dim // num_heads, dropout, seq_len) for _ in range(num_heads)])
        self.linear1 = nn.Linear(dim, dim)
        self.linear2 = nn.Linear(dim, dim)

    def forward(self, x):
        logger.debug("NaiveMultiHeadAttention input shape: %s", x.shape)

        x = self.linear1(x)
        x_split = torch.chunk(x, len(self.heads), dim=-1)
        head_outputs = [head(x_split[i]) for i, head in enumerate(self.heads)]
        logger.debug("NaiveMultiHeadAttention head outputs shapes: %s", [h.shape for h in head_outputs])
        concatenated = torch.cat(head_outputs, dim=-1)
        output = self.linear2(concatenated)

        logger.debug("NaiveMultiHeadAttention output shape: %s", output.shape)
        return output
    

class MultiHeadAttention(nn.Module):
    """
    An efficient implementation of multi-head self-attention
    by using a single linear layer to project queries, keys, and values
    for all heads at once.
    """
    def __init__(self, dims, num_heads, dropout=0, seq_len=32, rope=True):
        super(MultiHeadAttention, self).__init__()
        assert dims % num_heads == 0, "Embedding dimension must be divisible by number of heads"

        self.dims = dims
        self.seq_len = seq_len
        self.num_heads = num_heads
        self.head_dims = dims // num_heads
        self.rope = rope
        self._table_len = 0

        # Setup tables to calculate Rotary Positional Embeddings (RoPE)
        if self.rope:
            assert (dims // num_heads) % 2 == 0, "Head dimension must be even for Rotary Positional Embeddings (RoPE)"
            self.base_freq = 10000
            inv_freq = 1.0 / (self.base_freq ** (torch.arange(0, self.head_dims, 2).float() / self.head_dims))
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.register_buffer("cos_table", torch.empty(0), persistent=False)
            self.register_buffer("sin_table", torch.empty(0), persistent=False)

        # The tables are built lazily on the first forward pass, so they land on the
        # right device and dtype directly instead of being built here and then moved.
        self.register_buffer("causal_mask", torch.empty(0, dtype=torch.bool), persistent=False)

        self.qkv_proj = nn.Linear(dims, 3 * dims)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(dims, dims)
        self.sqrt_d = math.sqrt(self.head_dims)


    def _grow_tables(self, length, device, dtype):
        """Rebuild the RoPE tables and causal mask so they cover `length` positions.

        Sizes double on each rebuild so a long generation triggers a handful of
        reallocations rather than one per token. Also rebuilds on a device change,
        which is what makes `model.to(...)` work for buffers that are no longer
        carried in the state dict.

        The mask and the RoPE tables are rebuilt independently: the mask is bool,
        so a dtype change alone must not trigger a fresh length-squared allocation.
        """
        grow = length > self._table_len
        moved = self.causal_mask.device != device

        if grow:
            self._table_len = max(length, 2 * self._table_len, self.seq_len)

        if grow or moved:
            self.causal_mask = torch.triu(
                torch.ones(self._table_len, self._table_len, device=device, dtype=torch.bool),
                diagonal=1,
            )

        if self.rope and (grow or moved or self.cos_table.dtype != dtype):
            positions = torch.arange(self._table_len, device=device, dtype=torch.float32)
            angles = torch.outer(positions, self.inv_freq.to(device=device, dtype=torch.float32))
            angles = torch.cat((angles, angles), dim=-1)
            self.cos_table = angles.cos().to(dtype)
            self.sin_table = angles.sin().to(dtype)

    def _rotate_half(self, x):
        x1 = x[..., :self.head_dims//2]
        x2 = x[..., self.head_dims//2:]
        return torch.cat((-x2, x1), dim=-1)


    def forward(self, x):
        batch_size, seq_len, _ = x.shape

        self._grow_tables(seq_len, x.device, x.dtype)

        # Compute the queries, keys, and values for all heads in one go
        qkv = self.qkv_proj(x)

        # Split the combined QKV tensor into separate Q, K, and V tensors
        q, k, v = torch.chunk(qkv, 3, dim=-1)

        # Reshape Q, K, and V to have separate dimensions for heads
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dims)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dims)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dims)

        # Swap the head and sequence dimensions for Q, K, and V
        # This makes heads a batch dimension, allowing for parallel computation across heads
        q, k, v = q.transpose(1,2), k.transpose(1,2), v.transpose(1,2)

        if self.rope:
            # Add Rotary Positional Embeddings (RoPE) to the queries and keys
            q = (q * self.cos_table[:seq_len, :]) + (self._rotate_half(q) * self.sin_table[:seq_len, :])
            k = (k * self.cos_table[:seq_len, :]) + (self._rotate_half(k) * self.sin_table[:seq_len, :])

        # Compute the attention scores using the scaled dot-product attention formula
        attention_scores = torch.matmul(q, k.transpose(-1, -2)) / self.sqrt_d

        ## Masking
        masked_attention_scores = attention_scores.masked_fill(self.causal_mask[:seq_len, :seq_len], float('-inf'))
        softmax_attention_scores = torch.softmax(masked_attention_scores, dim=-1)

        softmax_attention_scores = self.dropout(softmax_attention_scores)

        output = torch.matmul(softmax_attention_scores, v)
        output = output.transpose(1,2)
        output = output.reshape(batch_size, seq_len, self.dims)

        output = self.linear(output)

        return output


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    x = torch.randn(4,32,64)
    mha = MultiHeadAttention(dims=64, num_heads=4, dropout=0, seq_len=32)
    mha_output = mha(x)
    print("MultiHeadAttention output shape:", mha_output.shape)
