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
        self.linear = nn.Linear(dim, dim)

    def forward(self, x):
        logger.debug("NaiveMultiHeadAttention input shape: %s", x.shape)

        x_split = torch.chunk(x, len(self.heads), dim=-1)
        head_outputs = [head(x_split[i]) for i, head in enumerate(self.heads)]
        logger.debug("NaiveMultiHeadAttention head outputs shapes: %s", [h.shape for h in head_outputs])
        concatenated = torch.cat(head_outputs, dim=-1)
        output = self.linear(concatenated)

        logger.debug("NaiveMultiHeadAttention output shape: %s", output.shape)
        return output
    


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    x = torch.randn(4,32,64)
    mha = NaiveMultiHeadAttention(dim=64, num_heads=4, seq_len=32)
    mha(x)
