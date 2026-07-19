import torch
import torch.nn as nn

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