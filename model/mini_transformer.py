import torch
import torch.nn as nn
from attention import SelfAttentionHead


class Transformer(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0, seq_len=32):
        super(Transformer, self).__init__()
        self.attention = SelfAttentionHead(embed_dim, dropout, seq_len)

        ## Using only AttentionLayer for now to check that it works

    def forward(self, x):
        x = self.attention(x)
        return x
    


if __name__ == "__main__":
    # Example usage
    embed_dim = 64
    num_heads = 1
    seq_len = 32
    batch_size = 2

    model = Transformer(embed_dim, num_heads, seq_len=seq_len)
    input_data = torch.rand(batch_size, seq_len, embed_dim)  # Random input data
    output_data = model(input_data)

    print("Input shape:", input_data.shape)
    print("Output shape:", output_data.shape)