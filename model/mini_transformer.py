import torch
import torch.nn as nn
from attention import SelfAttentionHead, MultiHeadAttention

import logging

logger = logging.getLogger(__name__)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0, seq_len=32):
        super(TransformerBlock, self).__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout, seq_len)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
        )

    def forward(self, x):
        # Apply layer normalization before attention
        x_norm = self.ln1(x)
        attn_output = self.attention(x_norm)
        x = x + attn_output  # Residual connection

        # Apply layer normalization before MLP
        x_norm = self.ln2(x)
        mlp_output = self.mlp(x_norm)
        x = x + mlp_output  # Residual connection

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("TransformerBlock output shape: %s", x.shape)
            logger.debug("TransformerBlock output slice [0, :5, :5]: %s", x[0, :5, :5])  # Log a small slice of the output for debugging

        return x
        


class Transformer(nn.Module):
    def __init__(self, embed_dim, num_heads, num_layers=2, dropout=0, seq_len=32):
        super(Transformer, self).__init__()
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(embed_dim, num_heads, dropout, seq_len) for _ in range(num_layers)]
        )

        # Final layer normalization is added since pre normalization is used in the transformer blocks
        self.final_ln = nn.LayerNorm(embed_dim) 

    def forward(self, x):
        output = self.transformer_blocks(x)
        output = self.final_ln(output)
        return output
    


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    # Example usage
    embed_dim = 64
    num_heads = 4
    num_layers = 2
    seq_len = 32
    batch_size = 4

    model = Transformer(embed_dim, num_heads, num_layers, seq_len=seq_len)
    input_data = torch.rand(batch_size, seq_len, embed_dim)  # Random input data
    output_data = model(input_data)

    print("Input shape:", input_data.shape)
    print("Output shape:", output_data.shape)