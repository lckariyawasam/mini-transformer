import torch
import torch.nn as nn
from .attention import SelfAttentionHead, MultiHeadAttention

import logging

logger = logging.getLogger(__name__)


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0, seq_len=32, rope=True):
        super(TransformerBlock, self).__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout, seq_len, rope)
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
    def __init__(self, vocab_size, dims=64, num_heads=4, num_layers=2, dropout=0, context_len=32, rope=True, **kwargs):
        super(Transformer, self).__init__()
        self.vocab_size = vocab_size
        self.dims = dims
        self.seq_len = context_len
        self.rope = rope

        self.token_embedding = nn.Embedding(vocab_size, dims)

        if not rope:
            self.positional_embedding = nn.Embedding(context_len, dims)
            self.register_buffer("position_ids", torch.arange(context_len, dtype=torch.long))
        self.embedding_dropout = nn.Dropout(dropout)
        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(dims, num_heads, dropout, context_len, rope) for _ in range(num_layers)]
        )
        # Final layer normalization is added since pre normalization is used in the transformer blocks
        self.final_ln = nn.LayerNorm(dims) 
        self.lm_head = nn.Linear(dims, vocab_size, bias=False)


        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        self.lm_head.weight = self.token_embedding.weight  # Weight tying


    def forward(self, x):
        assert x.dim() == 2, "Input tensor must be of shape (batch_size, seq_len)"
        if not self.rope:
            assert x.size(1) <= self.seq_len, "Input sequence length exceeds the maximum sequence length of the model"

        # NOTE: train/eval mode is the caller's responsibility (see training_loop and generate).
        # Forcing it here would re-enable dropout during evaluation and generation.

        x = self.token_embedding(x)
        if not self.rope:
            x = x + self.positional_embedding(self.position_ids[:x.size(1)])
        x = self.embedding_dropout(x)

        x = self.transformer_blocks(x)
        x = self.final_ln(x)

        output = self.lm_head(x)

        return output


    def generate(self, x, max_new_tokens, temperature=1.0, topk=None):
        """
        Generates new tokens based on the input sequence.
        This method returns a generator that yields one token at a time,
        allowing for streaming generation.
        """
        was_training = self.training  # Remember the mode so it can be restored afterwards
        self.eval()  # Set the model to evaluation mode, disabling dropout
        generated = x.clone()

        try:
            with torch.no_grad():  # Disable gradient computation for generation
                for _ in range(max_new_tokens):
                    # Context crop the sequence when RoPE is not used
                    if not self.rope and generated.size(1) > self.seq_len:
                        generated = generated[:, -self.seq_len:]

                    logits = self.forward(generated)
                    next_token_logits = logits[:, -1, :]  # Get logits for the last token

                    # Negative temperature are taken as 0.0
                    if temperature <= 0:
                        # Greedy decoding: select the token with the highest probability
                        next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                    else:
                        next_token_logits = next_token_logits / temperature

                        if topk is not None:
                            # Restrict sampling to the k highest-scoring tokens. Filtering the
                            # logits first means the softmax renormalises over just those k.
                            k = min(topk, next_token_logits.size(-1))
                            topk_logits, topk_indices = torch.topk(next_token_logits, k)
                            topk_probs = torch.softmax(topk_logits, dim=-1)
                            # multinomial indexes into the top-k subset, so map back to vocab ids
                            sampled = torch.multinomial(topk_probs, num_samples=1)
                            next_token = topk_indices.gather(-1, sampled)
                        else:
                            # Sample the next token probabilistically from the logits
                            next_token_probs = torch.softmax(next_token_logits, dim=-1)
                            next_token = torch.multinomial(next_token_probs, num_samples=1)

                    yield next_token  # Yield the next token for streaming
                    generated = torch.cat((generated, next_token), dim=1)  # Append the predicted token
        finally:
            # Restore the previous mode, even if the caller stops consuming the generator early
            self.train(was_training)

        # End the generator
        return True
    


if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    # Example usage
    vocab_size = 65  # Example vocabulary size
    embed_dim = 64
    num_heads = 4
    num_layers = 2
    context_len = 32
    batch_size = 4

    model = Transformer(vocab_size, embed_dim, num_heads, num_layers, context_len=context_len)
    input_data = torch.randint(0, 65, (4, 32)) 
    output_data = model(input_data)

    print("Input shape:", input_data.shape)
    print("Output shape:", output_data.shape)