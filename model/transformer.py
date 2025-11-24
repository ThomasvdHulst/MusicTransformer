"""
Complete Music Transformer model.

Implements the full Music Transformer
"""

# Import used libraries
import math
import torch
import torch.nn as nn
from typing import Optional
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from model.layers import TransformerDecoderBlock


class MusicTransformer(nn.Module):
    """
    Music Transformer with relative attention and efficient autoregressive generation.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_layers: int = 6,
        num_heads: int = 8,
        d_ff: int = 2048,
        max_rel_dist: int = 1024,
        max_seq_len: int = 5000,
        dropout: float = 0.1,
        pre_norm: bool = True,
        tie_weights: bool = True,
        causal: bool = True,
        compile_model: bool = False,
    ):

        super().__init__()

        assert d_model % num_heads == 0, \
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.pre_norm = pre_norm
        self.tie_weights = tie_weights

        # Token embedding
        # Maps each token to a d_model-dimensional vector
        self.token_embedding = nn.Embedding(vocab_size, d_model)

        # Decode layers
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                max_rel_dist=max_rel_dist,
                dropout=dropout,
                pre_norm=pre_norm,
                causal=causal,
            )
            for _ in range(num_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model) if pre_norm else nn.Identity()

        # Output projection
        self.output_projection = nn.Linear(d_model, vocab_size, bias=False)

        # Dropout
        self.dropout = nn.Dropout(dropout)

        # Weight initialization
        self._init_weights()

        # Weight tying
        if tie_weights:
            # Embedding and output projection share the same weights
            self.output_projection.weight = self.token_embedding.weight

        # Optional compilation (PyTorch 2+)
        if compile_model and hasattr(torch, "compile"):
            print("Compiling model for optimized inference (torch.compile)...")
            self.forward = torch.compile(self.forward, mode="reduce-overhead")

    
    def _init_weights(self):
        for name, param in self.named_parameters():
            if param.dim() > 1:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0.0)

    
    def forward(self, input_ids: torch.Tensor, return_logits: bool = True) -> torch.Tensor:
        """
        Forward pass through the Music Transformer.

        Args:
            input_ids: Input token indices of shape (batch_size, seq_len)
            return_logits: Whether to return logits (True) or probabilities (False)

        Returns:
            output: (batch_size, seq_len, vocab_size) if return_logits else (batch_size, seq_len, d_model)
        """

        x = self.token_embedding(input_ids)
        x = x * math.sqrt(self.d_model)

        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)

        if not return_logits:
            return x

        return self.output_projection(x)


    @torch.no_grad()
    def generate(
        self,
        primer: torch.Tensor,
        max_length: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Generate a sequence autoregressively using sampling.

        This method generates tokens one at a time, conditioning on all previous tokens.

        Args:
            primer: Primer/prompt sequence of shape (batch_size, primer_len)
            This is the initial sequence to condition generation on
            max_length: Maximum total length of generated sequence (including primer)
            temperature: Sampling temperature (higher = more random, lower = more deterministic)
            temperature=1.0 uses the model's raw probabilities
            temperature<1.0 makes distribution sharper (more confident)
            temperature>1.0 makes distribution flatter (more diverse)
            top_k: If specified, only sample from the top k most likely tokens
            This is "top-k sampling" - limits the sampling pool
            top_p: If specified, sample from smallest set of tokens whose cumulative
            probability exceeds p. This is "nucleus sampling" or "top-p sampling"
            Recommended values: 0.9 or 0.95

        Returns:
            Generated sequence of shape (batch_size, max_length)
            This includes both the primer and the newly generated tokens
        """

        # Set model to evaluation mode
        self.eval()

        # Start with the primer sequence
        generated = primer

        # Generate tokens one at a time until we reach max_length
        for _ in range(max_length - primer.shape[1]):
            # Get logits for the entire sequence
            # We only care about the last position for next token prediction
            # Shape: (batch, current_len, vocab_size) -> (batch, vocab_size)
            logits = self.forward(generated)[:, -1, :]

            # Apply temperature scaling
            # Higher temperature = flatter distribution (more random)
            # Lower temperature = sharper distribution (more confident)
            logits = logits / temperature

            # Apply top-k filtering if specified
            if top_k is not None:
                # Find the k-th largest logit for each batch element
                # Shape: (batch, top_k)
                top_k_logits, _ = torch.topk(logits, top_k)
                # Get the smallest of the top-k values (threshold)
                threshold = top_k_logits[..., -1, None]
                # Set all logits below threshold to -inf (will become 0 after softmax)
                indices_to_remove = logits < threshold
                logits[indices_to_remove] = float('-inf')

            # Apply nucleus (top-p) filtering if specified
            if top_p is not None:
                # Sort logits in descending order
                sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
                
                # Compute cumulative probabilities
                sorted_probs = torch.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                # Remove tokens with cumulative probability above threshold
                # Keep tokens until we exceed top_p probability mass
                sorted_indices_to_remove = cumulative_probs > top_p

                # Shift right to keep at least one token
                # This ensures we always have something to sample from
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False

                # Scatter back to original indexing
                indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
                indices_to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')

            # Convert logits to probabilities
            probs = torch.softmax(logits, dim=-1)

            # Sample next token from the probability distribution
            # Shape: (batch, 1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to generated sequence
            # Shape: (batch, current_len + 1)
            generated = torch.cat([generated, next_token], dim=1)

        return generated


    def get_num_params(self, only_trainable: bool = False) -> int:
        """
        Get the number of parameters in the model.

        Args:
            only_trainable: If True, count only trainable parameters.
                          If False, count all parameters.

        Returns:
            Total number of parameters
        """
        if only_trainable:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.parameters())
        

def test_music_transformer():
    """Test the complete Music Transformer model."""
    print("=" * 70)
    print("Testing Music Transformer")
    print("=" * 70)
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    # Test configuration (small model for quick testing)
    batch_size = 2
    seq_len = 2048
    vocab_size = 388  # Piano-e-Competition dataset vocabulary size
    
    config = {
        'vocab_size': vocab_size,
        'd_model': 512,
        'num_layers': 6,
        'num_heads': 8,
        'd_ff': 2048,
        'max_rel_dist': 1024,
        'dropout': 0.1,
        'pre_norm': True,
        'tie_weights': True,
    }
    
    print("\nModel Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Create model
    model = MusicTransformer(**config)
    
    # Count parameters
    total_params = model.get_num_params()
    trainable_params = model.get_num_params(only_trainable=True)
    
    print(f"\nModel Parameters:")
    print(f"  Total: {total_params:,}")
    print(f"  Trainable: {trainable_params:,}")
    
    # Test forward pass
    print("\n" + "-" * 70)
    print("Testing forward pass:")
    print("-" * 70)
    
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    print(f"  Input shape: {input_ids.shape}")
    
    # Forward pass
    logits = model(input_ids)
    print(f"  Output shape: {logits.shape}")
    
    # Verify shape
    assert logits.shape == (batch_size, seq_len, vocab_size), \
        f"Shape mismatch: expected {(batch_size, seq_len, vocab_size)}, got {logits.shape}"
    
    print("  v Forward pass successful!")
    
    # Test generation
    print("\n" + "-" * 70)
    print("Testing generation:")
    print("-" * 70)
    
    primer_len = 32
    max_gen_len = 64
    primer = torch.randint(0, vocab_size, (1, primer_len))
    
    print(f"  Primer length: {primer_len}")
    print(f"  Target length: {max_gen_len}")
    
    # Test with different sampling strategies
    strategies = [
        ("Greedy (temp=0.1)", {'temperature': 0.1}),
        ("Standard (temp=1.0)", {'temperature': 1.0}),
        ("Top-k (k=40)", {'temperature': 1.0, 'top_k': 40}),
        ("Nucleus (p=0.9)", {'temperature': 1.0, 'top_p': 0.9}),
    ]
    
    for name, kwargs in strategies:
        generated = model.generate(primer, max_length=max_gen_len, **kwargs)
        assert generated.shape == (1, max_gen_len), \
            f"Generation length mismatch: {generated.shape}"
        print(f"  v {name}: shape {generated.shape}")
    
    # Test hidden state extraction
    print("\n" + "-" * 70)
    print("Testing hidden state extraction:")
    print("-" * 70)
    
    hidden = model(input_ids, return_logits=False)
    print(f"  Hidden state shape: {hidden.shape}")
    
    assert hidden.shape == (batch_size, seq_len, config['d_model']), \
        f"Hidden state shape mismatch: {hidden.shape}"
    
    print("  v Hidden state extraction successful!")
    
    print("\n" + "v" * 70)
    print("All Music Transformer tests passed!")
    print("v" * 70)


if __name__ == "__main__":
    test_music_transformer()