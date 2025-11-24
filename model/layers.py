"""
Additional layers for the Music Transformer.

Implements the feed-forward network and decoder block components.
"""

# Import used libraries
import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """
    Position-wise feed-forward network (FFN).

    Implements the function:
        FFN(x) = ReLU(x @ W1 + b1) @ W2 + b2

    This is applied independently to each position in the sequence.
    The FFN consists of two linear transformation with a ReLU activation in between.

    According to the paper, d_ff is typically 4 * d_model.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        """
        Initialize feed-forward layer.

        Args:
            d_model: Model dimension (input and output dimension)
            d_ff: Feed-forward inner dimension (typically 4 * d_model)
            dropout: Dropout probability applied after the activation
        """

        super().__init__()

        # First linear transformation: d_model -> d_ff
        self.linear1 = nn.Linear(d_model, d_ff)

        # Second linear transformation: d_ff -> d_model
        self.linear2 = nn.Linear(d_ff, d_model)

        # Dropout applied after activation
        self.dropout = nn.Dropout(dropout)

        # ReLU activation
        self.activation = nn.ReLU()


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the feed-forward network.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
        """

        # First linear transformation
        # Shape: (batch, seq_len, d_model) -> (batch, seq_len, d_ff)
        x = self.linear1(x)

        # Apply ReLU activation
        # Shape: (batch, seq_len, d_ff) -> (batch, seq_len, d_ff)
        x = self.activation(x)

        # Apply dropout for regularization
        # Shape: (batch, seq_len, d_ff) -> (batch, seq_len, d_ff)
        x = self.dropout(x)

        # Second linear transformation back to model dimension
        # Shape: (batch, seq_len, d_ff) -> (batch, seq_len, d_model)
        x = self.linear2(x)

        return x


class TransformerDecoderBlock(nn.Module):
    """
    A single Transformer decoder block with relative position-aware attention.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_rel_dist: int,
        dropout: float = 0.1,
        pre_norm: bool = True, # Pre-normalization (standard for Music Transformer), False for original Transformer
        causal: bool = True,
    ):

        super().__init__()

        self.pre_norm = pre_norm

        try:
            from model.attention import RelativeMultiHeadAttention
        except ImportError:
            from attention import RelativeMultiHeadAttention

        # Relative position-aware self-attention
        self.attention = RelativeMultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads,
            max_rel_dist=max_rel_dist,
            dropout=dropout,
            causal=causal,
        )

        # Feed-forward sub-layer
        self.feed_forward = FeedForward(d_model, d_ff, dropout)

        # Normalization layers
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        # Dropout
        self.dropout = nn.Dropout(dropout)

    
    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)
            mask: Optional mask tensor

        Returns:
            output: (batch, seq_len, d_model)
        """

        # Self-attention sub-layer
        if self.pre_norm:
            # Pre-LN: normalize before sub-layer
            norm_x = self.norm1(x)
            attn_output = self.attention(norm_x)
            x = x + self.dropout(attn_output)
        else:
            # Post-LN: normalize after sub-layer
            attn_output = self.attention(x)
            x = self.norm1(x + self.dropout(attn_output))

        # Feed-forward sub-layer
        if self.pre_norm:
            ff_output = self.feed_forward(self.norm2(x))
            x = x + self.dropout(ff_output)
        else:
            ff_output = self.feed_forward(x)
            x = self.norm2(x + self.dropout(ff_output))

        return x


def test_feed_forward():
    """Test feed-forward layer."""
    print("=" * 70)
    print("Testing Feed-Forward Layer")
    print("=" * 70)
    
    # Parameters
    batch_size = 2
    seq_len = 2048
    d_model = 512
    d_ff = 2048  # Typically 4 * d_model
    
    print(f"\nConfiguration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Model dimension: {d_model}")
    print(f"  Feed-forward dimension: {d_ff}")
    
    # Create feed-forward layer
    ff = FeedForward(d_model, d_ff)
    
    # Create dummy input
    x = torch.randn(batch_size, seq_len, d_model)
    
    print(f"\nInput shape: {x.shape}")
    
    # Forward pass
    output = ff(x)
    
    print(f"Output shape: {output.shape}")
    
    # Verify shape
    assert output.shape == (batch_size, seq_len, d_model), \
        f"Shape mismatch: expected {(batch_size, seq_len, d_model)}, got {output.shape}"
    
    # Count parameters
    total_params = sum(p.numel() for p in ff.parameters())
    print(f"\nParameters: {total_params:,}")
    
    print("\n" + "v" * 70)
    print("Feed-forward test passed!")
    print("v" * 70)


def test_decoder_block():
    """Test decoder block with both Pre-LN and Post-LN."""
    print("\n" + "=" * 70)
    print("Testing Transformer Decoder Block")
    print("=" * 70)
    
    # Parameters
    batch_size = 2
    seq_len = 2048
    d_model = 512
    num_heads = 8
    d_ff = 2048
    max_rel_dist = 1024
    
    print(f"\nConfiguration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Model dimension: {d_model}")
    print(f"  Number of heads: {num_heads}")
    print(f"  Feed-forward dimension: {d_ff}")
    print(f"  Max relative distance: {max_rel_dist}")
    
    # Create dummy input
    x = torch.randn(batch_size, seq_len, d_model)
    
    # Test Pre-LN with causal masking (default for Music Transformer)
    print("\n" + "-" * 70)
    print("Testing Pre-LN with causal masking (Music Transformer default):")
    print("-" * 70)
    
    block_pre_causal = TransformerDecoderBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        max_rel_dist=max_rel_dist,
        pre_norm=True,
        causal=True,  # Autoregressive
    )
    
    output_pre = block_pre_causal(x)
    
    assert output_pre.shape == (batch_size, seq_len, d_model), \
        f"Pre-LN shape mismatch: {output_pre.shape}"
    
    total_params_pre = sum(p.numel() for p in block_pre_causal.parameters())
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output_pre.shape}")
    print(f"  Parameters: {total_params_pre:,}")
    print("  v Pre-LN with causal masking works!")
    
    # Test Post-LN (original Transformer)
    print("\n" + "-" * 70)
    print("Testing Post-LN with causal masking:")
    print("-" * 70)
    
    block_post = TransformerDecoderBlock(
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        max_rel_dist=max_rel_dist,
        pre_norm=False,
        causal=True,
    )
    
    output_post = block_post(x)
    
    assert output_post.shape == (batch_size, seq_len, d_model), \
        f"Post-LN shape mismatch: {output_post.shape}"
    
    total_params_post = sum(p.numel() for p in block_post.parameters())
    
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {output_post.shape}")
    print(f"  Parameters: {total_params_post:,}")
    print("  v Post-LN with causal masking works!")
    

if __name__ == "__main__":
    test_feed_forward()
    test_decoder_block()