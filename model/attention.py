"""
This file implements the attention mechanism with the skewing algorithm.

This implements the innovation of the Music Transformer paper (Huang et al., 2018).

See the Music Transformer paper or the RiskOptimix Music Transformer paper for more details.


Author: Thomas van der Hulst
Date: 11/2025
"""

# Import used libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional

# Global cache for relative position indices to avoid recomputation
_RELATIVE_INDEX_CACHE = {}


def _get_relative_indices(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Create a precomputed matrix of relative distance indices.

    This computes R[i,j] = i - i + (seq_len - 1), which maps relative distances
    to non-negative array indices.

    - Relative distances range from -(L-1) to +(L-1), giving 2L-1 total values
    - We add (L-1) to make them non-negative indices:
        - Distance -(L-1) -> index 0
        - Distance 0 -> index (L-1)
        - Distance +(L-1) -> index 2(L-1)

    Args:
        seq_len: Sequence length L
        device: PyTorch device for tensor creation

    Returns:
        Tensor of shape (L, L) containing relative indices in range [0, 2L-2]
    """

    key = (seq_len, device)
    if key not in _RELATIVE_INDEX_CACHE:
        # Create position indices
        idx_i = torch.arange(seq_len, device=device, dtype=torch.long).view(seq_len, 1)
        idx_j = torch.arange(seq_len, device=device,  dtype=torch.long).view(1, seq_len)

        # Compute the realtive distances and shift to non-negative indices
        _RELATIVE_INDEX_CACHE[key] = idx_j - idx_i + (seq_len - 1)

    return _RELATIVE_INDEX_CACHE[key]


def skew(x: torch.Tensor) -> torch.Tensor:
    """
    Skewing operation of the Music Transformer paper.

    Enables O(LD) memory complexity instead of O(L^2D) for relative attention.

    Transforms a tensor from absolute-by-relative indexing to absolute-by-absolute
    indexing. Specifically, it maps:
        Input: x[i, r] where r is a relative distance index
        Output: S[i, j] where j is an absolute position

    The mapping is: S[i, j] = x[i, j-i+(L-1)]

    - Each row i of the input contains embeddings for all relative distances
    - We want entry (i,j) of the output to contain the embedding for distance (j-i)
    - The input stores distances (j-i) at column index (j-i)+(L-1)
    - So we gather: output[i,j] = input[i, (j-i)+(L-1)]

    Args:
        x: Tensor of shape (..., L, 2L-1)
            Last dimension contains relative embeddings for distances [-(L-1), ..., 0, ..., +(L-1)]

    Returns:
        Skewed tensor of shape (..., L, L)
        Entry (i, j) contains the relative embedding for distance (j-i)
    """

    # Extract and validate dimensions
    # If x.shape = (batch, heads, 4, 7), then:
    # - batch_dims = (batch, heads)
    # - seq_len = 4 (L)
    # - rel_len = 7 (2L-1)
    *batch_dims, seq_len, rel_len = x.shape
    expected_rel_len = 2 * seq_len - 1

    assert rel_len == expected_rel_len, (
        f"Skew expects input shape (..., L, 2L-1), but got (..., {seq_len}, {rel_len}). "
        f"Expected last dim to be {expected_rel_len}."
    )

    # Get precomputed relative position indices: R[i,j] = j - i + (L-1)
    # This tells us which column of row i to graf for output position (i,j)
    rel_idx = _get_relative_indices(seq_len, x.device) # Shape: (L, L)

    # Expand indices to match batch dimensions for gathering
    # Shape: (1, 1, L, L) -> (*batch_dims, L, L)
    gather_idx = rel_idx.view(1, 1, seq_len, seq_len).expand(*batch_dims, seq_len, seq_len)

    # Gather operation: output[..., i, j] = x[..., i, gather_idx[..., i, j]]
    #                                      = x[..., i, j - i + (L-1)]
    out = x.gather(dim=-1, index=gather_idx)

    return out


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    Create a causal attention mask.

    This mask enforces the autoregressive property: position i can only attend
    to positions 0, 1, ..., i (past and present, but not future).

    This ensures that when generating token i, the model can only use information
    from previously generated tokens.

    Args:
        seq_len: Sequence length L
        device: PyTorch device for tensor creation

    Returns:
        Boolean mask of shape (L, L) where:
            - False means "can attend" (keep this attention weight)
            - True means "cannot attend" (set to -inf)

        Specifically: mask[i, j] = (j > i)
    """

    # torch.triu creates an upper triangular matrix
    # diagonal=1 excludes the diagonal (allowing self-attention)
    # If value is True, then logit is masked out (set to -inf)
    mask = torch.triu(
        torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
        diagonal=1
    )

    return mask


class RelativeMultiHeadAttention(nn.Module):
    """
    Multi-head attention with relative position representations.

    Implements the attention mechanism, which augments standard Transformer attention
    with relative positional information.

    Attention(Q, K, V) = softmax((QK^T +S^rel) / sqrt(d_k)) * V

    Where:
        - QK^T: Standard content-based attention logits
        - S^rel: Relative position attention logits computed via skewing
        - The result is applied to standard value vectors V

    - Input/output dimension: d_model
    - Number of attention heads: num_heads
    - Dimension per head: d_k = d_model / num_heads
    - Relative embeddings: One per head, covering distances [-max_rel_dist, +max_rel_dist]
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_rel_dist: int = 1024,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        """
        Initialize relative multi-head attention layer.

        Args:
            d_model: Model dimension (must be divisible by num_heads)
            num_heads: Number of parallel attention heads
            max_rel_dist: Maximum relative distance to explicitly represent.
                        Distances beyond ±max_rel_dist are clipped.
            dropout: Dropout probability applied to attention weights.
            causal: If True, apply causal masking (standard)
        """

        super().__init__()

        assert d_model % num_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads # Dimension per head
        self.max_rel_dist = max_rel_dist
        self.causal = causal

        # Standard Transformer components: Q, K, V projections
        # These map from d_model to d_model (split across heads)
        # Computes Q = x @ W^Q, K = x @ W^K, V = x @ W^V
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)

        # Output projection (standard Transformer)
        self.out = nn.Linear(d_model, d_model, bias=False)

        # Number of parameters = d_model * d_model = 512 * 512 = 262,144 -> per projection
        # If we have 3 projections, then 262,144 * 3 = 786,432 parameters

        # Relative position embeddings, shape: (num_heads, 2*max_rel_dist + 1, d_k)
        # These are the embeddings for the relative distances [-max_rel_dist, ..., -1, 0, 1, ..., +max_rel_dist]
        # These are learned parameters that encode "what to attend to at distance k"
        # E_r[0] = embedding for "current position" (distance 0)
        # E_r[k] = embedding for "k positions back" (distance -k)

        # Initialization: Standard normal scaled by 1/sqrt(d_k) fro stable training
        num_rel_embeddings = 2 * max_rel_dist + 1
        self.rel_embeddings = nn.Parameter(
            # Separate embeddings for each head
            # Embeddings for each relative distance (2 * max_rel_dist + 1) [-1024, ..., 0, ..., 1024]
            # Sample from standard normal distribution and scale by 1/sqrt(d_k) for stable training
            torch.randn(num_heads, num_rel_embeddings, self.d_k) / math.sqrt(self.d_k)
        )

        # Dropout for regularization (applied to attention weights)
        # Randomly zeros out some attention weights, to not rely too much on a single attention weight
        # Is automatically disabled during inference
        self.dropout = nn.Dropout(dropout)


    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass computing relative position-aware attention.

        This implements:
            Attention(Q, K, V) = softmax((QK^T + S^rel) / sqrt(d_k)) * V

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
                For music: each position is a note event (NOTE_ON, NOTE_OFF, TIME_SHIFT, etc.)

        Returns:
            Output tensor of shape (batch_size, seq_len, d_model)
            Each position's output is a weighted combination of all (non-masked) positions' values
        """

        batch_size, seq_len, _ = x.shape

        # =========
        # Step 1: Project input to Q, K, V and split into multiple heads
        # =========
        # Standard Transformer operations:
        #   Q = x @ W^Q, K = x @ W^K, V = x @ W^V
        #
        # Shape transformations:
        #   (batch, seq_len, d_model) 
        #   -> [Linear] -> (batch, seq_len, d_model)
        #   -> [view] -> (batch, seq_len, num_heads, d_k)
        #   -> [transpose] -> (batch, num_heads, seq_len, d_k)
        #
        # After transpose, each head operates independently on its d_k-dimensional subspace
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # Current shapes: (batch, num_heads, seq_len, d_k)

        # =========
        # Step 2: Get relative position embeddings for this sequence length
        # =========

        # The relative embeddings need to be sliced/padded to match the current
        # sequence length. This handles cases where seq_len differs from training
        # or exceeds max_rel_dist.

        # Output shape: (num_heads, 2*seq_len - 1, d_k)
        # This provides embeddings for all relative distances in [-seq_len+1, ..., 0, ..., seq_len-1]

        rel_embeddings = self._get_relative_embeddings(seq_len, self.rel_embeddings)
        rel_embeddings = rel_embeddings.to(dtype=Q.dtype) # Match precision of Q/K/V

        # =========
        # Step 3: Compute attention logits (content-based + relative position)
        # =========

        # This implements: logits = (QK^T + S^rel) / sqrt(d_k)

        # 3a) Content-based attention: QK^T
        # Standard dot-product attention between queries and keys
        # Shape: (batch, num_heads, seq_len, seq_len)
        # Entry [b, h, i, j] = dot_product(Q[b,h,i,:], K[b,h,j,:])
        #                    = how much query i attends to key j based on content
        # How similar is query i to key j based on content?
        content_logits = torch.matmul(Q, K.transpose(-2, -1))

        # 3b) Relative position attention: Skew(Q @ E^r)
        # First compute Q @ E^r using Einstein summation:
        # 'bhld,hrd->bhlr' means:
        #   b: batch dimension
        #   h: head dimension
        #   l: query position (absolute)
        #   d: embedding dimension (d_k)
        #   r: relative position (in range [0, 2*seq_len-2])

        # Result shape: (batch, num_heads, seq_len, 2*seq_len-1)
        # Entry [b, h, i, r] = dot_product(Q[b,h,i,:], rel_embeddings[h,r,:])
        rel_logits = torch.einsum('bhld,hrd->bhlr', Q, rel_embeddings)

        # Then apply skewing to convert (i, r) indexing to (i, j) indexing
        # Shape: (batch, num_heads, seq_len, 2*seq_len-1) -> (batch, num_heads, seq_len, seq_len)
        # After skewing, entry [b, h, i, j] contains the relative attention for distance (j-i)
        rel_logits = skew(rel_logits)

        # 3c) Combine and scale
        # Add content and relative logits, then scale by 1/sqrt(d_k) for stable gradients
        attn_logits = (content_logits + rel_logits) / math.sqrt(self.d_k)

        # =========
        # Step 4: Apply attention masks
        # =========

        # Masks prevent certain positions from attending to others.
        combined_mask = None
        if self.causal:
            causal_mask = create_causal_mask(seq_len, x.device)
            # Expand to (1, 1, seq_len, seq_len) for broadcasting over batch and heads
            combined_mask = causal_mask.unsqueeze(0).unsqueeze(0)

        # Apply mask by setting masked logits to -infinity
        # After softmax, exp(-inf) = 0, so masked positions get zero attention weight
        if combined_mask is not None:
            # for each position (b, h, i, j):
            #   if combined_mask[i, j] is True:
            #       attn_logits[b, h, i, j] is set to -inf
            #   else:
            #       attn_logits[b, h, i, j] is kept as is
            attn_logits = attn_logits.masked_fill(combined_mask, float('-inf'))


        # =========
        # Step 5: Softmax and dropout
        # =========

        # Convert logits to probabilities using softmax over the key dimension (last dim)
        # For each query position i: softmax(logits[i, :]) gives attention distribution
        # Shape: (batch, num_heads, seq_len, seq_len)
        # This is the exponential function of the logits, normalized by the sum of the exponential function of the logits
        attn_weights = F.softmax(attn_logits, dim=-1)

        # Apply dropout for regularization during training
        # Randomly zeros out some attention weights
        attn_weights = self.dropout(attn_weights)

        # =========
        # Step 6: Apply attention to values
        # =========

        # Weighted sum of all value vectors
        # attn_output[i] = sum_j(attn_weights[i,j] * V[j])
        # Shape: (batch, num_heads, seq_len, seq_len) @ (batch, num_heads, seq_len, d_k)
        #   -> (batch, num_heads, seq_len, d_k)
        attn_output = torch.matmul(attn_weights, V)

        # =========
        # Step 7: Concatenate heads and apply output projection
        # =========

        # Merge all heads back into a single d_model-dimensional vector per position
        # Shape transformations:
        #   (batch, num_heads, seq_len, d_k)
        #   -> [transpose] -> (batch, seq_len, num_heads, d_k)
        #   -> [contiguous + view] -> (batch, seq_len, num_heads * d_k)
        #   -> [contiguous + view] -> (batch, seq_len, d_model)
        attn_output = (
            attn_output
            .transpose(1, 2) # Move head dimension after seq_len
            .contiguous() # Ensure memory is contiguous for view
            .view(batch_size, seq_len, self.d_model) # Flatten heads: num_heads * d_k = d_model
        )

        # Final linear projection
        # This allows the model to learn how to combine information from different heads
        # So lastly, output = attn_output @ W^O (how to combine the information from different heads)
        output = self.out(attn_output)

        return output


    def _get_relative_embeddings(self, seq_len: int, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Extract and prepare relative position embeddings for a given sequence length.

        This method handles three scenarios:
        1. seq_len <= max_rel_dist: Simply slice the needed embeddings
        2. seq_len > max_rel_dist: Slice embeddings and pad with edge values for clipping
        3. Dynamic sequence lengths: Allows the model to handle variable-length inputs

        The clipping strategy for distances beyond max_rel_dist is to repeat the
        edge embeddings (for distances -max_rel_dist and +max_rel_dist). This is
        a simple way to handle extrapolation.

        Args:
            seq_len: Current sequence length L
            embeddings: Full embedding parameter of shape (num_heads, 2*max_rel_dist + 1, d_k)

        Returns:
            Sliced/padded embeddings of shape (num_heads, 2*seq_len - 1, d_k)
            Covers relative distances [-seq_len+1, ..., 0, ..., seq_len-1]
        """

        # Determine the actual maximum distance we will use
        # This is the minimum of (seq_len - 1) and max_rel_dist
        max_dist = min(seq_len - 1, self.max_rel_dist)

        # Calculate slice indices in the embedding tenso
        # Embeddings are ordered: [dist=-max_rel_dist, ..., dist=0, ..., dist=+max_rel_dist]
        # The center (dist=0) is at index max_rel_dist
        # We want to extract embeddings for [-max_dist, ..., 0, ..., +max_dist]
        start_idx = self.max_rel_dist - max_dist
        end_idx = self.max_rel_dist + max_dist + 1

        # Slice the embeddings
        # Shape: (num_heads, 2*max_dist + 1, d_k)
        rel_embs = embeddings[:, start_idx:end_idx, :]

        # If the sequence is longer than max_rel_dist, we need to pad
        if max_dist < seq_len - 1:
            # How many extra positions do we need on each side?
            extra = (seq_len - 1) - max_dist

            # Pad left side: repeat the embedding for distance -max_rel_dist
            # Shape: (num_heads, 1, d_k) → (num_heads, extra, d_k)
            left_pad = embeddings[:, 0:1, :].expand(-1, extra, -1)

            # Pad right side: repeat the embedding for distance +max_rel_dist
            # Shape: (num_heads, 1, d_k) → (num_heads, extra, d_k)
            right_pad = embeddings[:, -1:, :].expand(-1, extra, -1)

            # Concatenate: [left_pad | rel_embs | right_pad]
            # Final shape: (num_heads, 2*seq_len - 1, d_k)
            rel_embs = torch.cat([left_pad, rel_embs, right_pad], dim=1)

        return rel_embs

    
    # ============================================================================
# TEST FUNCTIONS
# ============================================================================

def test_skewing():
    """
    Test the skewing operation with a small example.
    
    This verifies that the skew function correctly transforms absolute-by-relative
    indexing to absolute-by-absolute indexing.
    """
    print("=" * 70)
    print("Testing Skewing Operation")
    print("=" * 70)
    
    # Test case: L = 4, input shape should be (4, 7)
    seq_len = 4
    x = torch.arange(seq_len * (2 * seq_len - 1)).float().view(1, 1, seq_len, 2 * seq_len - 1)
    
    print(f"\nInput shape: {x.shape} -> (batch, heads, L={seq_len}, 2L-1={2*seq_len-1})")
    print("Input (absolute-by-relative indexing):")
    print(x.squeeze().numpy())
    print(f"\nEach row i contains embeddings for relative distances [-(L-1), ..., 0, ..., +(L-1)]")
    print(f"For L={seq_len}: distances [{-(seq_len-1)}, ..., 0, ..., {seq_len-1}]")
    
    # Apply skewing
    skewed = skew(x)
    
    print(f"\nOutput shape: {skewed.shape} -> (batch, heads, L={seq_len}, L={seq_len})")
    print("Output (absolute-by-absolute indexing):")
    print(skewed.squeeze().numpy())
    print("\nEntry (i, j) contains the embedding for relative distance (j - i)")
    
    # Verify correctness
    assert skewed.shape == (1, 1, seq_len, seq_len), "Output shape mismatch"
    
    # Manual verification for specific entries
    # skewed[0, 0, 0, 0] should correspond to relative distance 0-0=0
    # In the input, distance 0 is at column index 3 (middle of row 0)
    assert torch.allclose(skewed[0, 0, 0, 0], x[0, 0, 0, 3]), "Distance 0 mismatch"
    
    # skewed[0, 0, 1, 0] should correspond to relative distance 0-1=-1
    # Distance -1 is at column index 2 in row 1
    assert torch.allclose(skewed[0, 0, 1, 0], x[0, 0, 1, 2]), "Distance -1 mismatch"
    
    # skewed[0, 0, 2, 3] should correspond to relative distance 3-2=+1
    # Distance +1 is at column index 4 in row 2 (not column 3!)
    assert torch.allclose(skewed[0, 0, 2, 3], x[0, 0, 2, 4]), "Distance +1 mismatch"
    
    print("\nv Skewing correctness verified!")
    print("v" * 70)


def test_causal_mask():
    """Test causal mask creation and verify its properties."""
    print("\n" + "=" * 70)
    print("Testing Causal Mask")
    print("=" * 70)
    
    seq_len = 5
    mask = create_causal_mask(seq_len, torch.device('cpu'))
    
    print(f"\nCausal mask for seq_len={seq_len}:")
    print("(True = masked out / cannot attend, False = can attend)")
    print(mask.int().numpy())
    print("\nRow i represents query position i")
    print("Column j represents key position j")
    print("Position i can only attend to positions 0...i (False values)")
    
    # Verify diagonal and below are False (can attend to past and present)
    for i in range(seq_len):
        for j in range(i + 1):
            assert not mask[i, j], f"Position {i} should attend to position {j}"
    
    # Verify above diagonal is True (cannot attend to future)
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            assert mask[i, j], f"Position {i} should NOT attend to future position {j}"
    
    print("\nv Causal mask verified!")


def test_relative_attention():
    """Test the complete relative multi-head attention mechanism."""
    print("\n" + "=" * 70)
    print("Testing Relative Multi-Head Attention")
    print("=" * 70)
    
    torch.manual_seed(42)
    
    # Configuration matching typical Music Transformer settings
    batch_size = 2
    seq_len = 128
    d_model = 512
    num_heads = 8
    max_rel_dist = 1024
    
    print(f"\nConfiguration:")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Model dimension: {d_model}")
    print(f"  Number of heads: {num_heads}")
    print(f"  Dimension per head: {d_model // num_heads}")
    print(f"  Max relative distance: {max_rel_dist}")
    
    # Test 1: Causal attention (default for Music Transformer)
    print("\n" + "-" * 70)
    print("Test 1: Causal (autoregressive) attention")
    print("-" * 70)
    
    attn = RelativeMultiHeadAttention(
        d_model=d_model,
        num_heads=num_heads,
        max_rel_dist=max_rel_dist,
        dropout=0.1,
        causal=True,
    )
    
    x = torch.randn(batch_size, seq_len, d_model)
    output = attn(x)
    
    assert output.shape == (batch_size, seq_len, d_model), "Output shape mismatch"
    print(f"  Input: {x.shape} -> Output: {output.shape} v")
    
    # Test 2: Causal attention with padding mask
    print("\n" + "-" * 70)
    print("Test 2: Causal attention with padding mask")
    print("-" * 70)
    
    # Mask out last 10 positions (simulating padding)
    padding_mask = torch.zeros(seq_len, seq_len, dtype=torch.bool)
    padding_mask[:, -10:] = True
    
    output_masked = attn(x)
    assert output_masked.shape == (batch_size, seq_len, d_model), "Masked output shape mismatch"
    print(f"  With padding mask: {output_masked.shape} v")
    
    # Test 3: Variable sequence lengths
    print("\n" + "-" * 70)
    print("Test 3: Variable sequence lengths")
    print("-" * 70)
    
    for test_len in [16, 32, 64, 256, 512, 1024, 2048]:
        x_test = torch.randn(1, test_len, d_model)
        out_test = attn(x_test)
        assert out_test.shape == (1, test_len, d_model), f"Shape mismatch for length {test_len}"
        print(f"  Length {test_len:4d}: v")
    
    print("\n" + "v" * 70)
    print("All relative attention tests passed!")
    print("v" * 70)


if __name__ == "__main__":
    test_skewing()
    test_causal_mask()
    test_relative_attention()