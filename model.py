"""
Multi-Modal Neural Navigator Model
Combines vision encoding, text embedding, and transformer decoder for path prediction.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class VisionEncoder(nn.Module):
    """
    CNN-based vision encoder for extracting features from map images.
    Uses a simple but effective architecture for 128x128 images.
    """

    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.embed_dim = embed_dim

        # CNN backbone
        self.features = nn.Sequential(
            # Block 1: 128x128 -> 64x64
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 2: 64x64 -> 32x32
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: 32x32 -> 16x16
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 4: 16x16 -> 8x8
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 5: 8x8 -> 4x4
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )

        # Project to embedding dimension (512 * 4 * 4 = 8192 -> embed_dim)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

        # Also output spatial features for attention
        self.spatial_proj = nn.Conv2d(512, embed_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> tuple:
        """
        Args:
            x: Image tensor of shape (B, 3, 128, 128)

        Returns:
            global_feat: Global image features (B, embed_dim)
            spatial_feat: Spatial features (B, 16, embed_dim) for attention
        """
        features = self.features(x)  # (B, 512, 4, 4)

        # Global feature
        global_feat = self.proj(features)  # (B, embed_dim)

        # Spatial features for cross-attention
        spatial = self.spatial_proj(features)  # (B, embed_dim, 4, 4)
        B, C, H, W = spatial.shape
        spatial_feat = spatial.view(B, C, H * W).permute(0, 2, 1)  # (B, 16, embed_dim)

        return global_feat, spatial_feat


class TextEncoder(nn.Module):
    """
    Text encoder using learnable embeddings.
    """

    def __init__(self, vocab_size: int, embed_dim: int = 256, max_len: int = 10):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len

        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Positional encoding
        self.pos_embedding = nn.Embedding(max_len, embed_dim)

        # Layer norm
        self.norm = nn.LayerNorm(embed_dim)

        # Project to get global text feature
        self.global_proj = nn.Sequential(
            nn.Linear(embed_dim * max_len, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )

    def forward(self, tokens: torch.Tensor) -> tuple:
        """
        Args:
            tokens: Token indices of shape (B, max_len)

        Returns:
            global_feat: Global text features (B, embed_dim)
            token_feat: Per-token features (B, max_len, embed_dim)
        """
        B, L = tokens.shape

        # Token embeddings
        token_emb = self.token_embedding(tokens)  # (B, L, embed_dim)

        # Positional embeddings
        positions = torch.arange(L, device=tokens.device).unsqueeze(0).expand(B, -1)
        pos_emb = self.pos_embedding(positions)  # (B, L, embed_dim)

        # Combine
        token_feat = self.norm(token_emb + pos_emb)  # (B, L, embed_dim)

        # Global feature (flatten and project)
        global_feat = self.global_proj(token_feat.view(B, -1))  # (B, embed_dim)

        return global_feat, token_feat


class MultiHeadAttention(nn.Module):
    """Multi-head self/cross attention."""

    def __init__(self, embed_dim: int, num_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B, L_q, _ = query.shape
        _, L_k, _ = key.shape

        # Project
        Q = self.q_proj(query).view(B, L_q, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(key).view(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(value).view(B, L_k, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention scores
        scores = torch.matmul(Q, K.transpose(-2, -1)) / self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # Apply attention to values
        out = torch.matmul(attn, V)  # (B, heads, L_q, head_dim)
        out = out.transpose(1, 2).contiguous().view(B, L_q, self.embed_dim)

        return self.out_proj(out)


class TransformerDecoderLayer(nn.Module):
    """Single transformer decoder layer with self-attention and cross-attention."""

    def __init__(self, embed_dim: int, num_heads: int = 8, ff_dim: int = 1024, dropout: float = 0.1):
        super().__init__()

        self.self_attn = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(embed_dim, num_heads, dropout)

        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout)
        )

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.norm3 = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self attention
        x = x + self.dropout(self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), tgt_mask))

        # Cross attention to memory (image + text features)
        x = x + self.dropout(self.cross_attn(self.norm2(x), memory, memory))

        # Feed forward
        x = x + self.ff(self.norm3(x))

        return x


class PathDecoder(nn.Module):
    """
    Transformer decoder for generating path coordinates.
    """

    def __init__(
        self,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        ff_dim: int = 1024,
        path_len: int = 10,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.path_len = path_len

        # Learnable query tokens for path positions
        self.path_queries = nn.Parameter(torch.randn(1, path_len, embed_dim) * 0.02)

        # Positional encoding for path sequence
        self.pos_encoding = nn.Embedding(path_len, embed_dim)

        # Transformer decoder layers
        self.layers = nn.ModuleList([
            TransformerDecoderLayer(embed_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])

        # Final projection to coordinates
        self.coord_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),  # (x, y) coordinates
            nn.Sigmoid()  # Output in [0, 1] range
        )

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """
        Args:
            memory: Combined image and text features (B, mem_len, embed_dim)

        Returns:
            path: Predicted path coordinates (B, path_len, 2)
        """
        B = memory.shape[0]

        # Initialize path queries
        queries = self.path_queries.expand(B, -1, -1)

        # Add positional encoding
        positions = torch.arange(self.path_len, device=memory.device)
        pos_emb = self.pos_encoding(positions).unsqueeze(0).expand(B, -1, -1)
        queries = queries + pos_emb

        # Pass through decoder layers
        for layer in self.layers:
            queries = layer(queries, memory)

        # Project to coordinates
        path = self.coord_head(queries)  # (B, path_len, 2)

        return path


class NeuralNavigator(nn.Module):
    """
    Complete Neural Navigator model combining:
    - Vision encoder (CNN)
    - Text encoder (embeddings)
    - Feature fusion
    - Transformer decoder for path prediction
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 256,
        num_decoder_layers: int = 4,
        num_heads: int = 8,
        ff_dim: int = 1024,
        path_len: int = 10,
        dropout: float = 0.1
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.path_len = path_len

        # Encoders
        self.vision_encoder = VisionEncoder(embed_dim)
        self.text_encoder = TextEncoder(vocab_size, embed_dim)

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        # Path decoder
        self.decoder = PathDecoder(
            embed_dim=embed_dim,
            num_layers=num_decoder_layers,
            num_heads=num_heads,
            ff_dim=ff_dim,
            path_len=path_len,
            dropout=dropout
        )

    def forward(
        self,
        image: torch.Tensor,
        text_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            image: Map image (B, 3, 128, 128)
            text_tokens: Text token indices (B, max_text_len)

        Returns:
            path: Predicted path coordinates (B, path_len, 2) in [0, 1] range
        """
        # Encode vision
        vis_global, vis_spatial = self.vision_encoder(image)

        # Encode text
        text_global, text_tokens_feat = self.text_encoder(text_tokens)

        # Fuse global features
        fused_global = self.fusion(torch.cat([vis_global, text_global], dim=-1))

        # Create memory for decoder: [fused_global, spatial_vis, text_tokens]
        fused_global = fused_global.unsqueeze(1)  # (B, 1, embed_dim)
        memory = torch.cat([fused_global, vis_spatial, text_tokens_feat], dim=1)

        # Decode path
        path = self.decoder(memory)

        return path

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(vocab_size: int, **kwargs) -> NeuralNavigator:
    """Factory function to create the model."""
    return NeuralNavigator(vocab_size=vocab_size, **kwargs)


if __name__ == '__main__':
    # Test the model
    from data_loader import get_vocab_size

    vocab_size = get_vocab_size()
    model = create_model(vocab_size)

    print(f"Model created with {model.count_parameters():,} parameters")

    # Test forward pass
    batch_size = 4
    dummy_image = torch.randn(batch_size, 3, 128, 128)
    dummy_text = torch.randint(0, vocab_size, (batch_size, 10))

    output = model(dummy_image, dummy_text)
    print(f"Output shape: {output.shape}")  # Should be (4, 10, 2)
    print(f"Output range: [{output.min().item():.3f}, {output.max().item():.3f}]")
