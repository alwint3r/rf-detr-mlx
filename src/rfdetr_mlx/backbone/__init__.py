# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""DINOv2 backbone with windowed self-attention for MLX.

Pure MLX implementation — no HuggingFace dependency.

Reference: ``rfdetr.models.backbone.dinov2.py`` and
``rfdetr.models.backbone.dinov2_with_windowed_attn.py`` (PyTorch implementation).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import mlx.core as mx
import mlx.nn as nn


# ---------------------------------------------------------------------------
# DINOv2 config
# ---------------------------------------------------------------------------


@dataclass
class DinoV2BackboneConfig:
    """Configuration for a DINOv2 small backbone with windowed attention.

    ``patches_per_side`` and ``image_size`` are mutually derived; only one needs
    to be specified. If both are ``None`` they are computed from ``resolution``
    and ``patch_size`` at construction time.
    """

    # Core architecture
    hidden_size: int = 384
    num_hidden_layers: int = 12
    num_attention_heads: int = 6
    mlp_ratio: float = 4.0
    layer_norm_eps: float = 1e-6
    layerscale_value: float = 1.0
    qkv_bias: bool = True
    hidden_act: str = "gelu"
    use_swiglu_ffn: bool = False
    attention_probs_dropout_prob: float = 0.0
    hidden_dropout_prob: float = 0.0
    drop_path_rate: float = 0.0

    # Patch / image
    patch_size: int = 14
    num_channels: int = 3
    num_register_tokens: int = 0
    positional_encoding_size: int = 37  # = resolution // patch_size (usually)
    resolution: int = 518  # = positional_encoding_size * patch_size

    # Windowed attention
    num_windows: int = 4
    window_block_indexes: list[int] = field(default_factory=list)
    out_feature_indexes: list[int] = field(default_factory=lambda: [3, 6, 9, 12])

    @property
    def image_size(self) -> int:
        return self.positional_encoding_size * self.patch_size

    @property
    def attn_head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def ff_hidden_mult(self) -> int:
        """Number of channels out of the first MLP projection."""
        return self.hidden_size * 4


# ---------------------------------------------------------------------------
# Patch embedding
# ---------------------------------------------------------------------------


class PatchEmbed(nn.Module):
    """Converts an image to a sequence of patch embeddings via Conv2d."""

    def __init__(self, cfg: DinoV2BackboneConfig):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Conv2d(
            in_channels=cfg.num_channels,
            out_channels=cfg.hidden_size,
            kernel_size=cfg.patch_size,
            stride=cfg.patch_size,
        )

    def __call__(self, pixel_values: mx.array) -> mx.array:
        # Input is already NHWC.
        # (B, H, W, C) -> (B, H/P, W/P, hidden) -> (B, seq, hidden)
        x = self.proj(pixel_values)
        x = mx.reshape(x, (x.shape[0], -1, self.cfg.hidden_size))
        return x


# ---------------------------------------------------------------------------
# Position embeddings
# ---------------------------------------------------------------------------


class WindowedEmbeddings(nn.Module):
    """CLS + register + patch + position embeddings with window partitioning."""

    def __init__(self, cfg: DinoV2BackboneConfig):
        super().__init__()
        self.cfg = cfg

        num_patches = cfg.positional_encoding_size**2
        self.cls_token = mx.zeros((1, 1, cfg.hidden_size))
        self.register_tokens = mx.zeros((1, cfg.num_register_tokens, cfg.hidden_size))
        self.patch_embed = PatchEmbed(cfg)
        self.pos_embed = mx.zeros((1, num_patches + 1, cfg.hidden_size))
        self.drop = nn.Dropout(cfg.hidden_dropout_prob)

    def interpolate_pos_encoding(
        self,
        embeddings: mx.array,
        height: int,
        width: int,
    ) -> mx.array:
        """Interpolate pre-trained position encodings to the current resolution."""
        num_patches = embeddings.shape[1] - 1
        num_positions = self.pos_embed.shape[1] - 1

        if num_patches == num_positions and height == width:
            return self.pos_embed

        h_patches = height // self.cfg.patch_size
        w_patches = width // self.cfg.patch_size
        dim = embeddings.shape[-1]
        sqrt_pos = int(math.sqrt(num_positions))

        class_pos = self.pos_embed[:, :1, :]  # (1, 1, dim)
        patch_pos = self.pos_embed[:, 1:, :]  # (1, N, dim)

        patch_pos = mx.reshape(patch_pos, (1, sqrt_pos, sqrt_pos, dim))
        patch_pos = mx.transpose(patch_pos, (0, 3, 1, 2))  # (1, dim, H, W)

        # Use nn.Upsample for bicubic-like resize.  MLX Upsample supports
        # "nearest", "linear", "cubic" — use "linear" as a bicubic approximation.
        patch_pos = nn.Upsample(scale_factor=1.0, mode="linear", align_corners=False)(patch_pos)
        # Build proper resize: use image.resize with explicit target shape
        patch_pos = _resize_image(patch_pos, (h_patches, w_patches))

        patch_pos = mx.transpose(patch_pos, (0, 2, 3, 1))  # (1, H, W, dim)
        patch_pos = mx.reshape(patch_pos, (1, -1, dim))

        return mx.concatenate([class_pos, patch_pos], axis=1)

    def __call__(
        self,
        pixel_values: mx.array,
        bool_masked_pos: mx.array | None = None,
    ) -> mx.array:
        # Convert from NCHW to NHWC for MLX conv
        pixel_values = mx.transpose(pixel_values, (0, 2, 3, 1))
        batch, height, width, _ = pixel_values.shape

        divisor = self.cfg.patch_size * self.cfg.num_windows
        if height % divisor != 0 or width % divisor != 0:
            raise ValueError(
                f"Input (H={height}, W={width}) must be divisible by "
                f"patch_size * num_windows = {divisor}"
            )

        # Patchify: (B, C, H, W) → (B, seq, hidden)
        embeddings = self.patch_embed(pixel_values)

        if bool_masked_pos is not None:
            # Replace masked positions with zero (mask token)
            mask = mx.expand_dims(bool_masked_pos, -1)
            embeddings = mx.where(mask, mx.zeros_like(embeddings), embeddings)

        # Prepend CLS token
        cls_tokens = mx.repeat(self.cls_token, batch, axis=0)
        embeddings = mx.concatenate([cls_tokens, embeddings], axis=1)

        # Add position encoding
        pos = self.interpolate_pos_encoding(embeddings, height, width)
        embeddings = embeddings + pos

        # Window partitioning
        if self.cfg.num_windows > 1:
            h_patches = height // self.cfg.patch_size
            w_patches = width // self.cfg.patch_size
            nw = self.cfg.num_windows

            cls_part = embeddings[:, :1, :]
            patch_part = embeddings[:, 1:, :]

            # Reshape patches to (B, H, W, C)
            patch_part = mx.reshape(patch_part, (batch, h_patches, w_patches, self.cfg.hidden_size))

            # Window partition: (B, H, W, C) → (B*nw², H_window, W_window, C)
            #   1. Split H into nw chunks of size H//nw: (B, nw, H//nw, W, C)
            #   2. Split W into nw chunks: (B, nw, H//nw, nw, W//nw, C)
            #   3. Transpose and merge batch + window dims
            hpw = h_patches // nw
            wpw = w_patches // nw
            nw2 = nw * nw

            patch_part = mx.reshape(patch_part, (batch, nw, hpw, nw, wpw, self.cfg.hidden_size))
            patch_part = mx.transpose(patch_part, (0, 1, 3, 2, 4, 5))  # (B, nw, nw, hpw, wpw, C)
            patch_part = mx.reshape(patch_part, (batch * nw2, hpw * wpw, self.cfg.hidden_size))

            # Replicate CLS per window: (B, 1, C) → (B*nw², 1, C)
            cls_part = mx.repeat(cls_part, nw2, axis=0)
            embeddings = mx.concatenate([cls_part, patch_part], axis=1)

        # Prepend register tokens
        if self.cfg.num_register_tokens > 0:
            reg_tokens = mx.repeat(self.register_tokens, embeddings.shape[0], axis=0)
            embeddings = mx.concatenate([embeddings[:, :1, :], reg_tokens, embeddings[:, 1:, :]], axis=1)

        embeddings = self.drop(embeddings)
        return embeddings


def _resize_image(x: mx.array, target_size: tuple[int, int]) -> mx.array:
    """Resize a (B, C, H, W) tensor to *target_size* = (H_out, W_out) via
    bilinear interpolation.

    Uses ``mx.image.resize`` when available (mlx >= 0.21), otherwise falls back
    to a simple nearest-neighbor for prototyping.
    """
    # Prefer MLX's built-in. Older mlx versions lack mx.image.
    try:
        import mlx.image  # type: ignore[import-not-found]

        return mlx.image.resize(x, target_size, method="linear")
    except (ImportError, AttributeError):
        pass
    # Fallback: nearest neighbor via grid sampling
    return _fallback_resize(x, target_size)


def _fallback_resize(x: mx.array, target_size: tuple[int, int]) -> mx.array:
    """Lazy fallback: resize via simple repeating / averaging."""
    # This path should rarely be taken (mlx>=0.21 is assumed for Phase 1+)
    out_h, out_w = target_size
    _, _, in_h, in_w = x.shape
    # Simple nearest upsample
    scale_h = out_h / in_h
    scale_w = out_w / in_w
    xx = mx.arange(out_w, dtype=mx.float32) / scale_w
    yy = mx.arange(out_h, dtype=mx.float32) / scale_h
    gx, gy = mx.meshgrid(xx, yy, indexing="xy")
    ix = mx.clip(gx.astype(mx.int32), 0, in_w - 1)
    iy = mx.clip(gy.astype(mx.int32), 0, in_h - 1)
    # Gather: x[:, :, iy, ix]
    indices = iy * in_w + ix  # (H_out, W_out)
    x_flat = mx.reshape(x, (x.shape[0], x.shape[1], -1))  # (B, C, H*W)
    indices_flat = mx.reshape(indices, (-1,))  # (H_out * W_out,)
    gathered = mx.take(x_flat, indices_flat, axis=-1)  # (B, C, H_out*W_out)
    return mx.reshape(gathered, (x.shape[0], x.shape[1], out_h, out_w))


# ---------------------------------------------------------------------------
# Self-attention
# ---------------------------------------------------------------------------


class SelfAttention(nn.Module):
    """Multi-head self-attention using ``mx.fast.scaled_dot_product_attention``."""

    def __init__(self, cfg: DinoV2BackboneConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.attn_head_dim
        self.all_head_size = self.num_heads * self.head_dim

        self.query = nn.Linear(cfg.hidden_size, self.all_head_size, bias=cfg.qkv_bias)
        self.key = nn.Linear(cfg.hidden_size, self.all_head_size, bias=cfg.qkv_bias)
        self.value = nn.Linear(cfg.hidden_size, self.all_head_size, bias=cfg.qkv_bias)
        self.drop = nn.Dropout(cfg.attention_probs_dropout_prob)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        batch, seq_len, _ = hidden_states.shape

        # Q, K, V projections: (B, seq, all_head_size)
        q = self.query(hidden_states)
        k = self.key(hidden_states)
        v = self.value(hidden_states)

        # Reshape to (B, num_heads, seq, head_dim)
        q = mx.reshape(q, (batch, seq_len, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = mx.reshape(k, (batch, seq_len, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = mx.reshape(v, (batch, seq_len, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)

        scale = 1.0 / math.sqrt(self.head_dim)
        context = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)

        # Merge heads: (B, num_heads, seq, head_dim) → (B, seq, all_head_size)
        context = context.transpose(0, 2, 1, 3)
        context = mx.reshape(context, (batch, seq_len, self.all_head_size))
        return context


class AttentionBlock(nn.Module):
    """Self-attention with output projection."""

    def __init__(self, cfg: DinoV2BackboneConfig):
        super().__init__()
        self.attention = SelfAttention(cfg)
        self.output = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.drop = nn.Dropout(cfg.hidden_dropout_prob)

    def __call__(self, hidden_states: mx.array) -> mx.array:
        attn_out = self.attention(hidden_states)
        return self.drop(self.output(attn_out))


# ---------------------------------------------------------------------------
# FFN
# ---------------------------------------------------------------------------


class MLP(nn.Module):
    """Standard 2-layer MLP with GELU activation."""

    def __init__(self, cfg: DinoV2BackboneConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.ff_hidden_mult)
        self.fc2 = nn.Linear(cfg.ff_hidden_mult, cfg.hidden_size)
        self.act = nn.GELU()

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.act(self.fc1(x)))


# ---------------------------------------------------------------------------
# Layer scale
# ---------------------------------------------------------------------------


class LayerScale(nn.Module):
    """Element-wise scale applied to residual branch output."""

    def __init__(self, cfg: DinoV2BackboneConfig):
        super().__init__()
        self.scale = mx.ones((cfg.hidden_size,)) * cfg.layerscale_value

    def __call__(self, x: mx.array) -> mx.array:
        return x * self.scale


# ---------------------------------------------------------------------------
# Transformer block
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """A single DINOv2 transformer block with windowed/non-windowed routing.

    Architecture (pre-norm):
        LayerNorm → Self-Attention → LayerScale → residual +
        LayerNorm → FFN → LayerScale → residual
    """

    def __init__(
        self,
        cfg: DinoV2BackboneConfig,
        layer_idx: int,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.attn = AttentionBlock(cfg)
        self.ls1 = LayerScale(cfg)

        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = MLP(cfg)
        self.ls2 = LayerScale(cfg)

        self.num_windows = cfg.num_windows
        self.is_windowed = layer_idx in cfg.window_block_indexes

    def __call__(self, hidden_states: mx.array) -> mx.array:
        # If this is a non-windowed block and windows are active, undo windowing
        if not self.is_windowed and self.num_windows > 1:
            batched_windows, tokens_per_window, channels = hidden_states.shape
            nw2 = self.num_windows**2
            hidden_states = mx.reshape(
                hidden_states,
                (batched_windows // nw2, nw2 * tokens_per_window, channels),
            )

        # Self-attention with pre-norm
        shortcut = hidden_states
        hidden_states = self.ls1(self.attn(self.norm1(hidden_states))) + shortcut

        # FFN with pre-norm
        shortcut = hidden_states
        hidden_states = self.ls2(self.mlp(self.norm2(hidden_states))) + shortcut

        # Restore windowing if this was a non-windowed block
        if not self.is_windowed and self.num_windows > 1:
            batched_windows = hidden_states.shape[0] * self.num_windows**2
            hidden_states = mx.reshape(
                hidden_states,
                (batched_windows, tokens_per_window, channels),
            )

        return hidden_states


# ---------------------------------------------------------------------------
# Encoder (stack of transformer blocks)
# ---------------------------------------------------------------------------


class DinoV2Encoder(nn.Module):
    """Stack of ``TransformerBlock`` layers with per-index feature collection."""

    def __init__(self, cfg: DinoV2BackboneConfig):
        super().__init__()
        self.cfg = cfg
        self.layers = [
            TransformerBlock(cfg, layer_idx=i) for i in range(cfg.num_hidden_layers)
        ]
        self.out_indices = cfg.out_feature_indexes

    def __call__(self, hidden_states: mx.array) -> list[mx.array]:
        """Forward pass returning per-level feature maps.

        Args:
            hidden_states: Embedded token sequence (B, seq, hidden).

        Returns:
            List of hidden states at each ``out_feature_indexes`` position.
        """
        features: list[mx.array] = []
        for i, layer in enumerate(self.layers):
            hidden_states = layer(hidden_states)
            if (i + 1) in self.out_indices:
                features.append(hidden_states)
            if (i + 1) == max(self.out_indices):
                break
        return features


# ---------------------------------------------------------------------------
# Backbone wrapper
# ---------------------------------------------------------------------------


class DinoV2Backbone(nn.Module):
    """Complete DINOv2 backbone: embeddings + encoder → spatial feature maps.

    This is the top-level module used by the LWDETR model.
    Equivalent to ``Backbone(encoder=DinoV2(...), projector=MultiScaleProjector(...))``
    in the PyTorch codebase, but the projector is applied separately in the full model.
    """

    def __init__(self, cfg: DinoV2BackboneConfig):
        super().__init__()
        if not cfg.window_block_indexes:
            # Non-windowed blocks = layers NOT in out_feature_indexes
            cfg.window_block_indexes = [
                i for i in range(cfg.num_hidden_layers) if (i + 1) not in cfg.out_feature_indexes
            ]
        self.cfg = cfg
        self.embeddings = WindowedEmbeddings(cfg)
        self.encoder = DinoV2Encoder(cfg)
        self.ln = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def __call__(self, pixel_values: mx.array) -> list[mx.array]:
        """Forward pass.

        Args:
            pixel_values: RGB image tensor (B, C, H, W) in NCHW format.
                H, W must be divisible by ``patch_size * num_windows``.

        Returns:
            List of spatial feature maps at each ``out_feature_indexes``,
            each of shape (B, hidden_size, H_feat, W_feat) in NCHW format.
        """
        batch, _, height, width = pixel_values.shape

        # Embed + window
        x = self.embeddings(pixel_values)

        # Encoder forward
        hidden_list = self.encoder(x)

        # Convert each hidden state back to spatial (B, C, H, W)
        feats: list[mx.array] = []
        for hidden in hidden_list:
            features = self._to_spatial(
                self.ln(hidden),
                batch=batch,
                height=height,
                width=width,
            )
            feats.append(features)
        return feats

    def _to_spatial(
        self,
        hidden: mx.array,
        *,
        batch: int,
        height: int,
        width: int,
    ) -> mx.array:
        """Convert a windowed/non-windowed token sequence to a (B, C, H, W) feature map.

        Steps:
        1. Strip CLS token and register tokens
        2. Undo windowing if ``num_windows > 1``
        3. Reshape patches to 2D spatial grid
        """
        # Strip CLS (1) + register tokens
        strip = 1 + self.cfg.num_register_tokens
        patch_tokens = hidden[:, strip:, :]

        hp = height // self.cfg.patch_size
        wp = width // self.cfg.patch_size

        if self.cfg.num_windows > 1:
            nw = self.cfg.num_windows
            nw2 = nw * nw
            hpw = hp // nw
            wpw = wp // nw
            batch_windows, seq_per_window, channels = patch_tokens.shape
            assert seq_per_window == hpw * wpw
            orig_batch = batch_windows // nw2

            # (B_w * nw², hpw * wpw, C) → (B_w, nw, nw, hpw, wpw, C)
            patch_tokens = mx.reshape(
                patch_tokens,
                (orig_batch, nw, nw, hpw, wpw, channels),
            )
            # → (B_w, hpw, nw, wpw, nw, C) → (B_w, hp, wp, C) implicitly after transpose+reshape
            patch_tokens = patch_tokens.transpose(0, 1, 3, 2, 4, 5)  # (B, nw, hpw, nw, wpw, C)
            patch_tokens = mx.reshape(patch_tokens, (orig_batch, hp, wp, channels))
        else:
            channels = patch_tokens.shape[-1]
            patch_tokens = mx.reshape(patch_tokens, (batch, hp, wp, channels))

        # (B, H, W, C) → (B, C, H, W) for NCHW output
        patch_tokens = mx.transpose(patch_tokens, (0, 3, 1, 2))
        return patch_tokens


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_dinov2_backbone(
    resolution: int = 560,
    patch_size: int = 14,
    num_windows: int = 4,
    out_feature_indexes: tuple[int, ...] = (2, 5, 8, 11),
    positional_encoding_size: int = 37,
) -> DinoV2Backbone:
    """Create a DINOv2-Small backbone for an RF-DETR variant.

    Args:
        resolution: Input image resolution (square).
        patch_size: ViT patch size (12, 14, or 16).
        num_windows: Number of window partitions per side.
        out_feature_indexes: 1-based indices of blocks whose output features
            are returned (e.g. ``(3, 6, 9, 12)`` for standard RF-DETR).
        positional_encoding_size: Size of the PE grid (resolution // patch_size).

    Returns:
        Initialized backbone with random weights.
    """
    window_block_indexes = [
        i for i in range(12) if (i + 1) not in out_feature_indexes
    ]
    cfg = DinoV2BackboneConfig(
        positional_encoding_size=positional_encoding_size,
        resolution=resolution,
        patch_size=patch_size,
        num_windows=num_windows,
        out_feature_indexes=list(out_feature_indexes),
        window_block_indexes=window_block_indexes,
    )
    return DinoV2Backbone(cfg)
