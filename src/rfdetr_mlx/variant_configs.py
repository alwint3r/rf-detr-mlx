# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Model variant configuration for rfdetr_mlx.

Mirrors the architecture knobs from ``rfdetr.config.ModelConfig`` subclasses.
One immutable config per variant, plus a registry mapping variant name → config.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class VariantConfig:
    """Immutable architecture configuration for one RF-DETR variant.

    All fields match the semantic of the corresponding ``rfdetr.config.ModelConfig``
    fields.  Fields relevant only to training are omitted.
    """

    # -------- model identity ----------
    variant_name: str
    """Human-readable variant label (e.g. ``"rf-detr-nano"``)."""

    # -------- backbone ----------
    encoder: str
    """DINOv2 encoder spec (e.g. ``"dinov2_windowed_small"``)."""

    patch_size: int
    """Backbone patch size (12, 14, or 16)."""

    num_windows: int
    """Number of window partitions for windowed self-attention."""

    out_feature_indexes: tuple[int, ...]
    """Indices of transformer blocks whose outputs feed the multi-scale projector."""

    encoder_width: int
    """Hidden dimension of the DINOv2 backbone (192/384/768/1024)."""

    num_registers: int
    """Number of register tokens (0 or 4)."""

    # -------- projector ----------
    projector_scale: tuple[str, ...]
    """Feature pyramid levels (e.g. ``("P4",)`` or ``("P3", "P5")``)."""

    hidden_dim: int
    """Output channel count of the multi-scale projector (256 or 384)."""

    num_feature_levels: int
    """Number of feature pyramid levels (= ``len(projector_scale)``)."""

    # -------- transformer decoder ----------
    dec_layers: int
    """Number of decoder layers (2–6)."""

    sa_nheads: int
    """Number of self-attention heads."""

    ca_nheads: int
    """Number of cross-attention heads."""

    dec_n_points: int
    """Number of sampling points per MSDeformAttn head per level."""

    num_queries: int
    """Number of object queries (100, 200, or 300)."""

    num_select: int
    """Number of top-k predictions returned by ``PostProcess``."""

    two_stage: bool
    """Whether the model uses a two-stage encoder pipeline."""

    bbox_reparam: bool
    """Whether bounding boxes use a reparameterisation (cxcy + wh delta)."""

    lite_refpoint_refine: bool
    """Whether only the initial reference points are fed through ``ref_point_head``."""

    layer_norm: bool
    """Whether projector / decoder use LayerNorm."""

    rms_norm: bool
    """Whether projector / decoder use RMSNorm instead of LayerNorm."""

    # -------- input / output ----------
    resolution: int
    """Input image resolution (square side length in pixels)."""

    positional_encoding_size: int
    """Backbone positional encoding size (= ``resolution // patch_size`` for most)."""

    num_classes: int
    """Number of object classes **excluding background** (i.e. max_class_id)."""

    num_channels: int
    """Number of input image channels (3 for RGB)."""

    segmentation_head: bool
    """Whether the model includes a mask head."""

    mask_downsample_ratio: int
    """Downsample ratio for the segmentation mask head."""

    # -------- pretrained weights ----------
    pretrain_weights: str | None
    """Filename of the public pretrained checkpoint (e.g. ``"rf-detr-nano.pth"``)."""

    # -------- class-level registry ----------
    _REGISTRY: ClassVar[dict[str, VariantConfig]] = {}
    """Registry of all known variant configs, keyed by ``variant_name``."""

    def __post_init__(self) -> None:
        VariantConfig._REGISTRY[self.variant_name] = self  # type: ignore[misc]

    @classmethod
    def get(cls, name: str) -> VariantConfig:
        """Look up a variant config by name.

        Args:
            name: Variant name (e.g. ``"rf-detr-nano"``).

        Returns:
            The matching ``VariantConfig``.

        Raises:
            KeyError: If the variant name is not registered.
        """
        if name not in cls._REGISTRY:
            available = ", ".join(sorted(cls._REGISTRY))
            raise KeyError(
                f"Unknown variant {name!r}. Available variants: {available}."
            )
        return cls._REGISTRY[name]


# ---------------------------------------------------------------------------
# Detection variants
# ---------------------------------------------------------------------------

VARIANT_NANO = VariantConfig(
    variant_name="rf-detr-nano",
    encoder="dinov2_windowed_small",
    patch_size=16,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=2,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=300,
    num_select=300,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=384,
    positional_encoding_size=24,
    num_classes=90,
    num_channels=3,
    segmentation_head=False,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-nano.pth",
)

VARIANT_SMALL = VariantConfig(
    variant_name="rf-detr-small",
    encoder="dinov2_windowed_small",
    patch_size=16,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=3,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=300,
    num_select=300,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=512,
    positional_encoding_size=32,
    num_classes=90,
    num_channels=3,
    segmentation_head=False,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-small.pth",
)

VARIANT_MEDIUM = VariantConfig(
    variant_name="rf-detr-medium",
    encoder="dinov2_windowed_small",
    patch_size=16,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=4,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=300,
    num_select=300,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=576,
    positional_encoding_size=36,
    num_classes=90,
    num_channels=3,
    segmentation_head=False,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-medium.pth",
)

VARIANT_LARGE = VariantConfig(
    variant_name="rf-detr-large",
    encoder="dinov2_windowed_small",
    patch_size=16,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=4,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=300,
    num_select=300,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=704,
    positional_encoding_size=44,
    num_classes=90,
    num_channels=3,
    segmentation_head=False,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-large-2026.pth",
)

VARIANT_BASE = VariantConfig(
    variant_name="rf-detr-base",
    encoder="dinov2_windowed_small",
    patch_size=14,
    num_windows=4,
    out_feature_indexes=(2, 5, 8, 11),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=3,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=300,
    num_select=300,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=560,
    positional_encoding_size=37,
    num_classes=90,
    num_channels=3,
    segmentation_head=False,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-base.pth",
)

# ---------------------------------------------------------------------------
# Segmentation variants
# ---------------------------------------------------------------------------

VARIANT_SEG_NANO = VariantConfig(
    variant_name="rf-detr-seg-nano",
    encoder="dinov2_windowed_small",
    patch_size=12,
    num_windows=1,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=4,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=100,
    num_select=100,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=312,
    positional_encoding_size=26,
    num_classes=90,
    num_channels=3,
    segmentation_head=True,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-seg-nano.pt",
)

VARIANT_SEG_SMALL = VariantConfig(
    variant_name="rf-detr-seg-small",
    encoder="dinov2_windowed_small",
    patch_size=12,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=4,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=100,
    num_select=100,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=384,
    positional_encoding_size=32,
    num_classes=90,
    num_channels=3,
    segmentation_head=True,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-seg-small.pt",
)

VARIANT_SEG_MEDIUM = VariantConfig(
    variant_name="rf-detr-seg-medium",
    encoder="dinov2_windowed_small",
    patch_size=12,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=5,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=200,
    num_select=200,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=432,
    positional_encoding_size=36,
    num_classes=90,
    num_channels=3,
    segmentation_head=True,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-seg-medium.pt",
)

VARIANT_SEG_LARGE = VariantConfig(
    variant_name="rf-detr-seg-large",
    encoder="dinov2_windowed_small",
    patch_size=12,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=5,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=200,
    num_select=200,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=504,
    positional_encoding_size=42,
    num_classes=90,
    num_channels=3,
    segmentation_head=True,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-seg-large.pt",
)

VARIANT_SEG_XLARGE = VariantConfig(
    variant_name="rf-detr-seg-xlarge",
    encoder="dinov2_windowed_small",
    patch_size=12,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=6,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=300,
    num_select=300,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=624,
    positional_encoding_size=52,
    num_classes=90,
    num_channels=3,
    segmentation_head=True,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-seg-xlarge.pt",
)

VARIANT_SEG_2XLARGE = VariantConfig(
    variant_name="rf-detr-seg-2xlarge",
    encoder="dinov2_windowed_small",
    patch_size=12,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=6,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=300,
    num_select=300,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=768,
    positional_encoding_size=64,
    num_classes=90,
    num_channels=3,
    segmentation_head=True,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-seg-xxlarge.pt",
)

VARIANT_SEG_PREVIEW = VariantConfig(
    variant_name="rf-detr-seg-preview",
    encoder="dinov2_windowed_small",
    patch_size=12,
    num_windows=2,
    out_feature_indexes=(3, 6, 9, 12),
    encoder_width=384,
    num_registers=4,
    projector_scale=("P4",),
    hidden_dim=256,
    num_feature_levels=1,
    dec_layers=4,
    sa_nheads=8,
    ca_nheads=16,
    dec_n_points=2,
    num_queries=200,
    num_select=200,
    two_stage=True,
    bbox_reparam=True,
    lite_refpoint_refine=True,
    layer_norm=True,
    rms_norm=False,
    resolution=432,
    positional_encoding_size=36,
    num_classes=90,
    num_channels=3,
    segmentation_head=True,
    mask_downsample_ratio=4,
    pretrain_weights="rf-detr-seg-preview.pt",
)


# ---------------------------------------------------------------------------
# Exported registry
# ---------------------------------------------------------------------------

VARIANT_CONFIGS: dict[str, VariantConfig] = VariantConfig._REGISTRY
"""All registered variant configs, keyed by ``variant_name``."""
