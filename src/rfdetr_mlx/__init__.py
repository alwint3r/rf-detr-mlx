# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""RF-DETR MLX — native inference on Apple Silicon."""

from rfdetr_mlx.backbone import DinoV2Backbone, DinoV2BackboneConfig, create_dinov2_backbone
from rfdetr_mlx.variant_configs import VARIANT_CONFIGS, VariantConfig

__all__ = [
    "DinoV2Backbone",
    "DinoV2BackboneConfig",
    "VariantConfig",
    "VARIANT_CONFIGS",
    "create_dinov2_backbone",
]
