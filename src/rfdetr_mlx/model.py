# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Full RF-DETR model for MLX: backbone + transformer + heads."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from rfdetr_mlx.backbone import DinoV2Backbone, DinoV2BackboneConfig, create_dinov2_backbone
from rfdetr_mlx.backbone.projector import MultiScaleProjector
from rfdetr_mlx.transformer.decoder import Transformer
from rfdetr_mlx.utils.box_ops import box_cxcywh_to_xyxy
from rfdetr_mlx.utils.position_encoding import gen_sineembed_for_position
from rfdetr_mlx.variant_configs import VariantConfig


# ---------------------------------------------------------------------------
# Detection heads
# ---------------------------------------------------------------------------


class BBoxMLP(nn.Module):
    """3-layer MLP for bounding box regression: d_model → 4 (cxcywh)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)
        self.fc3 = nn.Linear(d_model, 4)

    def __call__(self, x: mx.array) -> mx.array:
        x = mx.maximum(self.fc1(x), 0.0)
        x = mx.maximum(self.fc2(x), 0.0)
        return self.fc3(x)


class DetectionHead(nn.Module):
    """Classification + bounding box regression heads."""

    def __init__(self, d_model: int, num_classes: int):
        super().__init__()
        self.class_embed = nn.Linear(d_model, num_classes)
        self.bbox_embed = BBoxMLP(d_model)

    def __call__(self, hs: mx.array) -> tuple[mx.array, mx.array]:
        """Project decoder hidden states.

        Args:
            hs: ``(num_layers, B, Nq, d_model)``.

        Returns:
            ``(outputs_class, outputs_coord)`` where:
            - ``outputs_class``: ``(num_layers, B, Nq, num_classes)``
            - ``outputs_coord``: ``(num_layers, B, Nq, 4)`` in ``[0, 1]``.
        """
        return self.class_embed(hs), self.bbox_embed(hs).sigmoid()


# ---------------------------------------------------------------------------
# Position encoding for multi-scale features
# ---------------------------------------------------------------------------


class PositionEmbeddingSine(nn.Module):
    """Sinusoidal position embedding for 2D feature maps.

    Matches ``rfdetr.models.position_encoding.PositionEmbeddingSine``.
    """

    def __init__(
        self,
        num_pos_feats: int = 128,
        temperature: float = 10000.0,
        normalize: bool = True,
        scale: float | None = None,
    ):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        self.scale = scale if scale is not None else 2 * mx.pi

    def __call__(self, mask: mx.array) -> mx.array:
        """Generate position encoding from a boolean mask.

        Args:
            mask: ``(B, H, W)`` bool tensor (True = valid, False = padding).

        Returns:
            ``(H, W, B, 2 * num_pos_feats)``.
        """
        not_mask = (~mask).astype(mx.float32)
        y_embed = mx.cumsum(not_mask, axis=1)
        x_embed = mx.cumsum(not_mask, axis=2)

        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = mx.arange(self.num_pos_feats, dtype=mx.float32)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[..., None] / dim_t
        pos_y = y_embed[..., None] / dim_t

        # Interleave sin(evens) and cos(odds)
        pos_x_sin = mx.sin(pos_x[..., 0::2])
        pos_x_cos = mx.cos(pos_x[..., 1::2])
        pos_x_stacked = mx.stack([pos_x_sin, pos_x_cos], axis=-1)
        pos_x = mx.reshape(pos_x_stacked, (*pos_x_stacked.shape[:-2], -1))

        pos_y_sin = mx.sin(pos_y[..., 0::2])
        pos_y_cos = mx.cos(pos_y[..., 1::2])
        pos_y_stacked = mx.stack([pos_y_sin, pos_y_cos], axis=-1)
        pos_y = mx.reshape(pos_y_stacked, (*pos_y_stacked.shape[:-2], -1))

        # (B, H, W, C) → (H, W, B, C)
        pos = mx.concatenate([pos_y, pos_x], axis=-1)
        return mx.transpose(pos, (1, 2, 0, 3))


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------


class PostProcess:
    """Convert raw model outputs to detection results.

    Matches ``rfdetr.models.postprocess.PostProcess``.
    """

    def __init__(self, num_select: int = 300):
        self.num_select = num_select

    def __call__(
        self,
        outputs: dict[str, mx.array],
        target_sizes: mx.array,
    ) -> list[dict[str, mx.array]]:
        """Post-process model outputs.

        Args:
            outputs: Dict with ``pred_logits`` and ``pred_boxes``.
            target_sizes: ``(B, 2)`` with ``[height, width]`` per image.

        Returns:
            List of dicts with ``scores``, ``labels``, ``boxes``.
        """
        out_logits = outputs["pred_logits"]
        out_bbox = outputs["pred_boxes"]

        prob = mx.sigmoid(out_logits)
        flat_prob = mx.reshape(prob, (out_logits.shape[0], -1))

        # mx.topk returns values only — use argsort for indices
        B, total = flat_prob.shape
        topk_idx = mx.argsort(flat_prob, axis=-1)[:, -self.num_select:]  # (B, K)
        # Sort descending for scores
        topk_idx = topk_idx[:, ::-1]
        scores = mx.take_along_axis(flat_prob, topk_idx, axis=-1)

        num_classes = out_logits.shape[-1]
        topk_boxes = topk_idx // num_classes
        labels = topk_idx % num_classes

        boxes = box_cxcywh_to_xyxy(out_bbox)
        B = boxes.shape[0]

        # Gather boxes per-image
        gathered_boxes = []
        for i in range(B):
            bi = mx.repeat(mx.expand_dims(topk_boxes[i], -1), 4, axis=-1)  # (K, 4)
            gathered = mx.take_along_axis(boxes[i], bi, axis=0)  # (K, 4)
            gathered_boxes.append(gathered)
        boxes = mx.stack(gathered_boxes, axis=0)  # (B, K, 4)

        # Scale to absolute coordinates
        img_h = target_sizes[:, 0:1]
        img_w = target_sizes[:, 1:2]
        scale_fct = mx.concatenate([img_w, img_h, img_w, img_h], axis=-1)
        boxes = boxes * mx.expand_dims(scale_fct, 1)

        results: list[dict[str, mx.array]] = []
        for i in range(B):
            results.append({
                "scores": scores[i],
                "labels": labels[i],
                "boxes": boxes[i],
            })
        return results


# ---------------------------------------------------------------------------
# RF-DETR Model
# ---------------------------------------------------------------------------


class RFDETRModel(nn.Module):
    """Complete RF-DETR model: backbone → transformer → detection heads.

    Accepts a ``VariantConfig`` and builds the full architecture for inference.
    """

    def __init__(self, config: VariantConfig):
        super().__init__()
        self.config = config
        d_model = config.hidden_dim
        num_classes = config.num_classes + 1  # +1 for background/no-object

        # Backbone
        self.backbone = create_dinov2_backbone(
            resolution=config.resolution,
            patch_size=config.patch_size,
            num_windows=config.num_windows,
            out_feature_indexes=config.out_feature_indexes,
            positional_encoding_size=config.positional_encoding_size,
        )

        # Projector: projects backbone features (384 each) → d_model (256)
        backbone_cfg = self.backbone.cfg
        in_channels = [backbone_cfg.hidden_size] * len(backbone_cfg.out_feature_indexes)
        self.projector = MultiScaleProjector(
            in_channels=in_channels,
            out_channels=d_model,
            scale_factors=[1.0],
            num_blocks=3,
            layer_norm=config.layer_norm,
        )

        # Position encoding for multi-scale features
        pe_dim = d_model // 2
        self.pos_encoder = PositionEmbeddingSine(pe_dim, normalize=True)

        # Transformer
        n_feat = config.num_feature_levels
        self.transformer = Transformer(
            d_model=d_model,
            sa_nhead=config.sa_nheads,
            ca_nhead=config.ca_nheads,
            num_queries=config.num_queries,
            num_decoder_layers=config.dec_layers,
            dim_feedforward=d_model * 4,
            dropout=0.0,
            group_detr=1,  # inference path
            two_stage=config.two_stage,
            num_feature_levels=n_feat,
            dec_n_points=config.dec_n_points,
            lite_refpoint_refine=config.lite_refpoint_refine,
            decoder_norm_type="LN",
            bbox_reparam=config.bbox_reparam,
        )

        # Detection head
        self.det_head = DetectionHead(d_model, num_classes)

        # Two-stage encoder heads (separate modules like PT LWDETR)
        if config.two_stage:
            self.transformer.enc_out_class_embed = nn.Linear(d_model, num_classes)
            self.transformer.enc_out_bbox_embed = BBoxMLP(d_model)

        # Learned query embeddings
        self.refpoint_embed = mx.zeros((config.num_queries, 4))
        self.query_feat = mx.random.normal(shape=(config.num_queries, d_model))

        # Post-process
        self.num_select = config.num_select

        # Normalisation stats
        self.means = mx.array([0.485, 0.456, 0.406])
        self.stds = mx.array([0.229, 0.224, 0.225])

    def __call__(self, images: mx.array) -> dict[str, mx.array]:
        """Run inference.

        Args:
            images: ``(B, 3, H, W)`` NCHW tensor, pixel values in ``[0, 1]``.

        Returns:
            Dict with ``pred_logits`` (B, Nq, num_classes) and
            ``pred_boxes`` (B, Nq, 4) in ``[0, 1]`` normalised ``[cx, cy, w, h]``.
        """
        # Normalize
        x = (images - mx.reshape(self.means, (1, 3, 1, 1))) / mx.reshape(self.stds, (1, 3, 1, 1))

        # Backbone: list of (B, C, H, W) feature maps
        feats = self.backbone(x)

        # Project and fuse: concatenate multi-scale features, project to d_model
        feats = self.projector(feats)

        # Position encoding for each level
        B, C, H, W = feats[0].shape
        all_ones_mask = mx.zeros((B, H, W), dtype=mx.bool_)  # no padding

        pos_embeds: list[mx.array] = []
        for feat in feats:
            _, _, fh, fw = feat.shape
            mask = mx.zeros((B, fh, fw), dtype=mx.bool_)
            pos_embeds.append(self.pos_encoder(mask))

        # Transformer
        hs, refs, mem_ts, boxes_ts = self.transformer(
            feats, None, pos_embeds, self.refpoint_embed, self.query_feat,
        )

        # Detection head on last layer output
        if hs is not None:
            outputs_class = self.det_head.class_embed(hs)
            outputs_coord = self._decode_boxes(hs, refs)

            return {
                "pred_logits": outputs_class[-1],
                "pred_boxes": outputs_coord[-1],
            }

        # No-decoder case (two-stage only)
        assert self.transformer.two_stage
        return {
            "pred_logits": self.det_head.class_embed(mem_ts),
            "pred_boxes": mx.sigmoid(boxes_ts),
        }

    def _decode_boxes(
        self,
        hs: mx.array,
        refs: mx.array | None,
    ) -> mx.array:
        """Apply box regression head and refpoint decoding.

        Args:
            hs: ``(num_layers, B, Nq, d_model)``.
            refs: Reference points (ignored when bbox_reparam=True because
                  iterative refinement is already done inside the decoder).

        Returns:
            ``(num_layers, B, Nq, 4)`` in ``[cx, cy, w, h]`` normalised to ``[0, 1]``.
        """
        if self.config.bbox_reparam:
            deltas = self.det_head.bbox_embed(hs)
            # refs is the final reference points from decoder
            # Apply delta: cx = delta[:2] * refs[2:] + refs[:2]; wh = exp(delta[2:]) * refs[2:]
            new_cxcy = deltas[..., :2] * refs[..., 2:] + refs[..., :2]
            new_wh = mx.exp(deltas[..., 2:]) * refs[..., 2:]
            return mx.concatenate([new_cxcy, new_wh], axis=-1)
        else:
            return mx.sigmoid(self.det_head.bbox_embed(hs) + refs)

    def predict(
        self,
        images: mx.array,
        target_sizes: mx.array | None = None,
    ) -> list[dict[str, Any]]:
        """Run inference and return post-processed detections.

        Args:
            images: ``(B, 3, H, W)`` NCHW tensor, pixel values in ``[0, 1]``.
            target_sizes: ``(B, 2)`` with ``[height, width]`` per image.
                Defaults to image size.

        Returns:
            List of dicts with ``scores``, ``labels``, ``boxes``.
        """
        outputs = self(images)
        if target_sizes is None:
            _, _, h, w = images.shape
            target_sizes = mx.array([[h, w]] * images.shape[0], dtype=mx.float32)

        post = PostProcess(self.num_select)
        return post(outputs, target_sizes)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_model(variant_name: str) -> RFDETRModel:
    """Create an RF-DETR model from a variant name.

    Args:
        variant_name: e.g. ``"rf-detr-nano"``.

    Returns:
        An ``RFDETRModel`` with random weights.
    """
    cfg = VariantConfig.get(variant_name)
    return RFDETRModel(cfg)
