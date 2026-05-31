# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Transformer decoder with iterative refinement for RF-DETR.

Reference: ``rfdetr.models.transformer`` (PyTorch implementation).
"""

from __future__ import annotations

from typing import Sequence

import mlx.core as mx
import mlx.nn as nn

from rfdetr_mlx.transformer.deformable_attn import MSDeformAttn
from rfdetr_mlx.utils.position_encoding import gen_sineembed_for_position


# ---------------------------------------------------------------------------
# FFN MLP
# ---------------------------------------------------------------------------


class FFN(nn.Module):
    """Two-layer feed-forward network with ReLU activation."""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float = 0.0):
        super().__init__()
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear2(self.dropout(mx.maximum(self.linear1(x), 0.0)))


# ---------------------------------------------------------------------------
# Self-attention (batch-first MHA)
# ---------------------------------------------------------------------------


class SelfAttention(nn.Module):
    """Batch-first multi-head self-attention using ``mx.fast.scaled_dot_product_attention``.

    Matches PyTorch ``nn.MultiheadAttention(batch_first=True)`` semantics.
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim**-0.5
        self.in_proj = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = dropout

    def __call__(
        self,
        query: mx.array,
        key: mx.array,
        value: mx.array,
    ) -> mx.array:
        B, Lq, _ = query.shape

        # In-projection: concatenated Q, K, V → split
        qkv = self.in_proj(query)
        q, k, v = mx.split(qkv, 3, axis=-1)

        q = mx.reshape(q, (B, Lq, self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = mx.reshape(k, (B, k.shape[1], self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = mx.reshape(v, (B, v.shape[1], self.num_heads, self.head_dim)).transpose(0, 2, 1, 3)

        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale,
        )
        out = out.transpose(0, 2, 1, 3)
        out = mx.reshape(out, (B, Lq, self.num_heads * self.head_dim))
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# Decoder layer
# ---------------------------------------------------------------------------


class TransformerDecoderLayer(nn.Module):
    """A single decoder layer: self-attn → cross-attn → FFN + residuals."""

    def __init__(
        self,
        d_model: int = 256,
        sa_nhead: int = 8,
        ca_nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        num_feature_levels: int = 4,
        dec_n_points: int = 4,
    ):
        super().__init__()
        self.self_attn = SelfAttention(d_model, sa_nhead, dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        self.cross_attn = MSDeformAttn(
            d_model, n_levels=num_feature_levels, n_heads=ca_nhead, n_points=dec_n_points,
        )

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def __call__(
        self,
        tgt: mx.array,
        memory: mx.array,
        *,
        query_pos: mx.array | None = None,
        pos: mx.array | None = None,
        reference_points: mx.array | None = None,
        spatial_shapes: mx.array | None = None,
        level_start_index: mx.array | None = None,
        spatial_shapes_hw: Sequence[tuple[int, int]] | None = None,
        memory_key_padding_mask: mx.array | None = None,
    ) -> mx.array:
        # Self-attention
        q = k = tgt + query_pos if query_pos is not None else tgt
        sa_out = self.self_attn(q, k, tgt)
        tgt = tgt + self.dropout1(sa_out)
        tgt = self.norm1(tgt)

        # Cross-attention (deformable)
        ca_query = tgt + query_pos if query_pos is not None else tgt
        ca_out = self.cross_attn(
            ca_query, reference_points, memory,
            spatial_shapes, level_start_index, memory_key_padding_mask,
            spatial_shapes_hw=spatial_shapes_hw,
        )

        tgt = tgt + self.dropout2(ca_out)
        tgt = self.norm2(tgt)

        # FFN
        ffn_out = self.linear2(self.dropout(mx.maximum(self.linear1(tgt), 0.0)))
        tgt = tgt + self.dropout3(ffn_out)
        tgt = self.norm3(tgt)

        return tgt


# ---------------------------------------------------------------------------
# Decoder (stack of layers with iterative refinement)
# ---------------------------------------------------------------------------


class RefPointMLP(nn.Module):
    """MLP for projecting query position embeddings to query_pos features.

    PyTorch: ``MLP(2 * d_model, d_model, d_model, 2)`` — 2-layer MLP.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(2 * d_model, d_model)
        self.fc2 = nn.Linear(d_model, d_model)

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(mx.maximum(self.fc1(x), 0.0))


class TransformerDecoder(nn.Module):
    """Stack of N decoder layers with iterative box refinement."""

    def __init__(
        self,
        d_model: int = 256,
        sa_nhead: int = 8,
        ca_nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        num_decoder_layers: int = 6,
        num_feature_levels: int = 4,
        dec_n_points: int = 4,
        lite_refpoint_refine: bool = True,
        bbox_reparam: bool = True,
        decoder_norm_type: str = "LN",
    ):
        super().__init__()
        self.num_layers = num_decoder_layers
        self.d_model = d_model
        self.lite_refpoint_refine = lite_refpoint_refine
        self.bbox_reparam = bbox_reparam
        self.return_intermediate = True  # always for DETR

        self.layers = [
            TransformerDecoderLayer(
                d_model, sa_nhead, ca_nhead, dim_feedforward, dropout,
                num_feature_levels, dec_n_points,
            )
            for _ in range(num_decoder_layers)
        ]
        self.ref_point_head = RefPointMLP(d_model)

        if decoder_norm_type == "LN":
            self.norm = nn.LayerNorm(d_model)
        else:
            self.norm = None

        # bbox_embed: maps decoder output (d_model) → box delta (4)
        # For lite_refpoint_refine, this is attached to the decoder here
        if lite_refpoint_refine:
            self.bbox_embed = None
        else:
            self.bbox_embed = _make_bbox_mlp(d_model)

    def _get_reference(
        self,
        refpoints_unsigmoid: mx.array,
        valid_ratios: mx.array | None = None,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        """Generate sine embedding and normalised refpoint input from unsigmoid coords.

        Returns:
            obj_center, refpoints_input, query_pos, query_sine_embed
        """
        # obj_center: (B, Nq, 4) unsigmoid coords
        obj_center = refpoints_unsigmoid[..., :4]

        if valid_ratios is not None:
            # Scale by valid_ratios: (B, n_levels, 2) → (B, 1, n_levels, 4)
            vr = mx.concatenate([valid_ratios, valid_ratios], axis=-1)
            vr = mx.expand_dims(vr, 1)
            refpoints_input = mx.expand_dims(obj_center, 2) * vr
        else:
            refpoints_input = mx.expand_dims(obj_center, 2)

        # Sine embed using the first level's coords
        query_sine_embed = gen_sineembed_for_position(
            refpoints_input[:, :, 0, :], dim=self.d_model // 2,
        )
        query_pos = self.ref_point_head(query_sine_embed)

        return obj_center, refpoints_input, query_pos, query_sine_embed

    def _refine_refpoints(
        self,
        refpoints_unsigmoid: mx.array,
        new_delta: mx.array,
    ) -> mx.array:
        """Apply iterative refinement to reference points."""
        if self.bbox_reparam:
            new_cxcy = (
                new_delta[..., :2] * refpoints_unsigmoid[..., 2:] + refpoints_unsigmoid[..., :2]
            )
            new_wh = mx.exp(new_delta[..., 2:]) * refpoints_unsigmoid[..., 2:]
            return mx.concatenate([new_cxcy, new_wh], axis=-1)
        else:
            return refpoints_unsigmoid + new_delta

    def __call__(
        self,
        tgt: mx.array,
        memory: mx.array,
        *,
        pos: mx.array | None = None,
        refpoints_unsigmoid: mx.array | None = None,
        level_start_index: mx.array | None = None,
        spatial_shapes: mx.array | None = None,
        valid_ratios: mx.array | None = None,
        spatial_shapes_hw: Sequence[tuple[int, int]] | None = None,
        memory_key_padding_mask: mx.array | None = None,
    ) -> tuple[mx.array | None, mx.array | None]:
        """Forward pass.

        Returns:
            ``(hs, references)`` — stacked intermediate hidden states and reference points.
        """
        output = tgt
        intermediate: list[mx.array] = []
        hs_refpoints_unsigmoid: list[mx.array] = [refpoints_unsigmoid]

        # Pre-compute query pos for all layers (lite_refpoint_refine=True)
        if self.lite_refpoint_refine:
            if self.bbox_reparam:
                obj_center, refpoints_input, query_pos, query_sine_embed = self._get_reference(
                    refpoints_unsigmoid, valid_ratios,
                )
            else:
                obj_center, refpoints_input, query_pos, query_sine_embed = self._get_reference(
                    mx.sigmoid(refpoints_unsigmoid), valid_ratios,
                )

        for layer_id, layer in enumerate(self.layers):
            # Recompute reference encodings if NOT using lite refine
            if not self.lite_refpoint_refine:
                if self.bbox_reparam:
                    obj_center, refpoints_input, query_pos, query_sine_embed = self._get_reference(
                        refpoints_unsigmoid, valid_ratios,
                    )
                else:
                    obj_center, refpoints_input, query_pos, query_sine_embed = self._get_reference(
                        mx.sigmoid(refpoints_unsigmoid), valid_ratios,
                    )

            # Decoder layer forward
            output = layer(
                output, memory,
                query_pos=query_pos,
                pos=pos,
                reference_points=refpoints_input,
                spatial_shapes=spatial_shapes,
                level_start_index=level_start_index,
                spatial_shapes_hw=spatial_shapes_hw,
                memory_key_padding_mask=memory_key_padding_mask,
            )

            if not self.lite_refpoint_refine:
                new_delta = self.bbox_embed(output)
                new_ref = self._refine_refpoints(refpoints_unsigmoid, new_delta)
                if layer_id != self.num_layers - 1:
                    hs_refpoints_unsigmoid.append(new_ref)
                refpoints_unsigmoid = mx.stop_gradient(new_ref)

            if self.return_intermediate:
                intermediate.append(
                    self.norm(output) if self.norm is not None else output
                )

        # Final norm on last output
        if self.norm is not None:
            output = self.norm(output)
            if self.return_intermediate:
                intermediate[-1] = output

        if self.return_intermediate:
            hs = mx.stack(intermediate)  # (num_layers, B, Nq, d_model)
            if self.bbox_embed is not None and not self.lite_refpoint_refine:
                refs = mx.stack(hs_refpoints_unsigmoid[:-1])  # (num_layers-1, B, Nq, 4)
            else:
                refs = refpoints_unsigmoid
            return hs, refs

        return mx.expand_dims(output, 0), refpoints_unsigmoid


# ---------------------------------------------------------------------------
# Transformer (top-level)
# ---------------------------------------------------------------------------


def _gen_encoder_output_proposals(
    memory: mx.array,
    spatial_shapes_hw: Sequence[tuple[int, int]],
    memory_padding_mask: mx.array | None = None,
    unsigmoid: bool = False,
) -> tuple[mx.array, mx.array]:
    """Generate box proposals from encoder feature grid.

    Matches ``rfdetr.models.transformer.gen_encoder_output_proposals``.

    Returns:
        ``(output_memory, output_proposals)`` — both ``(B, Σhw, C)``.
    """
    B = memory.shape[0]
    proposals: list[mx.array] = []
    offset = 0

    for lvl, (height, width) in enumerate(spatial_shapes_hw):
        area = height * width

        # Center points in [0,1] — grid: (H, W, 2) then broadcast to (B, H, W, 2)
        yy = mx.arange(height, dtype=mx.float32)
        xx = mx.arange(width, dtype=mx.float32)
        gy, gx = mx.meshgrid(yy, xx, indexing="ij")
        grid = mx.stack([gx, gy], axis=-1)  # (H, W, 2)

        # Add batch dim and normalise: (B, H, W, 2) / (B, 1, 1, 2)
        grid = mx.expand_dims(grid, 0)  # (1, H, W, 2)
        scale = mx.array([[[[float(width), float(height)]]]])
        grid = (grid + 0.5) / scale  # (1, H, W, 2)

        # Default width/height per level
        wh = mx.ones_like(grid) * 0.05 * (2.0**lvl)  # (1, H, W, 2)

        proposal_lvl = mx.reshape(
            mx.concatenate([grid, wh], axis=-1), (-1, area, 4)
        )  # (1, area, 4)
        proposals.append(proposal_lvl)
        offset += area

    output_proposals = mx.concatenate(proposals, axis=1)  # (1, Σhw, 4)

    # Clamp valid range: (1, Σhw, 1)
    valid = mx.all((output_proposals > 0.01) & (output_proposals < 0.99), axis=-1, keepdims=True)

    if not unsigmoid:
        # Already sigmoid-range [0,1] — mask invalid
        output_proposals = mx.where(valid, output_proposals, mx.zeros_like(output_proposals))
    else:
        # Unsigmoid: log(p / (1-p))
        eps = 1e-6
        p = mx.clip(output_proposals, eps, 1.0 - eps)
        output_proposals = mx.log(p / (1.0 - p))
        output_proposals = mx.where(
            valid, output_proposals, mx.array(float("inf"), dtype=mx.float32)
        )

    output_memory = mx.where(valid, memory, mx.zeros_like(memory))

    return output_memory, output_proposals


def _gather_tokens(
    tokens: mx.array,
    topk_indices: mx.array,
    out_dim: int,
    nq: int,
) -> mx.array:
    """Gather top-K tokens from encoder output.

    Args:
        tokens: ``(B, seq, out_dim)``.
        topk_indices: ``(B, nq)`` integer indices.
        out_dim: Output dim (used for repeating index expansion).

    Returns:
        ``(B, nq, out_dim)``.
    """
    B = tokens.shape[0]
    # Expand indices: (B, nq) → (B, nq, out_dim)
    idx = mx.repeat(mx.expand_dims(topk_indices, -1), out_dim, axis=-1)
    # Gather along seq dim: use take_along_axis
    return mx.take_along_axis(tokens, idx, axis=1)


class Transformer(nn.Module):
    """Top-level RF-DETR transformer.

    Handles multi-scale feature flattening, two-stage encoder proposal
    generation, and delegates to the ``TransformerDecoder``.
    """

    def __init__(
        self,
        d_model: int = 256,
        sa_nhead: int = 8,
        ca_nhead: int = 8,
        num_queries: int = 300,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 1024,
        dropout: float = 0.0,
        group_detr: int = 1,
        two_stage: bool = True,
        num_feature_levels: int = 1,
        dec_n_points: int = 4,
        lite_refpoint_refine: bool = True,
        decoder_norm_type: str = "LN",
        bbox_reparam: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_queries = num_queries
        self.group_detr = group_detr
        self.two_stage = two_stage
        self.num_feature_levels = num_feature_levels
        self.bbox_reparam = bbox_reparam
        self.dec_layers = num_decoder_layers

        self.decoder = TransformerDecoder(
            d_model=d_model,
            sa_nhead=sa_nhead,
            ca_nhead=ca_nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            num_decoder_layers=num_decoder_layers,
            num_feature_levels=num_feature_levels,
            dec_n_points=dec_n_points,
            lite_refpoint_refine=lite_refpoint_refine,
            bbox_reparam=bbox_reparam,
            decoder_norm_type=decoder_norm_type,
        )

        if two_stage:
            self.enc_output = nn.Linear(d_model, d_model)
            self.enc_output_norm = nn.LayerNorm(d_model)
            # Set externally by the model (like LWDETR does)
            self.enc_out_class_embed: nn.Linear | None = None
            self.enc_out_bbox_embed: nn.Module | None = None

    def __call__(
        self,
        srcs: list[mx.array],
        masks: list[mx.array] | None,
        pos_embeds: list[mx.array],
        refpoint_embed: mx.array,
        query_feat: mx.array,
    ) -> tuple[mx.array | None, mx.array | None, mx.array | None, mx.array | None]:
        """Forward pass.

        Args:
            srcs: List of ``(B, C, H, W)`` feature maps, one per level.
            masks: Optional list of ``(B, H, W)`` bool masks.
            pos_embeds: List of ``(H, W, B, C)`` position embeddings.
            refpoint_embed: ``(nq * group, 4)`` initial reference point embeddings.
            query_feat: ``(nq * group, d_model)`` initial query features.

        Returns:
            ``(hs, references, memory_ts, boxes_ts)`` from the decoder.
        """
        B = srcs[0].shape[0]

        # Flatten multi-scale features
        src_flatten: list[mx.array] = []
        lvl_pos: list[mx.array] = []
        spatial_hw: list[tuple[int, int]] = []
        hw_list: list[list[int]] = []

        for lvl, (src, pe) in enumerate(zip(srcs, pos_embeds)):
            _, _, h, w = src.shape
            hw_list.append([h, w])
            spatial_hw.append((h, w))

            src_f = mx.transpose(mx.reshape(src, (B, src.shape[1], -1)), (0, 2, 1))  # (B, hw, C)
            pe_f = mx.reshape(pe, (-1, B, pe.shape[-1]))  # (H*W, B, C)
            pe_f = mx.transpose(pe_f, (1, 0, 2))  # (B, H*W, C)

            src_flatten.append(src_f)
            lvl_pos.append(pe_f)

        spatial_shapes = mx.array(hw_list, dtype=mx.int32)

        memory = mx.concatenate(src_flatten, axis=1)  # (B, Σhw, d_model)
        pos = mx.concatenate(lvl_pos, axis=1)

        level_start_list = [0]
        for i in range(1, len(srcs)):
            ph, pw = spatial_hw[i - 1]
            level_start_list.append(level_start_list[-1] + ph * pw)
        level_start = mx.array(level_start_list, dtype=mx.int32)

        # Flatten masks
        mask_flatten: mx.array | None = None
        if masks is not None:
            mask_flat_list = [mx.reshape(m, (B, -1)) for m in masks]
            mask_flatten = mx.concatenate(mask_flat_list, axis=1)

        # Two-stage encoder
        memory_ts: mx.array | None = None
        boxes_ts: mx.array | None = None

        if self.two_stage:
            output_memory, output_proposals = _gen_encoder_output_proposals(
                memory, spatial_hw, mask_flatten,
                unsigmoid=not self.bbox_reparam,
            )

            # Single-group inference path (group_detr=1 during inference)
            g_idx = 0
            enc_mem = self.enc_output_norm(self.enc_output(output_memory))

            # Top-K proposals by classification score
            if self.enc_out_class_embed is not None:
                enc_class_logits = self.enc_out_class_embed(enc_mem)
                enc_scores = mx.sigmoid(enc_class_logits).max(axis=-1)
                nq = min(self.num_queries, enc_mem.shape[1])
                topk_idx = mx.argsort(enc_scores, axis=-1)[:, -nq:]
                topk_idx = topk_idx[:, ::-1]  # descending
            else:
                nq = min(self.num_queries, enc_mem.shape[1])
                topk_idx = mx.arange(nq, dtype=mx.int32)
                topk_idx = mx.repeat(mx.expand_dims(topk_idx, 0), B, axis=0)

            # Compute refined box proposals
            if self.enc_out_bbox_embed is not None:
                coord_delta = self.enc_out_bbox_embed(enc_mem)
                if self.bbox_reparam:
                    new_cxcy = coord_delta[..., :2] * output_proposals[..., 2:] + output_proposals[..., :2]
                    new_wh = mx.exp(coord_delta[..., 2:]) * output_proposals[..., 2:]
                    coord_all = mx.concatenate([new_cxcy, new_wh], axis=-1)
                else:
                    coord_all = coord_delta + output_proposals
                refpoint_embed_ts = _gather_tokens(coord_all, topk_idx, 4, nq)
            else:
                refpoint_embed_ts = _gather_tokens(output_proposals, topk_idx, 4, nq)
            memory_ts = _gather_tokens(enc_mem, topk_idx, self.d_model, nq)
            boxes_ts = refpoint_embed_ts

        # Decoder forward
        if self.dec_layers > 0:
            tgt = mx.repeat(mx.expand_dims(query_feat, 0), B, axis=0)  # (B, nq, d_model)
            # Note: RFDETR typically uses use_cls_token=False and num_feature_levels=1,
            # so refpoint_embed is 4D and just needs expansion
            ref = mx.repeat(mx.expand_dims(refpoint_embed, 0), B, axis=0)  # (B, nq, 4)

            if self.two_stage and memory_ts is not None:
                ts_len = memory_ts.shape[1]
                ref_ts_part = ref[:, :ts_len, :]
                ref_remainder = ref[:, ts_len:, :]

                if self.bbox_reparam:
                    new_cxcy = ref_ts_part[..., :2] * boxes_ts[..., 2:] + boxes_ts[..., :2]
                    new_wh = mx.exp(ref_ts_part[..., 2:]) * boxes_ts[..., 2:]
                    ref_ts_part = mx.concatenate([new_cxcy, new_wh], axis=-1)
                else:
                    ref_ts_part = ref_ts_part + boxes_ts

                ref = mx.concatenate([ref_ts_part, ref_remainder], axis=1)

            hs, references = self.decoder(
                tgt, memory,
                pos=pos,
                refpoints_unsigmoid=ref,
                level_start_index=level_start,
                spatial_shapes=spatial_shapes,
                spatial_shapes_hw=spatial_hw,
                memory_key_padding_mask=mask_flatten,
            )
        else:
            hs = None
            references = None

        if self.two_stage:
            if self.bbox_reparam:
                return hs, references, memory_ts, boxes_ts
            else:
                return hs, references, memory_ts, mx.sigmoid(boxes_ts)
        return hs, references, None, None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bbox_mlp(d_model: int) -> nn.Module:
    """3-layer MLP: d_model → d_model → d_model → 4."""
    class BBoxMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(d_model, d_model)
            self.fc2 = nn.Linear(d_model, d_model)
            self.fc3 = nn.Linear(d_model, 4)

        def __call__(self, x: mx.array) -> mx.array:
            x = mx.maximum(self.fc1(x), 0.0)
            x = mx.maximum(self.fc2(x), 0.0)
            x = self.fc3(x)
            return x

    return BBoxMLP()
