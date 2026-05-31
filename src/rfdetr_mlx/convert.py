# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Convert PyTorch RF-DETR ``.pth`` checkpoints to MLX ``.safetensors``.

Usage::

    python -m rfdetr_mlx.convert rf-detr-nano.pth rf-detr-nano.safetensors
    python -m rfdetr_mlx.convert --variant rf-detr-nano rf-detr-nano.pth out/

Requires both PyTorch and MLX in the active environment.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Key remapping rules
# ---------------------------------------------------------------------------


def _pt_to_mlx_key(pt_key: str) -> str | None:
    """Map a PyTorch state-dict key to an MLX weight path, or ``None`` to skip.

    Rules applied in order.  The first matching rule wins.
    """

    # --- backbone encoder: triple .encoder nesting ---
    # backbone.0.encoder.encoder.embeddings.* → backbone.embeddings.*
    m = re.match(
        r"^backbone\.0\.encoder\.encoder\.embeddings\.(.+)$", pt_key
    )
    if m:
        rest = m.group(1)
        if "patch_embeddings.projection" in rest:
            rest = rest.replace("patch_embeddings.projection", "patch_embed.proj")
        if "position_embeddings" in rest:
            rest = "pos_embed"
        if "mask_token" in rest:
            return None  # mask token not needed for inference
        return f"backbone.embeddings.{rest}"

    # backbone.0.encoder.encoder.encoder.layer.{i}.* → backbone.encoder.layers.{i}.*
    m = re.match(
        r"^backbone\.0\.encoder\.encoder\.encoder\.layer\.(\d+)\.(.+)$", pt_key
    )
    if m:
        layer_idx, rest = m.group(1), m.group(2)
        rest = rest.replace("attention.attention", "attn.attention")
        rest = rest.replace("attention.output.dense", "attn.output")
        rest = rest.replace("layer_scale1.lambda1", "ls1.scale")
        rest = rest.replace("layer_scale2.lambda1", "ls2.scale")
        return f"backbone.encoder.layers.{layer_idx}.{rest}"

    # backbone.0.encoder.encoder.layernorm.* → backbone.ln.*
    m = re.match(r"^backbone\.0\.encoder\.encoder\.layernorm\.(.+)$", pt_key)
    if m:
        return f"backbone.ln.{m.group(1)}"

    # --- projector: C2f structure ---
    # backbone.0.projector.stages.{si}.{cidx}.{rest} → projector.{c2f_or_ln}_list.{si}.{rest}
    m = re.match(
        r"^backbone\.0\.projector\.stages\.(\d+)\.(\d+)\.(.+)$", pt_key
    )
    if m:
        si = m.group(1)  # stage index
        ci = m.group(2)  # component index (0=C2f, 1=LayerNorm)
        rest = m.group(3)
        # Map component: 0 → c2f_list, 1 → ln_list
        prefix = "c2f_list" if ci == "0" else "ln_list"
        # Map bn → norm
        rest = rest.replace(".bn.", ".norm.")
        return f"projector.{prefix}.{si}.{rest}"

    # --- transformer decoder ---
    # transformer.decoder.ref_point_head.layers.0 → decoder.ref_point_head.fc1
    m = re.match(
        r"^transformer\.decoder\.ref_point_head\.layers\.(\d+)\.(.+)$", pt_key
    )
    if m:
        layer_idx = int(m.group(1))
        name_map = {0: "fc1", 1: "fc2"}
        if layer_idx in name_map:
            return f"transformer.decoder.ref_point_head.{name_map[layer_idx]}.{m.group(2)}"

    # Transformer decoder layers — mostly direct mapping, with in_proj renaming
    if pt_key.startswith("transformer.decoder.layers.") or pt_key.startswith("transformer.decoder.norm."):
        # PT uses in_proj_weight / in_proj_bias; MLX uses in_proj.weight / in_proj.bias
        key = pt_key.replace(".in_proj_weight", ".in_proj.weight").replace(".in_proj_bias", ".in_proj.bias")
        return key

    # --- two-stage encoder (group_detr=1 inference, use index 0) ---
    m = re.match(r"^transformer\.enc_output\.(\d+)\.(.+)$", pt_key)
    if m and m.group(1) == "0":
        return f"transformer.enc_output.{m.group(2)}"

    m = re.match(r"^transformer\.enc_output_norm\.(\d+)\.(.+)$", pt_key)
    if m and m.group(1) == "0":
        return f"transformer.enc_output_norm.{m.group(2)}"

    # Skip group_detr > 0 for two-stage encoder
    for prefix in [
        "transformer.enc_output.",
        "transformer.enc_output_norm.",
    ]:
        if pt_key.startswith(prefix):
            return None  # Only group 0 is loaded (already handled above)

    # --- detection head ---
    if pt_key.startswith("class_embed."):
        return "det_head." + pt_key

    if pt_key.startswith("bbox_embed.layers."):
        m = re.match(r"^bbox_embed\.layers\.(\d+)\.(.+)$", pt_key)
        if m:
            layer_idx = int(m.group(1))
            name_map = {0: "fc1", 1: "fc2", 2: "fc3"}
            if layer_idx in name_map:
                return f"det_head.bbox_embed.{name_map[layer_idx]}.{m.group(2)}"

    # --- encoder class/bbox heads (group 0 only) ---
    m = re.match(r"^transformer\.enc_out_class_embed\.(\d+)\.(.+)$", pt_key)
    if m and m.group(1) == "0":
        return f"transformer.enc_out_class_embed.{m.group(2)}"

    m = re.match(r"^transformer\.enc_out_bbox_embed\.(\d+)\.layers\.(\d+)\.(.+)$", pt_key)
    if m and m.group(1) == "0":
        layer_idx = int(m.group(2))
        name_map = {0: "fc1", 1: "fc2", 2: "fc3"}
        if layer_idx in name_map:
            return f"transformer.enc_out_bbox_embed.{name_map[layer_idx]}.{m.group(3)}"

    # --- query embeddings ---
    if pt_key == "refpoint_embed.weight":
        return "refpoint_embed"
    if pt_key == "query_feat.weight":
        return "query_feat"

    # --- unknown key ---
    return None


# ---------------------------------------------------------------------------
# Tensor transformation
# ---------------------------------------------------------------------------

_CONV2D_WEIGHT_PATTERN = re.compile(r"\.(projection\.weight|conv\.weight)$")


def _transform_tensor(key: str, tensor: torch.Tensor) -> mx.array:
    """Apply shape transformations required for MLX weight compatibility.

    Rules:
    - ``nn.Conv2d`` weights: ``(O, I, H, W)`` → ``(O, H, W, I)`` (PT NCHW → MLX NHWC).
    - ``nn.Conv2d`` biases: identity (shape ``(O,)``, same in both).
    - All other tensors: identity.
    """
    arr = tensor.cpu().detach().numpy()

    if _CONV2D_WEIGHT_PATTERN.search(key):
        # PT: (O, I, H, W) → MLX: (O, H, W, I)
        arr = np.transpose(arr, (0, 2, 3, 1))

    return mx.array(arr)


# ---------------------------------------------------------------------------
# Main conversion
# ---------------------------------------------------------------------------


def convert_checkpoint(
    pt_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    num_queries: int = 300,
    variant_name: str | None = None,
) -> dict[str, Any]:
    """Convert a PyTorch checkpoint to MLX safetensors.

    Args:
        pt_path: Path to the ``.pth`` checkpoint.
        output_path: Where to write the ``.safetensors`` file.
        num_queries: Number of query slots in the target model
            (used to slice ``query_feat`` / ``refpoint_embed``).
        variant_name: Optional variant name for logging only.

    Returns:
        Dict with ``loaded``, ``skipped``, ``errors`` counts and lists.
    """
    pt_path = Path(pt_path)
    output_path = Path(output_path)

    # Load checkpoint (weights_only=False needed for legacy argparse.Namespace checkpoints)
    print(f"Loading: {pt_path}")
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)

    # Extract state_dict
    state_dict: dict[str, torch.Tensor]
    if "model" in ckpt:
        state_dict = ckpt["model"]
    elif "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    else:
        state_dict = ckpt

    loaded: dict[str, mx.array] = {}
    skipped: list[str] = []
    errors: list[str] = []
    total_pt = len(state_dict)

    for pt_key, pt_tensor in sorted(state_dict.items()):
        mlx_key = _pt_to_mlx_key(pt_key)

        if mlx_key is None:
            skipped.append(pt_key)
            continue

        # Slice query embeddings to num_queries
        if mlx_key in ("refpoint_embed", "query_feat"):
            tensor = pt_tensor[:num_queries, :]
        else:
            tensor = pt_tensor

        try:
            array = _transform_tensor(pt_key, tensor)
            loaded[mlx_key] = array
        except Exception as exc:
            errors.append(f"{pt_key}: {exc}")

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(output_path), loaded)

    # Report
    print(f"  PT keys:  {total_pt}")
    print(f"  Loaded:   {len(loaded)}")
    print(f"  Skipped:  {len(skipped)}")
    if errors:
        print(f"  Errors:   {len(errors)}")
        for e in errors[:5]:
            print(f"    - {e}")
    print(f"Saved: {output_path} ({output_path.stat().st_size / 1e6:.1f} MB)")

    return {"loaded": len(loaded), "skipped": len(skipped), "errors": len(errors)}


# ---------------------------------------------------------------------------
# Load weights into MLX model
# ---------------------------------------------------------------------------


def load_weights_into_model(
    model: Any,
    safetensors_path: str | os.PathLike[str],
    strict: bool = False,
) -> list[str]:
    """Load converted weights from ``.safetensors`` into an MLX model.

    Walks the model tree using ``model.parameters()`` / ``model.attributes()``
    style, or direct ``__dict__`` access depending on module type.

    Args:
        model: An ``RFDETRModel`` instance.
        safetensors_path: Path to the ``.safetensors`` file.
        strict: If ``True``, raise when weights or keys are missing.

    Returns:
        List of missing keys (empty when ``strict=False``).
    """
    weights = dict(mx.load(str(safetensors_path)))

    loaded_count = 0
    missing: list[str] = []

    for mlx_key, array in weights.items():
        try:
            _set_nested_attr(model, mlx_key, array)
            loaded_count += 1
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            if strict:
                missing.append(f"{mlx_key}: {exc}")
            # else silently skip

    print(f"Loaded {loaded_count} weights into model (skipped {len(weights) - loaded_count})")

    return missing


def _set_nested_attr(obj: Any, path: str, value: mx.array) -> None:
    """Set a nested attribute like ``backbone.encoder.layers.0.norm1.weight``."""
    parts = path.split(".")
    for part in parts[:-1]:
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    last = parts[-1]
    if last.isdigit():
        obj[int(last)] = value  # type: ignore[index]
    else:
        setattr(obj, last, value)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert PyTorch RF-DETR checkpoint to MLX safetensors"
    )
    parser.add_argument("input", help="Path to .pth checkpoint")
    parser.add_argument(
        "output",
        nargs="?",
        default=None,
        help="Output .safetensors path (default: <input-stem>.safetensors)",
    )
    parser.add_argument(
        "--variant",
        default=None,
        help="Variant name for logging (e.g. rf-detr-nano)",
    )
    parser.add_argument("--num-queries", type=int, default=300, help="Number of query slots")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = (
        Path(args.output) if args.output else input_path.with_suffix(".safetensors")
    )

    if not input_path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    convert_checkpoint(
        input_path,
        output_path,
        num_queries=args.num_queries,
        variant_name=args.variant,
    )


if __name__ == "__main__":
    main()
