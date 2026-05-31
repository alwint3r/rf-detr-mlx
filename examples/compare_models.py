#!/usr/bin/env python3
# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Compare MLX vs PyTorch inference on a single image.

Runs both models on the same image and reports:
  - top-K detections from each framework
  - logit / box coordinate differences
  - inference latency

Usage::

    python examples/compare_models.py cat.jpg
    python examples/compare_models.py cat.jpg --variant rf-detr-large --threshold 0.3
    python examples/compare_models.py cat.jpg --max-det 10 --save-output
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# COCO class names
# ---------------------------------------------------------------------------

_COCO_RAW: dict[int, str] = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie",
    33: "suitcase", 34: "frisbee", 35: "skis", 36: "snowboard",
    37: "sports ball", 38: "kite", 39: "baseball bat", 40: "baseball glove",
    41: "skateboard", 42: "surfboard", 43: "tennis racket", 44: "bottle",
    46: "wine glass", 47: "cup", 48: "fork", 49: "knife", 50: "spoon",
    51: "bowl", 52: "banana", 53: "apple", 54: "sandwich", 55: "orange",
    56: "broccoli", 57: "carrot", 58: "hot dog", 59: "pizza", 60: "donut",
    61: "cake", 62: "chair", 63: "couch", 64: "potted plant", 65: "bed",
    67: "dining table", 70: "toilet", 72: "tv", 73: "laptop",
    74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink",
    82: "refrigerator", 84: "book", 85: "clock", 86: "vase",
    87: "scissors", 88: "teddy bear", 89: "hair drier", 90: "toothbrush",
}
COCO_NAMES: list[str | None] = [_COCO_RAW.get(i) for i in range(91)]

# ---------------------------------------------------------------------------
# Colour palette
# ---------------------------------------------------------------------------

_PALETTE: list[tuple[int, int, int]] = [
    (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
    (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70),
    (0, 0, 192), (250, 170, 30), (100, 170, 30), (220, 220, 0),
    (175, 116, 175), (250, 0, 30), (165, 42, 42), (255, 77, 255),
    (0, 226, 252), (182, 182, 255), (0, 82, 0), (120, 166, 157),
]


def _colour(cls_id: int) -> tuple[int, int, int]:
    return _PALETTE[cls_id % len(_PALETTE)]


def _class_name(label: int) -> str:
    if 0 <= label < len(COCO_NAMES) and COCO_NAMES[label]:
        return COCO_NAMES[label]
    return f"cls_{label}"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _preprocess_image(path: str, resolution: int) -> tuple[np.ndarray, int, int]:
    """Load an image, resize to *resolution*×*resolution*, return NCHW [0,1]
    tensor plus original width/height."""
    from PIL import Image

    img = Image.open(path).convert("RGB")
    orig_w, orig_h = img.size
    arr = np.array(img.resize((resolution, resolution), Image.BILINEAR)).astype(np.float32) / 255.0
    tensor = arr.transpose(2, 0, 1)[np.newaxis, ...]  # 1, 3, H, W
    return tensor, orig_w, orig_h


def _format_box(box: np.ndarray, scale_x: float, scale_y: float) -> str:
    """Format a cxcywh box as scaled xyxy: (x0,y0)-(x1,y1)"""
    cx, cy, w, h = box * [scale_x, scale_y, scale_x, scale_y]
    x0, y0 = cx - w / 2, cy - h / 2
    x1, y1 = cx + w / 2, cy + h / 2
    return f"({x0:.0f},{y0:.0f})-({x1:.0f},{y1:.0f})"


def _draw_comparison(
    image_path: str,
    pt_dets: list[dict],
    mlx_dets: list[dict],
    resolution: int,
    output_path: str | None = None,
) -> None:
    """Draw PT (left) and MLX (right) detections side-by-side and save/show."""
    import cv2
    from PIL import Image

    img = Image.open(image_path).convert("RGB")
    orig_w, orig_h = img.size

    # Resize for display
    disp_h = 480
    disp_w = int(disp_h * orig_w / orig_h)
    frame = cv2.resize(np.array(img), (disp_w, disp_h))
    frame_pt = frame.copy()
    frame_mlx = frame.copy()

    def draw(frame, dets, label):
        for d in dets:
            # box_raw is normalized xyxy in [0,1] — scale to display pixels
            x0, y0, x1, y1 = [v * s for v, s in zip(d["box_raw"], [disp_w, disp_h, disp_w, disp_h])]
            x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
            col = _colour(d["label"])
            cv2.rectangle(frame, (x0, y0), (x1, y1), col, 2)
            name = _class_name(d["label"])
            txt = f"{name}: {d['score']:.2f}"
            cv2.putText(frame, txt, (x0 + 2, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    draw(frame_pt, pt_dets, "PyTorch")
    draw(frame_mlx, mlx_dets, "MLX")

    side_by_side = np.hstack([frame_pt, frame_mlx])
    # Header bars
    hdr_h = 30
    header = np.zeros((hdr_h, disp_w * 2, 3), dtype=np.uint8)
    header[:, :disp_w] = (50, 80, 50)    # dark green for PT
    header[:, disp_w:] = (50, 50, 120)   # dark blue for MLX
    cv2.putText(header, "PyTorch", (disp_w // 2 - 40, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(header, "MLX", (disp_w + disp_w // 2 - 20, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    side_by_side = np.vstack([header, side_by_side])

    if output_path:
        cv2.imwrite(output_path, side_by_side)
        print(f"\nSaved comparison image: {output_path}")
    else:
        cv2.imshow("PyTorch  ←  vs  →  MLX", side_by_side)
        print("\nPress any key to close the comparison window.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("OpenCV (cv2) is required for visualisation. Install: pip install opencv-python", file=sys.stderr)
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Compare MLX vs PyTorch RF-DETR inference")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--variant", default="rf-detr-nano", help="Model variant (default: rf-detr-nano)")
    parser.add_argument("--threshold", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--max-det", type=int, default=10, help="Max detections to print (default: 10)")
    parser.add_argument("--weights-dir", default=None, help="Model weights directory (default: ~/.roboflow/models)")
    parser.add_argument("--save-output", default=None, help="Save side-by-side comparison image to this path")
    parser.add_argument("--no-display", action="store_true", help="Skip the OpenCV display window")
    args = parser.parse_args()

    if not Path(args.image).exists():
        print(f"Error: image not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    weights_dir = args.weights_dir or os.path.expanduser("~/.roboflow/models")
    threshold = args.threshold
    max_det = args.max_det

    # ── Resolve variant config ───────────────────────────────────────
    from rfdetr_mlx.variant_configs import VariantConfig

    cfg = VariantConfig.get(args.variant)
    resolution = cfg.resolution
    weight_filename = cfg.pretrain_weights or f"{args.variant}.pth"
    pth_path = Path(weights_dir) / weight_filename
    sft_path = pth_path.with_suffix(".safetensors")

    if not pth_path.exists():
        print(f"Error: checkpoint not found: {pth_path}", file=sys.stderr)
        print(f"Download with:  python examples/download_weights.py {args.variant}", file=sys.stderr)
        sys.exit(1)

    # ── Load image ───────────────────────────────────────────────────
    print(f"Image:    {args.image}")
    print(f"Variant:  {args.variant}  ({resolution}×{resolution})")
    print(f"Thresh:   {threshold}")
    print()

    tensor_np, orig_w, orig_h = _preprocess_image(args.image, resolution)
    means = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    stds = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
    norm_np = (tensor_np - means) / stds

    # ── PyTorch ──────────────────────────────────────────────────────
    print("Loading PyTorch model...", end=" ", flush=True)
    import torch
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.config import ModelConfig, TrainConfig
    from rfdetr.models._defaults import MODEL_DEFAULTS
    from rfdetr.models.lwdetr import build_model

    mc = ModelConfig(
        encoder="dinov2_windowed_small",
        out_feature_indexes=list(cfg.out_feature_indexes),
        dec_layers=cfg.dec_layers,
        two_stage=cfg.two_stage,
        projector_scale=list(cfg.projector_scale),
        hidden_dim=cfg.hidden_dim,
        patch_size=cfg.patch_size,
        num_windows=cfg.num_windows,
        sa_nheads=cfg.sa_nheads,
        ca_nheads=cfg.ca_nheads,
        dec_n_points=cfg.dec_n_points,
        num_queries=cfg.num_queries,
        num_select=cfg.num_select,
        bbox_reparam=cfg.bbox_reparam,
        lite_refpoint_refine=cfg.lite_refpoint_refine,
        layer_norm=cfg.layer_norm,
        num_channels=cfg.num_channels,
        num_classes=cfg.num_classes,
        resolution=resolution,
        positional_encoding_size=cfg.positional_encoding_size,
        group_detr=1,
        segmentation_head=cfg.segmentation_head,
        mask_downsample_ratio=cfg.mask_downsample_ratio,
    )
    tc = TrainConfig(dataset_dir=".", output_dir=".")
    defaults = MODEL_DEFAULTS.__replace__(encoder_only=False, backbone_only=False)
    ns = _namespace_from_configs(mc, tc, defaults)
    pt_model = build_model(ns)
    pt_model.eval()

    state = torch.load(str(pth_path), map_location="cpu", weights_only=False)
    sd = state.get("state_dict", state.get("model", state))
    # Slice query embeddings: checkpoint has (nq * group_detr, ...) but model has (nq, ...)
    for key in ("refpoint_embed.weight", "query_feat.weight"):
        if key in sd and sd[key].shape[0] > cfg.num_queries:
            sd[key] = sd[key][: cfg.num_queries]
    pt_model.load_state_dict(sd, strict=False)
    print("ready")

    # Warmup
    with torch.no_grad():
        _ = pt_model(torch.from_numpy(norm_np))

    # Timed run
    t0 = time.perf_counter()
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(norm_np))
    pt_ms = (time.perf_counter() - t0) * 1000

    pt_logits = pt_out["pred_logits"].numpy()
    pt_boxes = pt_out["pred_boxes"].numpy()

    # ── MLX ───────────────────────────────────────────────────────────
    print("Loading MLX model...", end=" ", flush=True)
    import mlx.core as mx
    from rfdetr_mlx.convert import convert_checkpoint, load_weights_into_model
    from rfdetr_mlx.model import create_model

    if not sft_path.exists():
        print("converting...", end=" ", flush=True)
        convert_checkpoint(str(pth_path), str(sft_path), num_queries=cfg.num_queries)

    mlx_model = create_model(args.variant)
    load_weights_into_model(mlx_model, str(sft_path), strict=False)
    print("ready")

    # Warmup
    mx.eval(mlx_model(mx.array(tensor_np)))

    # Timed run
    t0 = time.perf_counter()
    mlx_out = mlx_model(mx.array(tensor_np))
    mx.eval(mlx_out["pred_logits"])
    mlx_ms = (time.perf_counter() - t0) * 1000

    mlx_logits = np.array(mlx_out["pred_logits"])
    mlx_boxes = np.array(mlx_out["pred_boxes"])

    # ── Compute diffs ────────────────────────────────────────────────
    logit_diff = np.abs(pt_logits - mlx_logits).max()
    box_diff = np.abs(pt_boxes - mlx_boxes).max()

    # ── Top-K detections ─────────────────────────────────────────────
    pt_scores = 1.0 / (1.0 + np.exp(-pt_logits[0]))  # sigmoid
    mlx_scores = 1.0 / (1.0 + np.exp(-mlx_logits[0]))

    pt_flat = pt_scores.reshape(-1)
    mlx_flat = mlx_scores.reshape(-1)

    pt_topk_idx = np.argsort(pt_flat)[::-1][:max_det]
    mlx_topk_idx = np.argsort(mlx_flat)[::-1][:max_det]

    num_cls = pt_logits.shape[-1]

    def extract_dets(scores_2d, boxes_3d, topk_idx):
        dets = []
        seen = set()
        for idx in topk_idx:
            score = scores_2d.flat[idx]
            b_idx = idx // num_cls
            label = idx % num_cls
            if b_idx in seen:
                continue
            seen.add(b_idx)
            cx, cy, w_box, h_box = boxes_3d[0, b_idx]
            x0 = (cx - w_box / 2) * orig_w
            y0 = (cy - h_box / 2) * orig_h
            x1 = (cx + w_box / 2) * orig_w
            y1 = (cy + h_box / 2) * orig_h
            dets.append({"score": float(score), "label": int(label),
                         "box": f"({int(x0)},{int(y0)})-({int(x1)},{int(y1)})",
                         "box_raw": [cx - w_box/2, cy - h_box/2, cx + w_box/2, cy + h_box/2]})
        return dets

    pt_all = extract_dets(pt_scores, pt_boxes, pt_topk_idx)
    mlx_all = extract_dets(mlx_scores, mlx_boxes, mlx_topk_idx)

    # Table: filter by threshold
    pt_dets = [d for d in pt_all if d["score"] >= threshold]
    mlx_dets = [d for d in mlx_all if d["score"] >= threshold]

    # Visual: show same number of top detections on both sides
    vis_n = min(max_det, len(pt_all), len(mlx_all))
    pt_vis = pt_all[:vis_n]
    mlx_vis = mlx_all[:vis_n]

    # ── Print results ────────────────────────────────────────────────
    label_w = 14
    print()
    print(f"  {'#':>3s}  {'Score':>6s}  {'Class':>{label_w}s}  {'Box (xyxy)':>22s}     {'#':>3s}  {'Score':>6s}  {'Class':>{label_w}s}  {'Box (xyxy)':>22s}")
    print(f"  {'─'*3}  {'─'*6}  {'─'*label_w}  {'─'*22}     {'─'*3}  {'─'*6}  {'─'*label_w}  {'─'*22}")
    print(f"  {'PyTorch':>{3+2+6+2+label_w+2+22}s}     {'MLX':>{3+2+6+2+label_w+2+22}s}")
    print()

    for i in range(max(len(pt_dets), len(mlx_dets))):
        pt_str = ""
        mlx_str = ""
        if i < len(pt_dets):
            d = pt_dets[i]
            pt_str = f"{i+1:3d}  {d['score']:6.4f}  {_class_name(d['label']):{label_w}s}  {d['box']}"
        if i < len(mlx_dets):
            d = mlx_dets[i]
            mlx_str = f"{i+1:3d}  {d['score']:6.4f}  {_class_name(d['label']):{label_w}s}  {d['box']}"
        if pt_str or mlx_str:
            print(f"  {pt_str:<54s}    {mlx_str}")

    # ── Timing ───────────────────────────────────────────────────────
    print(f"\n{'Latency:':>12s}  {pt_ms:6.1f} ms (PyTorch)  │  {mlx_ms:6.1f} ms (MLX)")
    if pt_ms > 0:
        speedup = pt_ms / mlx_ms if mlx_ms > 0 else float("inf")
        print(f"{'Speedup:':>12s}  {'—':>6s}            │  {speedup:5.1f}x faster on MLX")

    # ── Numerical diff ───────────────────────────────────────────────
    print(f"\n{'Logit diff:':>12s}  {logit_diff:.4f}")
    print(f"{'Box diff:':>12s}    {box_diff:.4f}")

    # ── Visual comparison ────────────────────────────────────────────
    save_path = args.save_output
    if not args.no_display or save_path:
        _draw_comparison(args.image, pt_vis, mlx_vis, resolution, output_path=save_path)


if __name__ == "__main__":
    main()
