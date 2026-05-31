#!/usr/bin/env python3
# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Real-time object detection from webcam using RF-DETR on Apple Silicon.

Usage::

    python examples/live_camera.py                          # default: rf-detr-nano, camera 0
    python examples/live_camera.py --variant rf-detr-small  # bigger model
    python examples/live_camera.py --camera 1               # use second camera
    python examples/live_camera.py --threshold 0.4          # confidence cutoff
    python examples/live_camera.py --video my_video.mp4     # process a video file
    python examples/live_camera.py --safetensors ./rf-detr-nano.safetensors  # pre-converted weights

Controls while running::

    q / ESC        Quit
    t              Toggle confidence threshold display
    f              Toggle FPS overlay

Dependencies::

    pip install opencv-python pillow numpy
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

# ---------------------------------------------------------------------------
# COCO class names (90 classes, zero-indexed matching RF-DETR output)
# ---------------------------------------------------------------------------

# COCO class names indexed by model output label (0 = background, 1-90 = COCO IDs)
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

# Dense array indexed directly by model label [0..90]
COCO_CLASS_NAMES: list[str | None] = [
    _COCO_RAW.get(i) for i in range(91)
]

# ---------------------------------------------------------------------------
# Colour palette for bounding boxes
# ---------------------------------------------------------------------------

_PALETTE: list[tuple[int, int, int]] = [
    (220, 20, 60), (119, 11, 32), (0, 0, 142), (0, 0, 230),
    (106, 0, 228), (0, 60, 100), (0, 80, 100), (0, 0, 70),
    (0, 0, 192), (250, 170, 30), (100, 170, 30), (220, 220, 0),
    (175, 116, 175), (250, 0, 30), (165, 42, 42), (255, 77, 255),
    (0, 226, 252), (182, 182, 255), (0, 82, 0), (120, 166, 157),
]


def _class_colour(cls_id: int) -> tuple[int, int, int]:
    return _PALETTE[cls_id % len(_PALETTE)]


# ---------------------------------------------------------------------------
# Frame processor
# ---------------------------------------------------------------------------


class LiveDetector:
    """Wraps the MLX model and handles frame preprocessing + result rendering."""

    def __init__(
        self,
        variant: str = "rf-detr-nano",
        weights_dir: str | None = None,
        safetensors_path: str | None = None,
        confidence_threshold: float = 0.25,
    ) -> None:
        self.confidence_threshold = confidence_threshold

        # Build model and load weights
        print(f"Loading {variant}...", end=" ", flush=True)
        from rfdetr_mlx.model import create_model
        from rfdetr_mlx.convert import load_weights_into_model
        from rfdetr_mlx.variant_configs import VariantConfig

        cfg = VariantConfig.get(variant)
        self.model = create_model(variant)
        self._resolution = self.model.config.resolution
        self._num_classes = self.model.config.num_classes

        # Resolve safetensors path: explicit arg takes priority,
        # otherwise look in the weights directory alongside the .pth
        if safetensors_path:
            self._weights_path = Path(safetensors_path)
        else:
            if weights_dir is None:
                weights_dir = os.path.expanduser("~/.roboflow/models")
            weight_filename = cfg.pretrain_weights or f"{variant}.pth"
            self._weights_path = Path(weights_dir) / Path(weight_filename).with_suffix(".safetensors")

        if not self._weights_path.exists():
            print(f"\nERROR: converted weights not found at {self._weights_path}", file=sys.stderr)
            print(f"Convert them first:  python -m rfdetr_mlx.convert <checkpoint.pth> {self._weights_path}", file=sys.stderr)
            print(f"Or download + convert:  python examples/download_weights.py {variant} && python -m rfdetr_mlx.convert ...", file=sys.stderr)
            sys.exit(1)

        load_weights_into_model(self.model, str(self._weights_path), strict=False)
        print("ready ✓")

    def preprocess(self, frame_bgr: np.ndarray) -> mx.array:
        """Convert an OpenCV BGR frame (H, W, 3) to a model-ready tensor (1, 3, H, W)."""
        # BGR → RGB
        frame_rgb = frame_bgr[..., ::-1]

        # Resize to model resolution
        import cv2  # noqa: delayed import — checked at script entry
        resized = cv2.resize(frame_rgb, (self._resolution, self._resolution), interpolation=cv2.INTER_LINEAR)

        # Normalise to [0, 1] and convert to NCHW
        tensor = mx.array(resized.astype(np.float32) / 255.0)
        tensor = mx.expand_dims(mx.transpose(tensor, (2, 0, 1)), 0)
        return tensor

    def detect(self, tensor: mx.array) -> list[dict]:
        """Run inference and return detections above the confidence threshold."""
        results = self.model.predict(tensor)
        dets = results[0]

        scores = np.array(dets["scores"])
        labels = np.array(dets["labels"]).astype(int)
        boxes = np.array(dets["boxes"])

        # Filter by confidence
        keep = scores >= self.confidence_threshold
        return [
            {
                "score": float(scores[i]),
                "label": int(labels[i]),
                "box": boxes[i].tolist(),
            }
            for i in np.where(keep)[0]
        ]

    def draw(self, frame_bgr: np.ndarray, detections: list[dict], show_fps: float | None = None) -> np.ndarray:
        """Draw bounding boxes and labels on a BGR frame (in-place)."""
        import cv2

        h, w = frame_bgr.shape[:2]
        scale_x = w / self._resolution
        scale_y = h / self._resolution

        for det in detections:
            x0, y0, x1, y1 = det["box"]
            x0 = int(x0 * scale_x)
            y0 = int(y0 * scale_y)
            x1 = int(x1 * scale_x)
            y1 = int(y1 * scale_y)

            cls_id = det["label"]
            score = det["score"]
            colour = _class_colour(cls_id)

            if 0 <= cls_id < len(COCO_CLASS_NAMES) and COCO_CLASS_NAMES[cls_id]:
                label_str = f"{COCO_CLASS_NAMES[cls_id]}: {score:.2f}"
            else:
                label_str = f"cls {cls_id}: {score:.2f}"

            # Bounding box
            cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), colour, 2)

            # Label background
            (tw, th), baseline = cv2.getTextSize(label_str, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame_bgr, (x0, max(y0 - th - 4, 0)), (x0 + tw + 4, y0), colour, -1)

            # Label text
            cv2.putText(frame_bgr, label_str, (x0 + 2, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # FPS overlay
        if show_fps is not None:
            fps_str = f"FPS: {show_fps:.1f}"
            cv2.putText(frame_bgr, fps_str, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        return frame_bgr


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def main() -> None:
    # Ensure OpenCV is available before anything else
    try:
        import cv2  # noqa: F401
    except ImportError:
        print("OpenCV (cv2) is required.  Install it with:  pip install opencv-python", file=sys.stderr)
        sys.exit(1)

    import cv2  # re-import for actual use

    parser = argparse.ArgumentParser(description="Real-time object detection with RF-DETR (MLX)")
    parser.add_argument("--variant", default="rf-detr-nano", help="Model variant (default: rf-detr-nano)")
    parser.add_argument("--camera", type=int, default=0, help="Camera device index (default: 0)")
    parser.add_argument("--video", default=None, help="Video file path (overrides camera)")
    parser.add_argument("--threshold", type=float, default=0.25, help="Confidence threshold (default: 0.25)")
    parser.add_argument("--weights-dir", default=None, help="Directory for model weights (default: ~/.roboflow/models)")
    parser.add_argument("--safetensors", default=None, help="Path to pre-converted .safetensors file (overrides --weights-dir)")
    args = parser.parse_args()

    # ── Open capture ─────────────────────────────────────────────────
    if args.video:
        cap = cv2.VideoCapture(args.video)
        source = args.video
    else:
        cap = cv2.VideoCapture(args.camera)
        source = f"camera {args.camera}"

    if not cap.isOpened():
        print(f"ERROR: could not open {source}", file=sys.stderr)
        sys.exit(1)

    # ── Build detector ──────────────────────────────────────────────
    detector = LiveDetector(
        variant=args.variant,
        weights_dir=args.weights_dir,
        safetensors_path=args.safetensors,
        confidence_threshold=args.threshold,
    )

    # ── UI state ────────────────────────────────────────────────────
    show_fps = True
    fps_history: list[float] = []

    print(f"\nLive detection running.  Press 'q' or ESC to quit.\n")
    print(f"  Model:   {args.variant} @ {detector._resolution}px")
    print(f"  Source:  {source}")
    print(f"  Thresh:  {args.threshold}")
    print(f"  Keys:    q/ESC=quit  t=toggle threshold  f=toggle FPS\n")

    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("End of stream.")
                break

            t0 = time.perf_counter()

            # Inference
            tensor = detector.preprocess(frame)
            detections = detector.detect(tensor)

            t1 = time.perf_counter()
            elapsed = t1 - t0

            # Smooth FPS counter
            fps_history.append(1.0 / elapsed if elapsed > 0 else 0)
            if len(fps_history) > 30:
                fps_history.pop(0)
            fps = sum(fps_history) / len(fps_history)

            # Draw
            frame = detector.draw(frame, detections, show_fps=fps if show_fps else None)

            # Display
            cv2.imshow("RF-DETR Live", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:  # q or ESC
                break
            elif key == ord("f"):
                show_fps = not show_fps
            elif key == ord("t"):
                # Cycle threshold: 0.05, 0.1, 0.25, 0.5, 0.75
                thresholds = [0.05, 0.1, 0.25, 0.5, 0.75]
                current = detector.confidence_threshold
                idx = thresholds.index(current) if current in thresholds else -1
                detector.confidence_threshold = thresholds[(idx + 1) % len(thresholds)]
                print(f"Threshold: {detector.confidence_threshold:.2f}")

            frame_count += 1

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"\nDone.  Processed {frame_count} frames.")


if __name__ == "__main__":
    main()
