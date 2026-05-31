# ------------------------------------------------------------------------
# rfdetr_mlx — RF-DETR port for Apple Silicon via MLX
# Copyright (c) 2025 Roboflow. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 [see LICENSE for details]
# ------------------------------------------------------------------------
"""Phase 7 — parity and integration tests.

Run with: ``source .venv-mlx/bin/activate && pytest rfdetr_mlx/tests/test_phase7.py -v -c /dev/null``
"""

from __future__ import annotations

import os
import tempfile
import time

import mlx.core as mx
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="PyTorch not installed — skipping parity tests")

from rfdetr_mlx.convert import convert_checkpoint, load_weights_into_model
from rfdetr_mlx.model import RFDETRModel, create_model
from rfdetr_mlx.variant_configs import VARIANT_CONFIGS, VariantConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_torch(arr: mx.array) -> torch.Tensor:
    return torch.from_numpy(np.array(arr))


def _to_mlx(t: torch.Tensor) -> mx.array:
    return mx.array(t.numpy())


# ---------------------------------------------------------------------------
# 1. Smoke test every variant
# ---------------------------------------------------------------------------

ALL_VARIANTS = list(VARIANT_CONFIGS)


@pytest.mark.parametrize("name", ALL_VARIANTS)
def test_variant_create_and_forward(name: str) -> None:
    """Every registered variant can be instantiated and run forward."""
    cfg = VariantConfig.get(name)
    model = create_model(name)
    x = mx.random.uniform(shape=(1, cfg.num_channels, cfg.resolution, cfg.resolution))
    out = model(x)
    assert out["pred_logits"].shape == (1, cfg.num_queries, cfg.num_classes + 1)
    assert out["pred_boxes"].shape == (1, cfg.num_queries, 4)


@pytest.mark.parametrize("name", ALL_VARIANTS)
def test_variant_predict(name: str) -> None:
    """Every variant can run prediction end-to-end."""
    cfg = VariantConfig.get(name)
    model = create_model(name)
    x = mx.random.uniform(shape=(1, cfg.num_channels, cfg.resolution, cfg.resolution))
    results = model.predict(x)
    assert len(results) == 1
    r = results[0]
    assert r["scores"].shape == (cfg.num_select,)
    assert r["labels"].shape == (cfg.num_select,)
    assert r["boxes"].shape == (cfg.num_select, 4)


@pytest.mark.parametrize("name", ALL_VARIANTS)
def test_variant_batch_predict(name: str) -> None:
    """Every variant handles batch inference."""
    cfg = VariantConfig.get(name)
    model = create_model(name)
    x = mx.random.uniform(shape=(2, cfg.num_channels, cfg.resolution, cfg.resolution))
    results = model.predict(x)
    assert len(results) == 2
    for r in results:
        assert r["boxes"].shape == (cfg.num_select, 4)


# ---------------------------------------------------------------------------
# 2. Output validity
# ---------------------------------------------------------------------------


def test_output_boxes_in_range() -> None:
    """Bounding boxes should be clamped to reasonable ranges."""
    model = create_model("rf-detr-nano")
    x = mx.random.uniform(shape=(4, 3, 384, 384))
    out = model(x)

    boxes = np.array(out["pred_boxes"])
    assert np.all(boxes >= -0.1), f"boxes out of range low: {boxes.min()}"
    assert np.all(boxes <= 1.1), f"boxes out of range high: {boxes.max()}"
    # cx, cy in roughly [0, 1]; w, h in [0, ~0.5]
    assert np.all(boxes[..., :2] >= -0.1), "centers out of range"


def test_output_scores_in_range() -> None:
    """Scores after sigmoid should be in [0, 1]."""
    model = create_model("rf-detr-nano")
    x = mx.random.uniform(shape=(4, 3, 384, 384))
    results = model.predict(x)
    for r in results:
        scores = np.array(r["scores"])
        assert np.all(scores >= 0.0), f"scores < 0: {scores.min()}"
        assert np.all(scores <= 1.0), f"scores > 1: {scores.max()}"


# ---------------------------------------------------------------------------
# 3. Weight conversion round-trip
# ---------------------------------------------------------------------------

DETECTION_VARIANTS = [
    "rf-detr-nano",
    "rf-detr-small",
    "rf-detr-medium",
    "rf-detr-large",
    "rf-detr-base",
]


@pytest.mark.parametrize("name", DETECTION_VARIANTS)
def test_weight_conversion_roundtrip(name: str) -> None:
    """Create PT model → convert → load into MLX → forward pass works."""
    from rfdetr._namespace import _namespace_from_configs
    from rfdetr.config import ModelConfig, TrainConfig
    from rfdetr.models._defaults import MODEL_DEFAULTS
    from rfdetr.models.lwdetr import build_model

    # Build matching PT model
    cfg = VariantConfig.get(name)
    mc = _build_model_config(cfg)
    tc = TrainConfig(dataset_dir=".", output_dir=".")
    defaults = MODEL_DEFAULTS.__replace__(encoder_only=False, backbone_only=False)
    ns = _namespace_from_configs(mc, tc, defaults)
    pt_model = build_model(ns)
    pt_model.eval()

    with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
        pth_path = f.name
        torch.save({"state_dict": pt_model.state_dict()}, pth_path)
    safetensors_path = pth_path.replace(".pth", ".safetensors")

    try:
        # Convert
        convert_checkpoint(pth_path, safetensors_path, num_queries=cfg.num_queries)

        # Load
        mlx_model = create_model(name)
        missing = load_weights_into_model(mlx_model, safetensors_path, strict=False)
        assert len(missing) == 0, f"Missing keys: {missing}"

        # Forward
        x = mx.random.uniform(shape=(1, cfg.num_channels, cfg.resolution, cfg.resolution))
        out = mlx_model(x)
        assert out["pred_logits"].shape == (1, cfg.num_queries, cfg.num_classes + 1)
        assert out["pred_boxes"].shape == (1, cfg.num_queries, 4)

        # Predict
        results = mlx_model.predict(x)
        assert len(results) == 1
    finally:
        os.unlink(pth_path)
        if os.path.exists(safetensors_path):
            os.unlink(safetensors_path)


def _build_model_config(cfg: VariantConfig) -> ModelConfig:
    """Build a PyTorch ModelConfig from a VariantConfig."""
    from rfdetr.config import ModelConfig

    return ModelConfig(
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
        resolution=cfg.resolution,
        positional_encoding_size=cfg.positional_encoding_size,
        group_detr=1,  # inference mode
        segmentation_head=cfg.segmentation_head,
        mask_downsample_ratio=cfg.mask_downsample_ratio,
    )


# ---------------------------------------------------------------------------
# 4. Determinism
# ---------------------------------------------------------------------------


def test_deterministic_forward() -> None:
    """Same input → same output (no dropout in eval mode)."""
    model = create_model("rf-detr-nano")
    x = mx.random.uniform(shape=(1, 3, 384, 384))

    out1 = model(x)
    out2 = model(x)

    logits1 = np.array(out1["pred_logits"])
    logits2 = np.array(out2["pred_logits"])
    assert np.allclose(logits1, logits2, rtol=0, atol=0), "non-deterministic!"


def test_deterministic_predict() -> None:
    """Same input → same predictions."""
    model = create_model("rf-detr-nano")
    x = mx.random.uniform(shape=(1, 3, 384, 384))

    r1 = model.predict(x)
    r2 = model.predict(x)

    for key in ("scores", "labels", "boxes"):
        assert np.allclose(
            np.array(r1[0][key]), np.array(r2[0][key]), rtol=0, atol=0
        ), f"{key} non-deterministic!"


# ---------------------------------------------------------------------------
# 5. Performance benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_benchmark_nano() -> None:
    """Benchmark Nano variant for a few forward passes."""
    model = create_model("rf-detr-nano")
    x = mx.random.uniform(shape=(1, 3, 384, 384))

    # Warmup
    for _ in range(3):
        model(x)

    # Timed
    mx.eval(model(x))  # Force sync
    times = []
    for _ in range(10):
        t0 = time.perf_counter()
        mx.eval(model(x))
        times.append(time.perf_counter() - t0)

    avg_ms = np.mean(times) * 1000
    print(f"\n  Nano avg latency: {avg_ms:.1f} ms")

    # Check memory
    peak_mb = mx.get_peak_memory() / 1e6
    print(f"  Nano peak memory: {peak_mb:.1f} MB")


@pytest.mark.slow
def test_benchmark_large() -> None:
    """Benchmark Large variant."""
    model = create_model("rf-detr-large")
    x = mx.random.uniform(shape=(1, 3, 704, 704))

    for _ in range(2):
        model(x)

    t0 = time.perf_counter()
    mx.eval(model(x))
    elapsed = time.perf_counter() - t0
    print(f"\n  Large latency: {elapsed * 1000:.1f} ms")

    peak_mb = mx.get_peak_memory() / 1e6
    print(f"  Large peak memory: {peak_mb:.1f} MB")


# ---------------------------------------------------------------------------
# 6. Component-level parity (regression)
# ---------------------------------------------------------------------------


def test_grid_sample_parity_regression() -> None:
    """Quick regression: grid_sample still matches PyTorch."""
    from rfdetr_mlx.utils.grid_sample import bilinear_grid_sample

    B, C, H, W = 2, 3, 8, 8
    out_h, out_w = 4, 4
    input_t = torch.randn(B, C, H, W)
    grid_t = torch.rand(B, out_h, out_w, 2) * 3 - 1.5

    expected = torch.nn.functional.grid_sample(
        input_t, grid_t, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    actual = bilinear_grid_sample(_to_mlx(input_t), _to_mlx(grid_t))

    assert np.allclose(np.array(actual), expected.numpy(), rtol=1e-4, atol=1e-4)


def test_sine_embed_parity_regression() -> None:
    """Quick regression: sine embed matches PyTorch."""
    from rfdetr_mlx.utils.position_encoding import gen_sineembed_for_position
    from rfdetr.models.transformer import gen_sineembed_for_position as pt_sine

    pos = torch.rand(10, 2, 2)
    expected = pt_sine(pos, dim=128)
    actual = gen_sineembed_for_position(_to_mlx(pos), dim=128)

    assert np.allclose(np.array(actual), expected.numpy(), rtol=1e-5, atol=1e-5)


def test_box_ops_parity_regression() -> None:
    """Quick regression: box ops match PyTorch."""
    from rfdetr_mlx.utils.box_ops import box_cxcywh_to_xyxy
    from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy as pt_box

    t = torch.rand(5, 4)
    expected = pt_box(t)
    actual = box_cxcywh_to_xyxy(_to_mlx(t))

    assert np.allclose(np.array(actual), expected.numpy(), rtol=1e-5, atol=1e-5)
