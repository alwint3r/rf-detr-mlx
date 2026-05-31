# RF-DETR MLX

Native Apple Silicon inference for [RF-DETR](https://github.com/roboflow/rf-detr) — real-time object detection using [MLX](https://github.com/ml-explore/mlx).

## Quick Start

```bash
# Install
pip install rfdetr-mlx

# Download and convert weights (one-time)
python examples/download_weights.py rf-detr-nano
python -m rfdetr_mlx.convert ~/.roboflow/models/rf-detr-nano.pth

# Run live camera detection
python examples/live_camera.py

# Or point to a pre-converted safetensors file
python examples/live_camera.py --safetensors ./rf-detr-nano.safetensors

# Compare against PyTorch
python examples/compare_models.py photo.jpg
```

## Supported Variants

*Latencies measured on M3 Max 36 GB, single-inference mean over 50 runs after warmup.*

| Variant | Resolution | Backbone | Dec Layers | Latency |
|---------|-----------|----------|:----------:|--------:|
| Nano | 384×384 | ViT-S/16 | 2 | 8.8 ms |
| Small | 512×512 | ViT-S/16 | 3 | 12.6 ms |
| Medium | 576×576 | ViT-S/16 | 4 | 15.9 ms |
| Large | 704×704 | ViT-S/16 | 4 | 21.4 ms |
| Base | 560×560 | ViT-S/14 | 3 | 16.2 ms |

## API

```python
from rfdetr_mlx.model import create_model
from rfdetr_mlx.convert import load_weights_into_model

# Create and load
model = create_model("rf-detr-nano")
load_weights_into_model(model, "rf-detr-nano.safetensors")

# Run inference
import mlx.core as mx
image = mx.array(...)  # (B, 3, H, W) in [0, 1]
results = model.predict(image)  # list[dict] with scores, labels, boxes
```

## Converting PyTorch Checkpoints

```bash
python -m rfdetr_mlx.convert rf-detr-nano.pth rf-detr-nano.safetensors
```

## License

Apache 2.0 — see [LICENSE](LICENSE).  
Copyright (c) 2025 Roboflow. All Rights Reserved.
