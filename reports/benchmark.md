# FloodAtlas Event-Held-Out Benchmark Report

- **Scope**: Bounded CPU experiment on Sen1Floods11 (`60` train chips / `24` val chips / `30` held-out test chips from unseen flood events `Bolivia` and `Spain`).
- **Leakage Controls**: Zero event overlap and zero spatial bounding-box overlap between train, validation, and test; `LabelHand == -1` NoData and invalid S1 pixels strictly masked in loss and evaluation.

## Held-Out Test Comparison (Identical 30 Chips = 120 Tiles of 256x256, CPU)
| Model | IoU | Dice | Precision | Recall | Perm-Water FP Rate | Mean Area Error / Chip | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s1_threshold` | 0.6060 | 0.7547 | 0.8271 | 0.6940 | 14.91% | 0.852 km^2 | 7.1 / 8.2 ms |
| `unet` | 0.7105 | 0.8308 | 0.8542 | 0.8086 | 43.59% | 0.508 km^2 | 107.3 / 129.8 ms |
| `deeplab` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00% | 2.992 km^2 | 94.8 / 101.4 ms |

## Per-Event Breakdown (Held-Out Bolivia & Spain)
| Model | Event (Chips) | IoU | Dice | Precision | Recall | True vs Pred Area (EPSG:6933) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `s1_threshold` | `Bolivia` (15) | 0.5000 | 0.6667 | 0.8783 | 0.5372 | 43.56 vs 26.65 km^2 |
| `s1_threshold` | `Spain` (15) | 0.6790 | 0.8088 | 0.8034 | 0.8143 | 46.21 vs 46.84 km^2 |
| `unet` | `Bolivia` (15) | 0.6571 | 0.7931 | 0.8949 | 0.7120 | 43.56 vs 34.66 km^2 |
| `unet` | `Spain` (15) | 0.7482 | 0.8560 | 0.8308 | 0.8828 | 46.21 vs 49.10 km^2 |
| `deeplab` | `Bolivia` (15) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 43.56 vs 0.00 km^2 |
| `deeplab` | `Spain` (15) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 46.21 vs 0.00 km^2 |
