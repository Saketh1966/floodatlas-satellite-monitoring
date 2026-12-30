# FloodAtlas — Satellite Flood Monitoring

> [!IMPORTANT]
> **Research Prototype Only:** FloodAtlas performs experimental Sentinel-1 flood extent mapping on a bounded subset of **Sen1Floods11** (`114 / 446` hand-labeled chips). It is **not** intended for emergency dispatch, evacuation routing, or navigation guidance.

## Overview
FloodAtlas ingests Sentinel-1 GRD (`VV`, `VH`), hand-labeled flood masks (`LabelHand`), and JRC permanent water layers (`JRCWaterHand`) from **Sen1Floods11 v1.1**, verifies CRS, NoData masking, and zero spatial/event overlap across splits using `Rasterio` + `GeoPandas` + `Shapely`, trains a `CompactUNet` and `DeepLabV3-MobileNetV3` against a calibrated Sentinel-1 VH backscatter threshold baseline strictly on disjoint flood events, and serves tiled inference (`256×256`), Shannon-entropy uncertainty maps, `EPSG:6933` equal-area summaries (`km²`), operator review workflows, and `EPSG:4326` GeoJSON vector exports through FastAPI and an interactive geospatial viewer.

## Architecture & Dataflow
```mermaid
flowchart LR
    TIF["Sen1Floods11 GeoTIFFs<br/>(S1Hand VV/VH, LabelHand, JRC)"] --> ING["Rasterio & GeoPandas Ingest<br/>(CRS check, NoData -1 mask, SHA-256)"]
    ING --> SPLIT["Event-Grouped Disjoint Splits<br/>(Train: 60 | Val: 24 | Held-Out Test: 30)"]
    SPLIT --> MOD["S1 Threshold vs Compact U-Net vs DeepLabV3<br/>(Train-only scaler, masked BCE+Dice)"]
    MOD --> INF["256x256 Tiled Inference<br/>(Probabilities + Entropy + JRC FP Audit)"]
    INF --> GEO["EPSG:6933 Equal-Area km2<br/>& Polygonized GeoJSON Export"]
    GEO --> UI["FastAPI + Interactive Geo-Viewer<br/>(Layer Toggles & Review Queue)"]
```

## Quickstart & Setup
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

1. **Download bounded event-grouped subset** (`114` chips = `342` GeoTIFFs from public GCS `sen1floods11/v1.1`):
   ```bash
   python scripts/download_subset.py
   ```
2. **Validate GeoTIFFs, verify zero spatial/event overlap, and generate data card**:
   ```bash
   python scripts/ingest.py
   ```
3. **Train models & freeze validation thresholds**:
   ```bash
   python scripts/train.py
   ```
4. **Evaluate on untouched held-out `Bolivia` + `Spain` flood events**:
   ```bash
   python scripts/benchmark.py
   ```
5. **Start API & interactive map viewer**:
   ```bash
   uvicorn source.floodatlas.api:app --host 127.0.0.1 --port 8000
   ```

## Event-Grouped Splits & Subset Scope
- **Train (60 chips, 229 tiles of `256×256`)**: `India` (15), `USA` (15), `Ghana` (15), `Paraguay` (15).
- **Validation (24 chips, 95 tiles)**: `Pakistan` (12), `Nigeria` (12) — threshold/checkpoint selection only.
- **Event-Held-Out Test (30 chips, 120 tiles)**: `Bolivia` (15), `Spain` (15) — completely unseen geographic flood events.
- **Leakage Verification**: `0` shared flood events and `0` intersecting bounding-box pairs across splits.

## CPU Benchmark Results (Event-Held-Out Bolivia & Spain, N=30 Chips)
| Model | IoU | Dice | Precision | Recall | Perm-Water FP Rate | Mean Area Error / Chip | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s1_threshold` (`-24.0 dB`) | 0.6060 | 0.7547 | 0.8271 | 0.6940 | 14.91% | 0.852 km² | 7.1 / 8.2 ms |
| `unet` (`CompactUNet`, 8 ep) | **0.7105** | **0.8308** | **0.8542** | **0.8086** | 43.59% | **0.508 km²** | 107.3 / 129.8 ms |
| `deeplab` (`MobileNetV3`, 4 ep, no pretrain) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00% | 2.992 km² | 94.8 / 101.4 ms |

- **Per-Event U-Net Breakdown**: `Bolivia` IoU `0.6571` (`43.56` true vs `34.66 km²` pred) vs `s1_threshold` `0.5000`; `Spain` IoU `0.7482` (`46.21` true vs `49.10 km²` pred) vs `s1_threshold` `0.6790`.
- **DeepLab Note**: Random-initialized `DeepLabV3-MobileNetV3` (`weights=None`, 4 epochs on CPU over 229 tiles) collapsed to background predictions in `eval()` mode; reported honestly without fabrication.

## Dashboard Preview
![FloodAtlas Dashboard](reports/ui_dashboard.png)

## Limitations & Artifacts
- **Subset Scope**: Evaluates 30 held-out chips across 2 events (`Bolivia`, `Spain`), not the full 446-chip Sen1Floods11 dataset.
- **Permanent Water Overlap**: `LabelHand` marks all surface water; U-Net shows higher false positive expansion (`43.59%`) onto seasonally dry JRC permanent-water pixels than raw `-24.0 dB` thresholding (`14.91%`).
- Reports: [data_card.md](reports/data_card.md), [benchmark.md](reports/benchmark.md), [benchmark.json](reports/benchmark.json), [test_results.txt](reports/test_results.txt), [CV_EVIDENCE.md](reports/CV_EVIDENCE.md)
