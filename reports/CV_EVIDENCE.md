# CV Evidence Report — FloodAtlas

- **Project Title**: FloodAtlas — Satellite Flood Monitoring
- **Status**: `COMPLETE` (Bounded CPU Event-Held-Out Experiment)
- **Repository URL**: `https://github.com/Saketh1966/floodatlas-satellite-monitoring` (Private)
- **Implementation Commit Hash**: `75066c4a8b76c931416f829bcb2fb88c05a6568e`
- **Date**: `2026-12-30`

## 1. Title & One-Line Overview (For CV)
- **Title**: FloodAtlas — Sentinel-1 Tiled Flood Segmentation & Geospatial Provenance Platform
- **Overview**: End-to-end GeoTIFF ingestion, event-disjoint U-Net vs Sentinel-1 thresholding evaluation, `EPSG:6933` projected area summaries, Shannon-entropy uncertainty overlays, GeoJSON vector export, and review queue on Sen1Floods11.

## 2. Candidate One-Line CV Bullets (<= 115 chars each)
1. `Built FloodAtlas on 114 Sen1Floods11 GeoTIFFs (0 spatial overlap); Compact U-Net hit 0.711 IoU vs 0.606 S1 baseline.` *(114 chars)*
2. `Implemented 256x256 tiled inference, Shannon uncertainty maps, EPSG:6933 km2 area summaries, and GeoJSON vector export.` *(115 chars)*
3. `Delivered FastAPI geo-viewer, JRC permanent-water FP audit, and idempotent review queue; 3/3 pytest & UI checks pass.` *(115 chars)*

## 3. Dataset Provenance, License & Sample Counts
- **Dataset**: Sen1Floods11 v1.1 (`https://github.com/cloudtostreet/Sen1Floods11`, GCS `https://storage.googleapis.com/sen1floods11/v1.1`)
- **License**: Copernicus Sentinel-1 open data; Cloud to Street STAC metadata marks `license="proprietary"` (Bonafilia et al., CVPRW 2020 research use; raw GeoTIFFs stored locally only and gitignored).
- **Bounded Subset Used**: `114` of `446` hand-labeled chips (`342` GeoTIFFs: `S1Hand`, `LabelHand`, `JRCWaterHand`, `512×512`, `EPSG:4326`), `0` skipped (`reports/data_card.md`, `reports/ingest_audit.json`).
- **Observed vs Synthetic Distinction**: All training, validation, held-out evaluation (`30` chips = `120` `256×256` tiles), and Playwright UI verification (`Spain_5923267`) used **real observed Sen1Floods11 GeoTIFFs**. Unit tests in `tests/test_floodatlas.py` use synthetic 64×64 GeoTIFF fixtures for projection, NoData, and spatial-overlap edge cases.

## 4. Human Contribution vs AI-Assisted Development
- **Development Mode**: AI-assisted implementation and evaluation via Antigravity under user specification (`Saketh1966` build contract). Reproducible locally via `scripts/download_subset.py`, `scripts/ingest.py`, `scripts/train.py`, `scripts/benchmark.py`, and `scripts/smoke_e2e.py`.

## 5. Event-Grouped Splits & Leakage Controls
- **Train (`60` chips, `229` tiles of `256×256`)**: `India` (15), `USA` (15), `Ghana` (15), `Paraguay` (15) — `1,192.10 km²` valid, `105.59 km²` observed water. `S1ChannelScaler` fit strictly here (`source/floodatlas/models.py#L46-L70`).
- **Validation (`24` chips, `95` tiles)**: `Pakistan` (12), `Nigeria` (12) — `460.71 km²` valid, `52.04 km²` water; checkpoint & threshold selection strictly here.
- **Event-Held-Out Test (`30` chips, `120` tiles)**: `Bolivia` (15), `Spain` (15) — `570.61 km²` valid, `89.77 km²` water.
- **Leakage Checks (`source/floodatlas/ingest.py#L84-L110`)**: `event_overlap_count = 0`, `spatial_overlap_pairs = 0` verified via `GeoPandas` + `Shapely`. Invalid pixels (`LabelHand == -1` or non-finite S1) strictly masked in loss and evaluation.

## 6. Model Architecture, Training & Hardware
- **Hardware**: 16 logical CPUs, 16.42 GB RAM, CPU PyTorch `2.16.0` / Torchvision `0.29.2`, Python `3.12.1`, `seed=42`.
- **Models Compared**:
  1. `s1_threshold`: VH backscatter threshold swept on validation (`-24.0 dB` selected, val IoU `0.3997`)
  2. `unet`: `CompactUNet` (`base=16`, 3-stage encoder-decoder, masked 50% BCE + 50% SoftDice, `AdamW lr=0.0015`, `8` epochs in `167.99s`, val threshold `0.60`, best val IoU `0.5236`)
  3. `deeplab`: `deeplabv3_mobilenet_v3_large(weights=None)` (`4` epochs in `105.84s`; collapsed to all-background `0.0000` val IoU on CPU without pretrained weights)

## 7. Measured Benchmark Metrics (`reports/benchmark.json`, Held-Out N=30 Chips / 120 Tiles, CPU)
| Model | IoU | Dice | Precision | Recall | Perm-Water FP Rate | Mean Area Error / Chip | Latency p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `s1_threshold` | 0.6060 | 0.7547 | 0.8271 | 0.6940 | 14.91% | 0.852 km² | 7.1 / 8.2 ms |
| `unet` | 0.7105 | 0.8308 | 0.8542 | 0.8086 | 43.59% | 0.508 km² | 107.3 / 129.8 ms |
| `deeplab` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00% | 2.992 km² | 94.8 / 101.4 ms |

- **Per-Event Breakdown**: `Bolivia` (15 chips) `unet` IoU `0.6571` (`43.56` true vs `34.66 km²` pred) vs `s1_threshold` `0.5000`; `Spain` (15 chips) `unet` IoU `0.7482` (`46.21` true vs `49.10 km²` pred) vs `s1_threshold` `0.6790`.

## 8. Tests & Verification Evidence (`reports/test_results.txt`)
- `.\.venv\Scripts\ruff.exe check source tests scripts` -> exit `0`
- `.\.venv\Scripts\pytest.exe -v` -> exit `0`, **3/3 passed** in `21.75s`
- `.\.venv\Scripts\python.exe scripts\smoke_e2e.py` -> exit `0` (`17s`, `0` browser errors, `reports/ui_dashboard.png`)

## 9. Key Decisions, Failures & Mitigations
- **DeepLab From-Scratch Failure**: `deeplabv3_mobilenet_v3_large(weights=None)` under small-subset CPU constraint (`4` epochs, `229` tiles) suffered BatchNorm/ASPP collapse in `eval()` mode (`0.0000` IoU), whereas `CompactUNet` converged reliably (`0.7105` IoU). Documented honestly without fabrication.
- **CPU Runtime Calibration**: Initial `12` U-Net + `8` DeepLab epochs at `batch_size=8` exceeded `300s` on CPU; adjusted to `8` + `4` epochs at `batch_size=12` with live per-epoch logging.

## 10. Traceable References
- Ingestion & Leakage Audit: `source/floodatlas/ingest.py` (`inspect_chip_triplet`, `check_spatial_and_event_leakage`, `compute_equal_area_km2`)
- Models & Tiled Inference: `source/floodatlas/models.py` (`S1ChannelScaler`, `CompactUNet`, `FloodModelBundle.predict_chip_probs`)
- Evaluation & GeoJSON: `source/floodatlas/evaluate.py` (`polygonize_flood_mask`, `evaluate_heldout_events`)
- API & Geo-Viewer: `source/floodatlas/api.py`, `frontend/index.html`, `frontend/static/app.js`
- Evidence files: `reports/data_card.md`, `reports/benchmark.md`, `reports/benchmark.json`, `reports/test_results.txt`, `reports/ui_dashboard.png`

## 11. Limitations & Remaining Tasks
- **Bounded Subset Scope**: Results cover 30 held-out chips (`Bolivia`, `Spain`), not the full 446-chip Sen1Floods11 release.
- **Permanent-Water Tradeoff**: `unet` achieved higher IoU (`0.7105`) and lower area error (`0.508 km²`) but higher false-positive overlap (`43.59%`) on dry `JRCWaterHand` channels than `-24.0 dB` thresholding (`14.91%`).
- **Research Only**: Not validated for emergency response, flood forecasting, or navigation.
