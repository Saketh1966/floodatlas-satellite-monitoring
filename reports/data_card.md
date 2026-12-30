# FloodAtlas Data Card — Sen1Floods11 Bounded Subset

## Source, License & Bounded Scope
- **Dataset**: Sen1Floods11 v1.1 (Bounded Event-Grouped Hand-Labeled Subset)
- **Repository**: https://github.com/cloudtostreet/Sen1Floods11
- **GCS Bucket**: `https://storage.googleapis.com/sen1floods11/v1.1`
- **License & Citation**: Copernicus Sentinel-1 open data; Cloud to Street Sen1Floods11 STAC metadata marks license='proprietary' (research/non-commercial citation required: Bonafilia et al., CVPRW 2020). Raw GeoTIFFs kept locally only.
- **Ingestion Timestamp (UTC)**: `2026-12-30T10:14:53+00:00`
- **CRS & Area Projection**: Stored `EPSG:4326` -> Projected equal-area `EPSG:6933` for `km^2` area calculations.

## Subset Integrity & Leakage Verification
- **Requested Manifest Chips**: 114 (bounded subset out of 446 total Sen1Floods11 hand-labeled chips)
- **Validated GeoTIFF Triplets (`S1Hand` + `LabelHand` + `JRCWaterHand`)**: 114 (`512x512` each)
- **Skipped / Invalid Chips**: 0
- **Event Overlap Across Splits**: `0` (verified strictly disjoint)
- **Spatial Bounding-Box Overlap Across Splits**: `0` (verified via `GeoPandas` / `Shapely`)

## Event-Grouped Split Manifest
| Split | Chips | Events (Disjoint) | Valid Area | Observed Water Area | Avg Valid Pixels |
| --- | ---: | --- | ---: | ---: | ---: |
| `train` | 60 | Ghana, India, Paraguay, USA | 1,192.10 km^2 | 105.59 km^2 | 85.9% |
| `validation` | 24 | Nigeria, Pakistan | 460.71 km^2 | 52.04 km^2 | 79.7% |
| `test` | 30 | Bolivia, Spain | 570.61 km^2 | 89.77 km^2 | 84.2% |

## Sample Chip SHA-256 Provenance (First 10)
| Chip ID | Split | S1Hand SHA-256 (prefix) | LabelHand SHA-256 (prefix) |
| --- | --- | --- | --- |
| `India_1017769` | `train` | `3db2f06ab052abea...` | `c5535788f6eaaeb5...` |
| `India_1018317` | `train` | `1a84fbcb7a0db45a...` | `f6e9adf73f782c77...` |
| `India_1018327` | `train` | `d69a706c250dd3dd...` | `98290650b74df82e...` |
| `India_103447` | `train` | `5827b63630493152...` | `74b9f50208d5162a...` |
| `India_1050276` | `train` | `14a6d3889427e4b3...` | `b0f21694aa0a1e5a...` |
| `India_1068117` | `train` | `7b33bc7b6ebd636f...` | `db5284a5cd91eab5...` |
| `India_1072277` | `train` | `a77bd81e7735a427...` | `3c666009079d0fc3...` |
| `India_118868` | `train` | `8a6d4e335a43de4e...` | `0a83cae33a1f288b...` |
| `India_135434` | `train` | `6eddaf8da7793563...` | `b47d474f91a2e495...` |
| `India_136196` | `train` | `1b78a066ef0786aa...` | `e7c519b5873ad752...` |

## Scope & Limitations
- **Subset Scope**: This bounded subset uses 114 of 446 hand-labeled chips across 8 flood events; metrics apply strictly to this documented event-held-out subset and **do not claim full 446-chip benchmark coverage**.
- **Permanent Water vs Flood**: `LabelHand` labels all surface water (`1`); `JRCWaterHand` identifies historical permanent water so permanent-water false positive overlap is reported explicitly.
- **Research Only**: Not for emergency dispatch, evacuation routing, or navigation.
