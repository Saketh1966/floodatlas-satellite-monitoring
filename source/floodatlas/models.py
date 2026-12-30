"""Sentinel-1 threshold baseline, Compact U-Net, and DeepLabV3 flood segmentation models."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import deeplabv3_mobilenet_v3_large

from source.floodatlas.config import FloodAtlasConfig


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class S1ChannelScaler:
    """Train-only standardization over valid Sentinel-1 pixels for (VV, VH, VV-VH)."""

    def __init__(self) -> None:
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None

    @staticmethod
    def build_features(s1_vv_vh: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert (2, H, W) S1 array into (3, H, W) (VV, VH, VV-VH) and finite mask."""
        vv = s1_vv_vh[0].astype(np.float32)
        vh = s1_vv_vh[1].astype(np.float32)
        valid = np.isfinite(vv) & np.isfinite(vh) & (vv > -80.0) & (vh > -80.0)
        vv_c = np.where(valid, np.clip(vv, -40.0, 10.0), 0.0)
        vh_c = np.where(valid, np.clip(vh, -45.0, 10.0), 0.0)
        diff = vv_c - vh_c
        feats = np.stack([vv_c, vh_c, diff], axis=0).astype(np.float32)
        return feats, valid

    def fit(self, chip_s1_paths: list[Path]) -> S1ChannelScaler:
        sums = np.zeros(3, dtype=np.float64)
        sq_sums = np.zeros(3, dtype=np.float64)
        count = 0
        for p in chip_s1_paths:
            with rasterio.open(p) as ds:
                s1 = ds.read([1, 2])
            feats, valid = self.build_features(s1)
            n_val = int(np.sum(valid))
            if n_val == 0:
                continue
            vals = feats[:, valid].astype(np.float64)
            sums += vals.sum(axis=1)
            sq_sums += (vals * vals).sum(axis=1)
            count += n_val
        if count == 0:
            raise ValueError("No valid training pixels found for S1ChannelScaler")
        mean = sums / count
        var = np.maximum(sq_sums / count - mean * mean, 1e-4)
        self.mean = mean.astype(np.float32)
        self.std = np.sqrt(var).astype(np.float32)
        return self

    def transform(self, feats: np.ndarray, valid: np.ndarray) -> np.ndarray:
        if self.mean is None or self.std is None:
            raise RuntimeError("S1ChannelScaler not fit")
        norm = (feats - self.mean[:, None, None]) / self.std[:, None, None]
        return np.where(valid[None, :, :], norm, 0.0).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> S1ChannelScaler:
        obj = cls()
        obj.mean = np.asarray(data["mean"], dtype=np.float32)
        obj.std = np.asarray(data["std"], dtype=np.float32)
        return obj


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CompactUNet(nn.Module):
    """Lightweight 3-stage U-Net for CPU/GPU Sentinel-1 flood segmentation."""

    def __init__(self, in_ch: int = 3, base: int = 16) -> None:
        super().__init__()
        self.enc1 = DoubleConv(in_ch, base)
        self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(base * 2, base)
        self.head = nn.Conv2d(base, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def build_deeplab_model() -> nn.Module:
    """Compact torchvision DeepLabV3-MobileNetV3-Large without external downloads."""
    return deeplabv3_mobilenet_v3_large(weights=None, weights_backbone=None, num_classes=1, aux_loss=False)


def masked_bce_dice_loss(logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    """Compute BCE + Soft Dice strictly over valid (non-NoData) pixels."""
    m = valid_mask.float()
    denom = m.sum().clamp_min(1.0)
    bce = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
    masked_bce = (bce * m).sum() / denom

    probs = torch.sigmoid(logits) * m
    tgt_m = target.float() * m
    inter = (probs * tgt_m).sum()
    dice_loss = 1.0 - (2.0 * inter + 1.0) / (probs.sum() + tgt_m.sum() + 1.0)
    return 0.5 * masked_bce + 0.5 * dice_loss


def load_tiled_dataset(
    chips: list[dict[str, Any]],
    scaler: S1ChannelScaler,
    tile_size: int = 256,
    min_valid_ratio: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice 512x512 chips into non-overlapping tile_size x tile_size tensors."""
    xs, ys, valids = [], [], []
    for c in chips:
        with rasterio.open(c["s1_path"]) as s1_ds, rasterio.open(c["label_path"]) as lbl_ds:
            s1 = s1_ds.read([1, 2])
            lbl = lbl_ds.read(1)
        feats, valid_s1 = S1ChannelScaler.build_features(s1)
        norm_feats = scaler.transform(feats, valid_s1)
        valid = valid_s1 & (lbl != -1)
        target = (lbl == 1).astype(np.uint8)

        _, H, W = norm_feats.shape
        for r0 in range(0, H - tile_size + 1, tile_size):
            for c0 in range(0, W - tile_size + 1, tile_size):
                v_tile = valid[r0 : r0 + tile_size, c0 : c0 + tile_size]
                if float(np.mean(v_tile)) < min_valid_ratio:
                    continue
                xs.append(norm_feats[:, r0 : r0 + tile_size, c0 : c0 + tile_size])
                ys.append(target[r0 : r0 + tile_size, c0 : c0 + tile_size])
                valids.append(v_tile)
    return (
        np.stack(xs, axis=0).astype(np.float32),
        np.stack(ys, axis=0).astype(np.uint8),
        np.stack(valids, axis=0).astype(bool),
    )


def _compute_binary_iou(pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> float:
    p = pred & valid
    t = (target == 1) & valid
    inter = int(np.sum(p & t))
    union = int(np.sum(p | t))
    return float(inter / union) if union > 0 else 1.0


def _train_torch_seg_model(
    model: nn.Module,
    tr_x: np.ndarray,
    tr_y: np.ndarray,
    tr_v: np.ndarray,
    va_x: np.ndarray,
    va_y: np.ndarray,
    va_v: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    threshold_grid: list[float],
    is_torchvision_dict: bool = False,
) -> dict[str, Any]:
    set_deterministic_seed(seed)
    t0 = time.perf_counter()
    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(tr_x), torch.from_numpy(tr_y), torch.from_numpy(tr_v)
    )
    gen = torch.Generator().manual_seed(seed)
    drop_last = len(ds) > batch_size and (len(ds) % batch_size == 1)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True, generator=gen, drop_last=drop_last)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_iou = -1.0
    best_state = None
    history = []

    for ep in range(epochs):
        model.train()
        ep_loss = 0.0
        n_b = 0
        for bx, by, bv in loader:
            opt.zero_grad()
            out = model(bx)["out"] if is_torchvision_dict else model(bx)
            logits = out.squeeze(1)
            loss = masked_bce_dice_loss(logits, by, bv)
            loss.backward()
            opt.step()
            ep_loss += float(loss.item())
            n_b += 1

        model.eval()
        with torch.no_grad():
            va_probs_list = []
            for i in range(0, len(va_x), batch_size):
                vx = torch.from_numpy(va_x[i : i + batch_size])
                vout = model(vx)["out"] if is_torchvision_dict else model(vx)
                va_probs_list.append(torch.sigmoid(vout.squeeze(1)).numpy())
            va_probs = np.concatenate(va_probs_list, axis=0)
        val_iou_50 = _compute_binary_iou(va_probs >= 0.5, va_y, va_v)
        print(f"  epoch {ep+1}/{epochs} train_loss={ep_loss / max(n_b, 1):.4f} val_iou@0.5={val_iou_50:.4f}", flush=True)
        history.append({"epoch": ep + 1, "train_loss": round(ep_loss / max(n_b, 1), 4), "val_iou_05": round(val_iou_50, 4)})
        if val_iou_50 >= best_iou:
            best_iou = val_iou_50
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Freeze optimal probability threshold strictly on validation set
    with torch.no_grad():
        va_probs_list = []
        for i in range(0, len(va_x), batch_size):
            vx = torch.from_numpy(va_x[i : i + batch_size])
            vout = model(vx)["out"] if is_torchvision_dict else model(vx)
            va_probs_list.append(torch.sigmoid(vout.squeeze(1)).numpy())
        va_probs = np.concatenate(va_probs_list, axis=0)

    best_thr = 0.5
    best_thr_iou = -1.0
    for thr in threshold_grid:
        iou = _compute_binary_iou(va_probs >= thr, va_y, va_v)
        if iou > best_thr_iou:
            best_thr_iou = iou
            best_thr = float(thr)

    return {
        "train_seconds": round(time.perf_counter() - t0, 2),
        "best_val_iou": round(best_thr_iou, 4),
        "frozen_threshold": best_thr,
        "history": history,
    }


def calibrate_s1_threshold_baseline(
    val_chips: list[dict[str, Any]],
    grid: list[float],
) -> dict[str, Any]:
    """Select optimal Sentinel-1 VH dB threshold strictly on validation chips."""
    vhs, ys, vs = [], [], []
    for c in val_chips:
        with rasterio.open(c["s1_path"]) as s1_ds, rasterio.open(c["label_path"]) as lbl_ds:
            s1 = s1_ds.read([1, 2])
            lbl = lbl_ds.read(1)
        _, valid_s1 = S1ChannelScaler.build_features(s1)
        valid = valid_s1 & (lbl != -1)
        vhs.append(s1[1])
        ys.append((lbl == 1).astype(np.uint8))
        vs.append(valid)
    vh_arr = np.stack(vhs, axis=0)
    y_arr = np.stack(ys, axis=0)
    v_arr = np.stack(vs, axis=0)

    best_db = float(grid[0])
    best_iou = -1.0
    for db in grid:
        iou = _compute_binary_iou(vh_arr < db, y_arr, v_arr)
        if iou > best_iou:
            best_iou = iou
            best_db = float(db)
    return {"vh_threshold_db": best_db, "best_val_iou": round(best_iou, 4)}


class FloodModelBundle:
    """Saved scaler, Sentinel-1 baseline threshold, Compact U-Net, and DeepLabV3 models."""

    def __init__(
        self,
        scaler: S1ChannelScaler,
        s1_vh_threshold_db: float,
        unet: CompactUNet,
        unet_threshold: float,
        deeplab: nn.Module,
        deeplab_threshold: float,
        metadata: dict[str, Any],
    ) -> None:
        self.scaler = scaler
        self.s1_vh_threshold_db = float(s1_vh_threshold_db)
        self.unet = unet
        self.unet_threshold = float(unet_threshold)
        self.deeplab = deeplab
        self.deeplab_threshold = float(deeplab_threshold)
        self.metadata = metadata

    def predict_chip_probs(self, model_name: str, s1_vv_vh: np.ndarray, tile_size: int = 256) -> tuple[np.ndarray, np.ndarray, float]:
        """Run tiled inference on (2, H, W) S1 chip. Returns (probs_hw, valid_s1_hw, elapsed_ms)."""
        t0 = time.perf_counter()
        feats, valid_s1 = S1ChannelScaler.build_features(s1_vv_vh)
        _, H, W = feats.shape

        if model_name == "s1_threshold":
            vh = np.where(valid_s1, np.clip(s1_vv_vh[1], -45.0, 10.0), 0.0)
            # Smooth logistic probability centered at calibrated VH dB cutoff (p >= 0.5 iff vh <= thresh)
            probs = 1.0 / (1.0 + np.exp(np.clip((vh - self.s1_vh_threshold_db) / 2.0, -30.0, 30.0)))
            probs = np.where(valid_s1, probs, 0.0).astype(np.float32)
            return probs, valid_s1, round((time.perf_counter() - t0) * 1000.0, 3)

        norm = self.scaler.transform(feats, valid_s1)
        pad_h = (tile_size - (H % tile_size)) % tile_size
        pad_w = (tile_size - (W % tile_size)) % tile_size
        norm_pad = np.pad(norm, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant")
        Hp, Wp = norm_pad.shape[1], norm_pad.shape[2]

        tiles = []
        coords = []
        for r0 in range(0, Hp, tile_size):
            for c0 in range(0, Wp, tile_size):
                tiles.append(norm_pad[:, r0 : r0 + tile_size, c0 : c0 + tile_size])
                coords.append((r0, c0))

        batch_t = torch.from_numpy(np.stack(tiles, axis=0))
        model = self.unet if model_name == "unet" else self.deeplab
        is_dl = model_name == "deeplab"
        model.eval()
        with torch.no_grad():
            out = model(batch_t)["out"] if is_dl else model(batch_t)
            tile_probs = torch.sigmoid(out.squeeze(1)).numpy()

        stitched = np.zeros((Hp, Wp), dtype=np.float32)
        for idx, (r0, c0) in enumerate(coords):
            stitched[r0 : r0 + tile_size, c0 : c0 + tile_size] = tile_probs[idx]
        probs = np.where(valid_s1, stitched[:H, :W], 0.0).astype(np.float32)
        return probs, valid_s1, round((time.perf_counter() - t0) * 1000.0, 3)

    def get_threshold(self, model_name: str) -> float:
        if model_name == "s1_threshold":
            return 0.5
        if model_name == "unet":
            return self.unet_threshold
        if model_name == "deeplab":
            return self.deeplab_threshold
        raise ValueError(f"Unknown model_name: {model_name}")

    def save(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "scaler": self.scaler.to_dict(),
            "s1_vh_threshold_db": self.s1_vh_threshold_db,
            "unet_threshold": self.unet_threshold,
            "deeplab_threshold": self.deeplab_threshold,
            "metadata": self.metadata,
        }
        (out / "bundle_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        torch.save(self.unet.state_dict(), out / "unet.pt")
        torch.save(self.deeplab.state_dict(), out / "deeplab.pt")
        return out

    @classmethod
    def load(cls, out_dir: str | Path) -> FloodModelBundle:
        root = Path(out_dir)
        meta = json.loads((root / "bundle_meta.json").read_text(encoding="utf-8"))
        scaler = S1ChannelScaler.from_dict(meta["scaler"])
        unet = CompactUNet(in_ch=3, base=16)
        unet.load_state_dict(torch.load(root / "unet.pt", map_location="cpu", weights_only=True))
        unet.eval()
        deeplab = build_deeplab_model()
        deeplab.load_state_dict(torch.load(root / "deeplab.pt", map_location="cpu", weights_only=True))
        deeplab.eval()
        return cls(
            scaler=scaler,
            s1_vh_threshold_db=meta["s1_vh_threshold_db"],
            unet=unet,
            unet_threshold=meta["unet_threshold"],
            deeplab=deeplab,
            deeplab_threshold=meta["deeplab_threshold"],
            metadata=meta.get("metadata", {}),
        )


def train_flood_models(
    train_chips: list[dict[str, Any]],
    val_chips: list[dict[str, Any]],
    config: FloodAtlasConfig,
) -> FloodModelBundle:
    """Fit scaler and models strictly on train_chips; tune thresholds strictly on val_chips."""
    set_deterministic_seed(config.seed)
    scaler = S1ChannelScaler().fit([Path(c["s1_path"]) for c in train_chips])
    tr_x, tr_y, tr_v = load_tiled_dataset(train_chips, scaler, tile_size=config.training.tile_size)
    va_x, va_y, va_v = load_tiled_dataset(val_chips, scaler, tile_size=config.training.tile_size)

    print(f"Loaded {len(tr_x)} train tiles and {len(va_x)} val tiles ({config.training.tile_size}x{config.training.tile_size})", flush=True)
    s1_cal = calibrate_s1_threshold_baseline(val_chips, config.training.s1_vh_threshold_grid)
    print(f"S1 baseline calibrated: {s1_cal}", flush=True)

    print("Training Compact U-Net...", flush=True)
    unet = CompactUNet(in_ch=3, base=16)
    unet_res = _train_torch_seg_model(
        unet, tr_x, tr_y, tr_v, va_x, va_y, va_v,
        epochs=config.training.unet_epochs,
        batch_size=config.training.batch_size,
        lr=config.training.learning_rate,
        seed=config.seed,
        threshold_grid=config.training.val_threshold_grid,
        is_torchvision_dict=False,
    )

    print("Training DeepLabV3-MobileNetV3...", flush=True)
    deeplab = build_deeplab_model()
    dl_res = _train_torch_seg_model(
        deeplab, tr_x, tr_y, tr_v, va_x, va_y, va_v,
        epochs=config.training.deeplab_epochs,
        batch_size=config.training.batch_size,
        lr=config.training.learning_rate,
        seed=config.seed,
        threshold_grid=config.training.val_threshold_grid,
        is_torchvision_dict=True,
    )

    metadata = {
        "seed": config.seed,
        "train_chips": len(train_chips),
        "val_chips": len(val_chips),
        "train_tiles_256": len(tr_x),
        "val_tiles_256": len(va_x),
        "s1_threshold": s1_cal,
        "unet": unet_res,
        "deeplab": dl_res,
    }
    return FloodModelBundle(
        scaler=scaler,
        s1_vh_threshold_db=s1_cal["vh_threshold_db"],
        unet=unet,
        unet_threshold=unet_res["frozen_threshold"],
        deeplab=deeplab,
        deeplab_threshold=dl_res["frozen_threshold"],
        metadata=metadata,
    )
