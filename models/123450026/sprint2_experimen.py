"""Eksperimen Ablation & Diagnostik Sprint 2 — Jalur TL (123450026).

Menjalankan ablation pada data Sprint 1 apa adanya (tanpa mengambil data ulang):
1. Ablation 1 (Sakelar koreksi & geser label):
   - A0: geser_label=0, filter_kosong=False (baku)
   - A1: geser_label=2 (uji geser +2 kondisi intra-blok)
   - A2: koreksi=True (filter 3 kondisi 0-IMU: #13, #18, #29)
2. Ablation 2 (Resolusi, Augmentasi & Backbone TL):
   - C0: MobileNetV2 96x96, tanpa augmentasi, unfreeze_blok=2 (Sprint 1)
   - C1: MobileNetV2 96x96 + augmentasi ringan (jitter + time-shift + SpecAugment)
   - C2: MobileNetV2 128x128 + augmentasi ringan
   - C3: MobileNetV2 96x96, freeze semua backbone (unfreeze_blok=0)
3. Diagnostik Kelas Sulit (F1 per kelas & confusion matrix pada P01)

Jalankan:
    python models/123450026/sprint2_experimen.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402

DEVICE = torch.device("cpu")
SEED_ABLATION = 1


def atur_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def normalisasi(X_train: np.ndarray, X_val: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (X_train - mean) / std, (X_val - mean) / std


def augmentasi_imu(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentasi ringan: Gaussian jitter (sigma=0.05) + time shift (+/-5 frame)."""
    X_aug = X.copy()
    # Gaussian jitter
    X_aug += rng.normal(0.0, 0.05, size=X_aug.shape).astype(np.float32)
    # Time shift ringan per sampel
    for i in range(len(X_aug)):
        shift = int(rng.integers(-5, 6))
        if shift != 0:
            X_aug[i] = np.roll(X_aug[i], shift=shift, axis=0)
    return X_aug


def imu_ke_pseudo_citra(X: np.ndarray, ukuran: int = 96) -> torch.Tensor:
    xt = torch.tensor(X, dtype=torch.float32)
    acc_mag = torch.linalg.norm(xt[:, :, :3], dim=-1)
    gyr_mag = torch.linalg.norm(xt[:, :, 3:6], dim=-1)

    hann = torch.hann_window(16)
    spec_acc = torch.log1p(
        torch.stft(acc_mag, n_fft=16, hop_length=4, win_length=16, window=hann, return_complex=True).abs()
    )
    spec_gyr = torch.log1p(
        torch.stft(gyr_mag, n_fft=16, hop_length=4, win_length=16, window=hann, return_complex=True).abs()
    )

    diff = torch.zeros_like(xt)
    diff[:, 1:, :] = xt[:, 1:, :] - xt[:, :-1, :]
    peta_sinyal = torch.cat([xt, diff], dim=-1).transpose(1, 2)

    ch0 = F.interpolate(spec_acc.unsqueeze(1), size=(ukuran, ukuran), mode="bilinear", align_corners=False)
    ch1 = F.interpolate(spec_gyr.unsqueeze(1), size=(ukuran, ukuran), mode="bilinear", align_corners=False)
    ch2 = F.interpolate(peta_sinyal.unsqueeze(1), size=(ukuran, ukuran), mode="bilinear", align_corners=False)

    img = torch.sigmoid(torch.cat([ch0, ch1, ch2], dim=1))
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    return (img - mean) / std


def spec_augment(img: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Masking ringan acak pada area kecil pseudo-citra saat training."""
    out = img.clone()
    _, _, H, W = out.shape
    for i in range(len(out)):
        h0 = int(rng.integers(0, max(1, H - 12)))
        w0 = int(rng.integers(0, max(1, W - 12)))
        out[i, :2, h0 : h0 + 10, :] = 0.0
        out[i, :2, :, w0 : w0 + 10] = 0.0
    return out


def hitung_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    skor = []
    for kelas in np.unique(np.concatenate([y_true, y_pred])):
        tp = int(np.sum((y_true == kelas) & (y_pred == kelas)))
        fp = int(np.sum((y_true != kelas) & (y_pred == kelas)))
        fn = int(np.sum((y_true == kelas) & (y_pred != kelas)))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        skor.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(skor))


def f1_per_kelas(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    hasil = {}
    for idx, nama in enumerate(data.KELAS):
        tp = int(np.sum((y_true == idx) & (y_pred == idx)))
        fp = int(np.sum((y_true != idx) & (y_pred == idx)))
        fn = int(np.sum((y_true == idx) & (y_pred != idx)))
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        hasil[nama] = round(float(f1), 4)
    return hasil


class ModelTL(nn.Module):
    def __init__(self, n_kelas: int, unfreeze_blok: int = 2, dropout: float = 0.5) -> None:
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        for p in backbone.features.parameters():
            p.requires_grad = False
        if unfreeze_blok > 0:
            for layer in backbone.features[-unfreeze_blok:]:
                for p in layer.parameters():
                    p.requires_grad = True
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(backbone.last_channel, 128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)).flatten(1))


def jalankan_varian(
    nama: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    ukuran: int = 96,
    unfreeze_blok: int = 2,
    pakai_aug: bool = False,
    dropout: float = 0.5,
    seed: int = SEED_ABLATION,
    epochs: int = 35,
) -> dict:
    atur_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    X_tr_n, X_va_n = normalisasi(X_train, X_val)
    if pakai_aug:
        # Gandakan data latih 2x dengan augmentasi ringan
        X_aug = augmentasi_imu(X_tr_n, rng)
        X_tr_use = np.concatenate([X_tr_n, X_aug], axis=0)
        y_tr_use = np.concatenate([y_train, y_train], axis=0)
    else:
        X_tr_use = X_tr_n
        y_tr_use = y_train

    img_tr = imu_ke_pseudo_citra(X_tr_use, ukuran=ukuran)
    if pakai_aug:
        # Terapkan SpecAugment ringan hanya pada bagian hasil augmentasi
        n_orig = len(X_tr_n)
        img_tr[n_orig:] = spec_augment(img_tr[n_orig:], rng)
    img_va = imu_ke_pseudo_citra(X_va_n, ukuran=ukuran)

    y_tr_t = torch.tensor(y_tr_use, dtype=torch.long)
    n_kelas = len(data.KELAS)
    counts = np.bincount(y_tr_use, minlength=n_kelas).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    bobot = len(y_tr_use) / (n_kelas * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(bobot, dtype=torch.float32))

    model = ModelTL(n_kelas=n_kelas, unfreeze_blok=unfreeze_blok, dropout=dropout).to(DEVICE)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    loader = DataLoader(TensorDataset(img_tr, y_tr_t), batch_size=16, shuffle=True)

    best_f1 = -1.0
    best_acc = 0.0
    best_epoch = 1
    best_pred = None
    no_improve = 0
    patience = 8

    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx.to(DEVICE)), by.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_val = model(img_va.to(DEVICE)).argmax(dim=1).cpu().numpy()
        f1 = hitung_macro_f1(y_val, pred_val)
        acc = float((pred_val == y_val).mean())
        scheduler.step(f1)

        if f1 > best_f1:
            best_f1 = f1
            best_acc = acc
            best_epoch = ep
            best_pred = pred_val.copy()
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    durasi = round(time.time() - t0, 2)
    cm = np.zeros((n_kelas, n_kelas), dtype=int)
    for yt, yp in zip(y_val, best_pred):
        cm[int(yt), int(yp)] += 1

    res = {
        "varian": nama,
        "seed": seed,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "val_acc": round(best_acc, 6),
        "val_macro_f1": round(best_f1, 6),
        "best_epoch": best_epoch,
        "durasi_detik": durasi,
        "f1_per_kelas": f1_per_kelas(y_val, best_pred),
        "confusion_matrix": cm.tolist(),
    }
    print(f"[{nama}] val_acc={best_acc:.4f} | val_macro_f1={best_f1:.4f} | epoch={best_epoch} | {durasi}s")
    return res


def main() -> None:
    hasil_semua = {}

    # --- Ablation 1: Sakelar koreksi & geser label ---
    print("=== Ablation 1: Sakelar koreksi & geser label (seed 1) ===")
    Xtr0, ytr0, Xva0, yva0, _, _ = data.muat(geser_label=0, filter_kosong=False)
    hasil_semua["A0_baku_geser0"] = jalankan_varian("A0_baku_geser0", Xtr0, ytr0, Xva0, yva0)

    Xtr1, ytr1, Xva1, yva1, _, _ = data.muat(geser_label=2, filter_kosong=False)
    hasil_semua["A1_geser2"] = jalankan_varian("A1_geser2", Xtr1, ytr1, Xva1, yva1)

    Xtr2, ytr2, Xva2, yva2, _, _ = data.muat(koreksi=True)
    hasil_semua["A2_filter_0imu"] = jalankan_varian("A2_filter_0imu", Xtr2, ytr2, Xva2, yva2)

    # --- Ablation 2: Resolusi, Augmentasi & Pembekuan Backbone ---
    print("\n=== Ablation 2: Resolusi, Augmentasi & Backbone TL (seed 1) ===")
    hasil_semua["C0_96_noaug_unfreeze2"] = hasil_semua["A0_baku_geser0"]
    hasil_semua["C1_96_aug_unfreeze2"] = jalankan_varian(
        "C1_96_aug_unfreeze2", Xtr0, ytr0, Xva0, yva0, ukuran=96, unfreeze_blok=2, pakai_aug=True
    )
    hasil_semua["C2_128_aug_unfreeze2"] = jalankan_varian(
        "C2_128_aug_unfreeze2", Xtr0, ytr0, Xva0, yva0, ukuran=128, unfreeze_blok=2, pakai_aug=True
    )
    hasil_semua["C3_96_noaug_freeze_all"] = jalankan_varian(
        "C3_96_noaug_freeze_all", Xtr0, ytr0, Xva0, yva0, ukuran=96, unfreeze_blok=0, pakai_aug=False
    )

    out_path = AKAR / "results" / "123450026" / "experimen_sprint2.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(hasil_semua, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSemua hasil ablation Sprint 2 tersimpan di {out_path}")


if __name__ == "__main__":
    main()
