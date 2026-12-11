"""Model Transfer Learning (MobileNetV2 pralatih) untuk pengenalan aktivitas di depan meja.

NIM  : 123450026
Peran: Analis Utama & Jalur TL
Jalur: tl

Konfigurasi akhir Sprint 2 (terpilih dari ablation models/123450026/sprint2_experimen.py):
- Backbone: MobileNetV2 pralatih ImageNet (unfreeze 2 blok akhir)
- Masukan : Sekuens IMU [N, 100, 6] -> pseudo-citra 3-channel [N, 3, 96, 96]
- Augmentasi latih: Gaussian jitter (sigma=0.05) + time shift (+/-5 frame) + SpecAugment ringan
- Regularisasi: Dropout(0.5 / 0.3) + AdamW (lr=5e-4, weight_decay=1e-2) + class weights

    python models/123450026/run.py --seed 1 --simulasi   # uji pipeline pada data simulasi
    python models/123450026/run.py --seed 1              # latih pada data primer meja
    python models/123450026/run.py --seed 2
    python models/123450026/run.py --seed 3
"""
from __future__ import annotations

import argparse
import json
import subprocess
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

NIM = "123450026"
JALUR = "tl"
DEVICE = torch.device("cpu")
UKURAN_CITRA = 96


# ==================================================================
# Utilitas & Augmentasi
# ==================================================================

def atur_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def persiapkan_fitur(X: np.ndarray, nama: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim < 3:
        raise ValueError(
            f"{nama} harus berbentuk [N, T, F]. Bentuk yang diterima: {X.shape}"
        )
    X = X.reshape(X.shape[0], X.shape[1], -1)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def normalisasi(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    if X_test is not None:
        X_test = (X_test - mean) / std
    return X_train, X_val, X_test


def augmentasi_imu(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentasi ringan: Gaussian jitter (sigma=0.05) + time shift (+/-5 frame)."""
    X_aug = X.copy()
    X_aug += rng.normal(0.0, 0.05, size=X_aug.shape).astype(np.float32)
    for i in range(len(X_aug)):
        shift = int(rng.integers(-5, 6))
        if shift != 0:
            X_aug[i] = np.roll(X_aug[i], shift=shift, axis=0)
    return X_aug


def spec_augment(img: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Masking ringan acak pada area kecil pseudo-citra spektrogram."""
    out = img.clone()
    _, _, H, W = out.shape
    for i in range(len(out)):
        h0 = int(rng.integers(0, max(1, H - 12)))
        w0 = int(rng.integers(0, max(1, W - 12)))
        out[i, :2, h0 : h0 + 10, :] = 0.0
        out[i, :2, :, w0 : w0 + 10] = 0.0
    return out


def imu_ke_pseudo_citra(X: np.ndarray, ukuran: int = UKURAN_CITRA) -> torch.Tensor:
    """Konversi sekuens IMU [N, T, 6] menjadi pseudo-image 3-channel [N, 3, H, W]."""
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


# ==================================================================
# Model Transfer Learning (MobileNetV2)
# ==================================================================

class ModelTL(nn.Module):
    """Adaptasi MobileNetV2 pralatih ImageNet untuk klasifikasi aktivitas meja."""

    def __init__(self, n_kelas: int, unfreeze_blok: int = 2, dropout: float = 0.5) -> None:
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)

        for param in backbone.features.parameters():
            param.requires_grad = False
        if unfreeze_blok > 0:
            for layer in backbone.features[-unfreeze_blok:]:
                for param in layer.parameters():
                    param.requires_grad = True

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        in_features = backbone.last_channel
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 128),
            nn.ReLU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(128, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


# ==================================================================
# Pelatihan & Prediksi
# ==================================================================

def latih_dan_prediksi(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray | None,
    seed: int,
    final: bool,
    epochs: int = 35,
    batch_size: int = 16,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    patience: int = 8,
    pakai_aug: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    atur_seed(seed)
    rng = np.random.default_rng(seed)

    X_train_n, X_val_n, X_test_n = normalisasi(X_train, X_val, X_test)
    if pakai_aug:
        X_aug = augmentasi_imu(X_train_n, rng)
        X_tr_use = np.concatenate([X_train_n, X_aug], axis=0)
        y_tr_use = np.concatenate([y_train, y_train], axis=0)
    else:
        X_tr_use = X_train_n
        y_tr_use = y_train

    img_train = imu_ke_pseudo_citra(X_tr_use)
    if pakai_aug:
        n_orig = len(X_train_n)
        img_train[n_orig:] = spec_augment(img_train[n_orig:], rng)
    img_val = imu_ke_pseudo_citra(X_val_n)
    img_test = imu_ke_pseudo_citra(X_test_n) if (final and X_test_n is not None) else None

    y_tr_t = torch.tensor(y_tr_use, dtype=torch.long)
    n_kelas = int(max(y_train.max(), y_val.max())) + 1

    counts = np.bincount(y_tr_use, minlength=n_kelas).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    bobot = len(y_tr_use) / (n_kelas * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(bobot, dtype=torch.float32))

    model = ModelTL(n_kelas=n_kelas, unfreeze_blok=2, dropout=0.5).to(DEVICE)
    params_latih = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params_latih, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    loader = DataLoader(TensorDataset(img_train, y_tr_t), batch_size=batch_size, shuffle=True)

    best_f1 = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx.to(DEVICE))
            loss = criterion(out, by.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params_latih, 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(by)

        model.eval()
        with torch.no_grad():
            logits_val = model(img_val.to(DEVICE))
            pred_val = logits_val.argmax(dim=1).cpu().numpy()

        f1_val = hitung_macro_f1(y_val, pred_val)
        acc_val = float((pred_val == y_val).mean())
        scheduler.step(f1_val)

        if f1_val > best_f1:
            best_f1 = f1_val
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if ep == 1 or ep % 5 == 0 or no_improve >= patience:
            print(
                f"  Epoch {ep:02d}/{epochs} | loss={total_loss / len(y_tr_use):.4f} "
                f"| val_acc={acc_val:.4f} | val_macro_f1={f1_val:.4f}"
            )
        if no_improve >= patience:
            print(f"  Early stopping di epoch {ep} (best val_macro_f1={best_f1:.4f})")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_val_final = model(img_val.to(DEVICE)).argmax(dim=1).cpu().numpy().astype(np.int64)
        pred_test_final = (
            model(img_test.to(DEVICE)).argmax(dim=1).cpu().numpy().astype(np.int64)
            if img_test is not None
            else None
        )
    return pred_val_final, pred_test_final


# ==================================================================
# Main
# ==================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Jalur TL (MobileNetV2 + Augmentasi) untuk aktivitas meja")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--simulasi", action="store_true", help="uji pipeline pada data simulasi sintetis")
    a = ap.parse_args()

    t0 = time.time()

    if a.simulasi:
        print("=== MODE SIMULASI: menguji kerangka TL pada data sintetis [N, 100, 6] ===")
        rng = np.random.default_rng(a.seed)
        X_train = rng.normal(size=(72, 100, 6)).astype(np.float32)
        y_train = np.tile(np.arange(6), 12).astype(np.int64)
        X_val = rng.normal(size=(12, 100, 6)).astype(np.float32)
        y_val = np.tile(np.arange(6), 2).astype(np.int64)
        X_test = rng.normal(size=(12, 100, 6)).astype(np.float32)
        pred_val, _ = latih_dan_prediksi(
            X_train, y_train, X_val, y_val, X_test, seed=a.seed, final=False, epochs=3
        )
        durasi = time.time() - t0
        out_sim = AKAR / "results" / NIM / "simulasi_check.json"
        out_sim.parent.mkdir(parents=True, exist_ok=True)
        out_sim.write_text(
            json.dumps(
                {
                    "status": "ok",
                    "mode": "simulasi",
                    "jalur": JALUR,
                    "seed": a.seed,
                    "bentuk_masukan": list(X_train.shape),
                    "bentuk_keluaran": list(pred_val.shape),
                    "durasi_detik": round(durasi, 2),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"Simulasi selesai dalam {durasi:.1f} s -> {out_sim}")
        return

    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    Xtr = persiapkan_fitur(Xtr, "X_train")
    Xva = persiapkan_fitur(Xva, "X_val")
    Xte = persiapkan_fitur(Xte, "X_test") if Xte is not None else None

    print(f"Melatih Transfer Learning (MobileNetV2 + Augmentasi) seed={a.seed}...")
    pred_val, pred_test = latih_dan_prediksi(
        Xtr, np.asarray(ytr, dtype=np.int64),
        Xva, np.asarray(yva, dtype=np.int64),
        Xte, seed=a.seed, final=a.final,
    )
    durasi = time.time() - t0

    keluar = AKAR / "results" / NIM
    keluar.mkdir(parents=True, exist_ok=True)
    np.save(keluar / "pred_val.npy", pred_val)
    cmd = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(a.seed),
        "--pred-val", str(keluar / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        np.save(keluar / "pred_test.npy", pred_test)
        cmd += ["--pred-test", str(keluar / "pred_test.npy")]

    subprocess.run(cmd, check=True, cwd=AKAR)
    print(f"Selesai dalam {durasi:.1f} s -> results/{NIM}/metrics.json")


if __name__ == "__main__":
    main()
