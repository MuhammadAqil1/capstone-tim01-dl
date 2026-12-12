"""Eksperimen Ablation & Diagnostik Sprint 2 — Jalur AE (Autoencoder).

Ablation yang dijalankan (seed 1, data Sprint 1 apa adanya):
1. Ablation 1 (Sakelar koreksi & geser label):
   - A0_baku_geser0 : data.muat(geser_label=0, filter_kosong=False) [72/12]
   - A1_geser2      : data.muat(geser_label=2, filter_kosong=False) [60/10]
   - A2_filter_0imu : data.muat(koreksi=True) [69/12]
2. Ablation 2 (Dimensi Laten, Augmentasi & Bobot Rekonstruksi AE):
   - E0_latent32_noaug_recon05 : latent_dim=32, tanpa aug, alpha_recon=0.5
   - E1_latent32_aug_recon05   : latent_dim=32, + aug ringan (jitter + shift), alpha_recon=0.5
   - E2_latent16_aug_recon05   : latent_dim=16 (kompresi ketat), + aug ringan, alpha_recon=0.5
   - E3_latent32_noaug_norecon : latent_dim=32, tanpa aug, alpha_recon=0.0 (tanpa loss rekonstruksi)
3. Ablation 3 (Diagnostik Kelas Sulit): F1 per kelas & confusion matrix pada P01.

Jalankan:
    python models/ae/sprint2_experimen.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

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
    X_aug += rng.normal(0.0, 0.05, size=X_aug.shape).astype(np.float32)
    for i in range(len(X_aug)):
        shift = int(rng.integers(-5, 6))
        if shift != 0:
            X_aug[i] = np.roll(X_aug[i], shift=shift, axis=0)
    return X_aug


def hitung_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    skor = []
    for k in np.unique(np.concatenate([y_true, y_pred])):
        tp = int(np.sum((y_true == k) & (y_pred == k)))
        fp = int(np.sum((y_true != k) & (y_pred == k)))
        fn = int(np.sum((y_true == k) & (y_pred != k)))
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
        hasil[nama] = round(float(2 * pr * rc / (pr + rc) if pr + rc else 0.0), 4)
    return hasil


class Conv1dAE(nn.Module):
    """1D Convolutional Autoencoder + Classifier Head atas representasi laten."""

    def __init__(self, in_ch: int = 6, latent_dim: int = 32, n_kelas: int = 6, dropout: float = 0.4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, stride=2, padding=2),   # [N, 32, 50]
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),      # [N, 64, 25]
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_latent = nn.Linear(64, latent_dim)

        self.fc_dec = nn.Sequential(
            nn.Linear(latent_dim, 64 * 25),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),  # [N, 32, 50]
            nn.ReLU(),
            nn.ConvTranspose1d(32, in_ch, kernel_size=4, stride=2, padding=1),  # [N, 6, 100]
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(latent_dim, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: [N, 100, 6]
        xc = x.transpose(1, 2)  # [N, 6, 100]
        h = self.encoder(xc)
        z = torch.relu(self.fc_latent(self.pool(h).flatten(1)))
        d = self.fc_dec(z).view(-1, 64, 25)
        x_recon = self.decoder(d).transpose(1, 2)  # [N, 100, 6]
        logits = self.classifier(z)
        return logits, x_recon, z


def jalankan_varian(
    nama: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    latent_dim: int = 32,
    pakai_aug: bool = False,
    alpha_recon: float = 0.5,
    dropout: float = 0.4,
    seed: int = SEED_ABLATION,
    epochs: int = 60,
) -> dict:
    atur_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.time()

    X_tr_n, X_va_n = normalisasi(X_train, X_val)
    if pakai_aug:
        X_aug = augmentasi_imu(X_tr_n, rng)
        X_tr_use = np.concatenate([X_tr_n, X_aug], axis=0)
        y_tr_use = np.concatenate([y_train, y_train], axis=0)
    else:
        X_tr_use = X_tr_n
        y_tr_use = y_train

    xt_tr = torch.tensor(X_tr_use, dtype=torch.float32)
    yt_tr = torch.tensor(y_tr_use, dtype=torch.long)
    xt_va = torch.tensor(X_va_n, dtype=torch.float32)

    n_kelas = len(data.KELAS)
    counts = np.bincount(y_tr_use, minlength=n_kelas).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    bobot = len(y_tr_use) / (n_kelas * counts)
    ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(bobot, dtype=torch.float32))
    mse_loss = nn.MSELoss()

    model = Conv1dAE(in_ch=6, latent_dim=latent_dim, n_kelas=n_kelas, dropout=dropout).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    loader = DataLoader(TensorDataset(xt_tr, yt_tr), batch_size=16, shuffle=True)

    best_f1 = -1.0
    best_acc = 0.0
    best_recon = 0.0
    best_epoch = 1
    best_pred = None
    no_improve = 0
    patience = 12

    for ep in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            logits, x_rec, _ = model(bx.to(DEVICE))
            loss = ce_loss(logits, by.to(DEVICE)) + alpha_recon * mse_loss(x_rec, bx.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logits_v, x_rec_v, _ = model(xt_va.to(DEVICE))
            pred_v = logits_v.argmax(dim=1).cpu().numpy()
            rec_mse = float(mse_loss(x_rec_v, xt_va.to(DEVICE)).item())
        f1 = hitung_macro_f1(y_val, pred_v)
        acc = float((pred_v == y_val).mean())
        scheduler.step(f1)

        if f1 > best_f1:
            best_f1 = f1
            best_acc = acc
            best_recon = rec_mse
            best_epoch = ep
            best_pred = pred_v.copy()
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    durasi = round(time.time() - t0, 2)
    cm = np.zeros((n_kelas, n_kelas), dtype=int)
    for yt, yp in zip(y_val, best_pred):
        cm[int(yt), int(yp)] += 1

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{nama}] params={n_params} | val_acc={best_acc:.4f} | val_macro_f1={best_f1:.4f} "
        f"| recon_mse={best_recon:.4f} | epoch={best_epoch} | {durasi}s"
    )
    return {
        "varian": nama,
        "seed": seed,
        "latent_dim": latent_dim,
        "pakai_aug": pakai_aug,
        "alpha_recon": alpha_recon,
        "n_params": n_params,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "val_acc": round(best_acc, 6),
        "val_macro_f1": round(best_f1, 6),
        "val_recon_mse": round(best_recon, 6),
        "best_epoch": best_epoch,
        "durasi_detik": durasi,
        "f1_per_kelas": f1_per_kelas(y_val, best_pred),
        "confusion_matrix": cm.tolist(),
    }


def main() -> None:
    hasil = {}

    print("=== Ablation 1: Sakelar koreksi & geser label (seed=1) ===")
    Xtr0, ytr0, Xva0, yva0, _, _ = data.muat(geser_label=0, filter_kosong=False)
    hasil["A0_baku_geser0"] = jalankan_varian("A0_baku_geser0", Xtr0, ytr0, Xva0, yva0)

    Xtr1, ytr1, Xva1, yva1, _, _ = data.muat(geser_label=2, filter_kosong=False)
    hasil["A1_geser2"] = jalankan_varian("A1_geser2", Xtr1, ytr1, Xva1, yva1)

    Xtr2, ytr2, Xva2, yva2, _, _ = data.muat(koreksi=True)
    hasil["A2_filter_0imu"] = jalankan_varian("A2_filter_0imu", Xtr2, ytr2, Xva2, yva2)

    print("\n=== Ablation 2: Laten, Augmentasi & Loss Rekonstruksi AE (seed=1) ===")
    hasil["E0_latent32_noaug_recon05"] = hasil["A0_baku_geser0"]
    hasil["E1_latent32_aug_recon05"] = jalankan_varian(
        "E1_latent32_aug_recon05", Xtr0, ytr0, Xva0, yva0, latent_dim=32, pakai_aug=True, alpha_recon=0.5
    )
    hasil["E2_latent16_aug_recon05"] = jalankan_varian(
        "E2_latent16_aug_recon05", Xtr0, ytr0, Xva0, yva0, latent_dim=16, pakai_aug=True, alpha_recon=0.5
    )
    hasil["E3_latent32_noaug_norecon"] = jalankan_varian(
        "E3_latent32_noaug_norecon", Xtr0, ytr0, Xva0, yva0, latent_dim=32, pakai_aug=False, alpha_recon=0.0
    )

    out = AKAR / "results" / "ae" / "experimen_sprint2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nTersimpan di {out}")


if __name__ == "__main__":
    main()
