"""Model Autoencoder 1D (Conv1dAE) untuk pengenalan aktivitas di depan meja.

NIM / Folder: ae (Jalur AE — Sprint 2)
Jalur       : ae

Konfigurasi akhir Sprint 2 (terpilih dari ablation models/ae/sprint2_experimen.py):
- Arsitektur: 1D Convolutional Autoencoder (latent_dim=32, 75.564 parameter)
- Loss      : CrossEntropyLoss (class weighted) + 0.5 * MSELoss (rekonstruksi IMU)
- Augmentasi: Gaussian jitter (sigma=0.05) + time shift (+/-5 frame)
- Regularisasi: Dropout(0.4) + BatchNorm1d + AdamW (lr=1e-3, weight_decay=1e-3)

    python models/ae/run.py --seed 1
    python models/ae/run.py --seed 2
    python models/ae/run.py --seed 3
"""
from __future__ import annotations

import argparse
import subprocess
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

NIM = "ae"
JALUR = "ae"
DEVICE = torch.device("cpu")


def atur_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def normalisasi(
    X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray | None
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


class Conv1dAE(nn.Module):
    """1D Convolutional Autoencoder + Classifier Head atas representasi laten."""

    def __init__(self, in_ch: int = 6, latent_dim: int = 32, n_kelas: int = 6, dropout: float = 0.4) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc_latent = nn.Linear(64, latent_dim)
        self.fc_dec = nn.Sequential(nn.Linear(latent_dim, 64 * 25), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose1d(32, in_ch, kernel_size=4, stride=2, padding=1),
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(latent_dim, n_kelas))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xc = x.transpose(1, 2)
        h = self.encoder(xc)
        z = torch.relu(self.fc_latent(self.pool(h).flatten(1)))
        d = self.fc_dec(z).view(-1, 64, 25)
        x_recon = self.decoder(d).transpose(1, 2)
        return self.classifier(z), x_recon


def latih_dan_prediksi(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray | None,
    seed: int,
    final: bool,
    epochs: int = 60,
    alpha_recon: float = 0.5,
) -> tuple[np.ndarray, np.ndarray | None]:
    atur_seed(seed)
    rng = np.random.default_rng(seed)

    X_tr_n, X_va_n, X_te_n = normalisasi(X_train, X_val, X_test)
    X_aug = augmentasi_imu(X_tr_n, rng)
    X_tr_use = np.concatenate([X_tr_n, X_aug], axis=0)
    y_tr_use = np.concatenate([y_train, y_train], axis=0)

    xt_tr = torch.tensor(X_tr_use, dtype=torch.float32)
    yt_tr = torch.tensor(y_tr_use, dtype=torch.long)
    xt_va = torch.tensor(X_va_n, dtype=torch.float32)
    xt_te = torch.tensor(X_te_n, dtype=torch.float32) if (final and X_te_n is not None) else None

    n_kelas = int(max(y_train.max(), y_val.max())) + 1
    counts = np.bincount(y_tr_use, minlength=n_kelas).astype(np.float32)
    counts = np.where(counts == 0, 1.0, counts)
    bobot = len(y_tr_use) / (n_kelas * counts)
    ce_loss = nn.CrossEntropyLoss(weight=torch.tensor(bobot, dtype=torch.float32))
    mse_loss = nn.MSELoss()

    model = Conv1dAE(in_ch=6, latent_dim=32, n_kelas=n_kelas, dropout=0.4).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=5)
    loader = DataLoader(TensorDataset(xt_tr, yt_tr), batch_size=16, shuffle=True)

    best_f1 = -1.0
    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    no_improve = 0
    patience = 12

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            logits, x_rec = model(bx.to(DEVICE))
            loss = ce_loss(logits, by.to(DEVICE)) + alpha_recon * mse_loss(x_rec, bx.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += float(loss.item()) * len(by)

        model.eval()
        with torch.no_grad():
            logits_v, _ = model(xt_va.to(DEVICE))
            pred_v = logits_v.argmax(dim=1).cpu().numpy()

        f1 = hitung_macro_f1(y_val, pred_v)
        acc = float((pred_v == y_val).mean())
        scheduler.step(f1)

        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if ep == 1 or ep % 10 == 0 or no_improve >= patience:
            print(f"  Epoch {ep:02d}/{epochs} | loss={tot_loss / len(y_tr_use):.4f} | val_acc={acc:.4f} | val_macro_f1={f1:.4f}")
        if no_improve >= patience:
            print(f"  Early stopping di epoch {ep} (best val_macro_f1={best_f1:.4f})")
            break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred_val = model(xt_va.to(DEVICE))[0].argmax(dim=1).cpu().numpy().astype(np.int64)
        pred_test = model(xt_te.to(DEVICE))[0].argmax(dim=1).cpu().numpy().astype(np.int64) if xt_te is not None else None
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser(description="Jalur AE (Conv1d Autoencoder) untuk aktivitas meja")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    Xtr, ytr, Xva, yva, Xte, _ = data.muat()
    print(f"Melatih Conv1dAE (seed={a.seed})...")
    pred_val, pred_test = latih_dan_prediksi(
        np.asarray(Xtr, dtype=np.float32),
        np.asarray(ytr, dtype=np.int64),
        np.asarray(Xva, dtype=np.float32),
        np.asarray(yva, dtype=np.int64),
        np.asarray(Xte, dtype=np.float32) if Xte is not None else None,
        seed=a.seed,
        final=a.final,
    )
    durasi = time.time() - t0

    keluar = AKAR / "results" / NIM
    keluar.mkdir(parents=True, exist_ok=True)
    np.save(keluar / "pred_val.npy", pred_val)
    cmd = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
        "--pred-val", str(keluar / "pred_val.npy"),
        "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        np.save(keluar / "pred_test.npy", pred_test)
        cmd += ["--pred-test", str(keluar / "pred_test.npy")]

    subprocess.run(cmd, check=True, cwd=AKAR)
    print(f"Selesai dalam {durasi:.1f} s -> results/{NIM}/metrics.json")


if __name__ == "__main__":
    main()
