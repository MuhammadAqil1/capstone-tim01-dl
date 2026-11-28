"""Model CNN 1D untuk pengenalan aktivitas di depan meja.

NIM  : 122450102 — Daris Samudra
Jalur: cnn (Convolutional Neural Network 1D)

Arsitektur:
  - Dua blok konvolusi 1D (Conv1d → BatchNorm → ReLU → MaxPool → Dropout)
  - Satu blok fully-connected classifier (Flatten → Linear → ReLU → Dropout → Linear)
  - Input : [N, 100, 6]  →  permuted ke [N, 6, 100] untuk Conv1d
  - Output: logit [N, 6] (6 kelas aktivitas)

Alasan pemilihan CNN 1D:
  - Data IMU adalah deret waktu per fitur → Conv1d mampu menangkap pola lokal
    (mis. getaran saat mengetik) dengan receptive field terbatas.
  - Jauh lebih cepat dibanding LSTM untuk panjang sekuens 100.
  - BatchNorm: stabilisasi distribusi aktivasi antar-batch, mempercepat konvergensi.
  - MaxPool: reduksi dimensi temporal, translasi-invariant terhadap posisi puncak sinyal.
  - Dropout (p=0.3): regularisasi — dataset kecil (N_train~72) rentan overfitting.

    python models/122450102/run.py --seed 1 [--final]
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

from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM   = "122450102"
JALUR = "cnn"

DEVICE = torch.device("cpu")


# ==================================================================
# Utilitas
# ==================================================================

def atur_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def persiapkan_fitur(X: np.ndarray, nama: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim < 3:
        raise ValueError(
            f"{nama} harus berbentuk [N, T, F]. "
            f"Bentuk yang diterima: {X.shape}"
        )
    # Pastikan bentuk [N, T, F]
    X = X.reshape(X.shape[0], X.shape[1], -1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def normalisasi(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Z-score normalisasi statistik dari data latih (per fitur, per waktu-rata)."""
    mean = X_train.mean(axis=(0, 1), keepdims=True)   # [1, 1, F]
    std  = X_train.std(axis=(0, 1),  keepdims=True)
    std  = np.where(std < 1e-6, 1.0, std)
    X_train = (X_train - mean) / std
    X_val   = (X_val   - mean) / std
    if X_test is not None:
        X_test = (X_test - mean) / std
    return X_train, X_val, X_test


def hitung_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    skor = []
    for kelas in np.unique(np.concatenate([y_true, y_pred])):
        tp = int(np.sum((y_true == kelas) & (y_pred == kelas)))
        fp = int(np.sum((y_true != kelas) & (y_pred == kelas)))
        fn = int(np.sum((y_true == kelas) & (y_pred != kelas)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall    = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        skor.append(f1)
    return float(np.mean(skor))


# ==================================================================
# Model CNN 1D
# ==================================================================

class BlokKonvolusi(nn.Module):
    """Conv1d → BatchNorm1d → ReLU → MaxPool1d → Dropout."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int, pool: int, dropout: float):
        super().__init__()
        # padding='same' agar panjang temporal terjaga sebelum MaxPool
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size=kernel, padding=kernel // 2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.MaxPool1d(pool),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ModelCNN(nn.Module):
    """CNN 1D dua-blok untuk klasifikasi deret waktu IMU.

    Input : [N, C_in, T]  di mana C_in=6 (fitur), T=100 (frame)
    Output: [N, n_kelas]  logit

    Blok 1 : Conv1d(6→32, k=5) → BN → ReLU → MaxPool(2) → Drop(0.3)
              Panjang temporal: 100 → 50
    Blok 2 : Conv1d(32→64, k=3) → BN → ReLU → MaxPool(2) → Drop(0.3)
              Panjang temporal: 50 → 25
    FC     : Flatten(64×25=1600) → Linear(1600→128) → ReLU → Drop(0.5) → Linear(128→n_kelas)
    """

    def __init__(self, n_fitur: int, n_kelas: int, dropout_conv: float = 0.3, dropout_fc: float = 0.5):
        super().__init__()
        self.blok1 = BlokKonvolusi(n_fitur, 32, kernel=5, pool=2, dropout=dropout_conv)
        self.blok2 = BlokKonvolusi(32,      64, kernel=3, pool=2, dropout=dropout_conv)

        # Hitung panjang temporal setelah dua kali MaxPool(2): 100 → 50 → 25
        t_out = 100 // 2 // 2  # = 25
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * t_out, 128),
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(128, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, T, F] → permute ke [N, F, T] untuk Conv1d
        x = x.permute(0, 2, 1)
        x = self.blok1(x)
        x = self.blok2(x)
        return self.classifier(x)


# ==================================================================
# Latih & Prediksi
# ==================================================================

def latih_dan_prediksi(seed: int, final: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih CNN 1D dan kembalikan (pred_val, pred_test|None)."""
    atur_seed(seed)

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()

    Xtr = persiapkan_fitur(Xtr, "X_train")
    Xva = persiapkan_fitur(Xva, "X_val")
    Xte = persiapkan_fitur(Xte, "X_test") if final and Xte is not None else None

    ytr = np.asarray(ytr, dtype=np.int64).ravel()
    yva = np.asarray(yva, dtype=np.int64).ravel()

    assert len(Xtr) == len(ytr) and len(Xva) == len(yva), \
        "Jumlah sampel fitur dan label tidak sama."

    kelas = np.unique(ytr)
    n_kelas = len(kelas)
    assert n_kelas >= 2, f"Perlu minimal 2 kelas, ditemukan {n_kelas}."

    Xtr, Xva, Xte = normalisasi(Xtr, Xva, Xte)

    # --- Tensor & DataLoader ---
    X_train_t = torch.tensor(Xtr, dtype=torch.float32)
    y_train_t = torch.tensor(ytr, dtype=torch.long)
    X_valid_t = torch.tensor(Xva, dtype=torch.float32)

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=16, shuffle=True, generator=gen,
    )

    # --- Bangun model ---
    n_fitur = Xtr.shape[2]  # = 6
    model = ModelCNN(n_fitur=n_fitur, n_kelas=n_kelas).to(DEVICE)

    # --- Class weight (menangani ketidakseimbangan kelas) ---
    frek  = np.bincount(np.searchsorted(kelas, ytr), minlength=n_kelas)
    bobot = len(ytr) / (n_kelas * np.maximum(frek, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(bobot, dtype=torch.float32).to(DEVICE)
    )

    # Alasan pemilihan Adam:
    # - Adaptif LR per parameter → baik untuk CNN dengan banyak filter berbeda.
    # - weight_decay=1e-4: L2 regularisasi ringan mencegah bobot explode.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # LR scheduler: turunkan LR jika val-F1 tidak membaik selama 5 epoch
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=5, factor=0.5, min_lr=1e-5
    )

    # --- Training loop dengan early stopping ---
    epoch_maks       = 60
    patience_es      = 10
    terbaik_f1       = -1.0
    tanpa_perbaikan  = 0
    bobot_terbaik    = None

    for epoch in range(epoch_maks):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            # Gradient clipping: stabilisasi pelatihan pada dataset kecil
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Evaluasi validasi
        model.eval()
        with torch.no_grad():
            logit_val = model(X_valid_t.to(DEVICE))
            pred_idx  = logit_val.argmax(dim=1).cpu().numpy()

        pred_kelas = kelas[pred_idx]
        skor = hitung_macro_f1(yva, pred_kelas)
        scheduler.step(skor)

        print(f"Epoch {epoch + 1:02d}/{epoch_maks} | Macro-F1 val: {skor:.4f} "
              f"| LR: {optimizer.param_groups[0]['lr']:.2e}")

        if skor > terbaik_f1:
            terbaik_f1      = skor
            bobot_terbaik   = {k: v.detach().clone() for k, v in model.state_dict().items()}
            tanpa_perbaikan = 0
        else:
            tanpa_perbaikan += 1

        if tanpa_perbaikan >= patience_es:
            print(f"Early stopping aktif pada epoch {epoch + 1}. "
                  f"F1 terbaik: {terbaik_f1:.4f}")
            break

    # --- Prediksi dengan bobot terbaik ---
    if bobot_terbaik is not None:
        model.load_state_dict(bobot_terbaik)
    model.eval()

    with torch.no_grad():
        pred_val = kelas[model(X_valid_t.to(DEVICE)).argmax(dim=1).cpu().numpy()]
        pred_test = None
        if final and Xte is not None:
            X_test_t  = torch.tensor(Xte, dtype=torch.float32).to(DEVICE)
            pred_test = kelas[model(X_test_t).argmax(dim=1).cpu().numpy()]

    return pred_val, pred_test


# ==================================================================
# Main — kontrak run_all.py
# ==================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="CNN 1D — 122450102")
    ap.add_argument("--seed",      type=int, required=True)
    ap.add_argument("--final",     action="store_true",
                    help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
    durasi = time.time() - t0

    if durasi > 1200:
        print("PERINGATAN: Durasi pelatihan melebihi 20 menit.")

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    path_val = out / "pred_val.npy"
    np.save(path_val, pred_val)

    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim",       NIM,
        "--model",     JALUR,
        "--seed",      str(a.seed),
        "--pred-val",  str(path_val),
        "--durasi",    f"{durasi:.1f}",
        "--perangkat", a.perangkat,
    ]

    if pred_test is not None:
        path_test = out / "pred_test.npy"
        np.save(path_test, pred_test)
        perintah += ["--pred-test", str(path_test)]

    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
