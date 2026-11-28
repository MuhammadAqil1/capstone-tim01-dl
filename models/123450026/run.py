"""Model GRU bidirectional untuk pengenalan aktivitas di depan meja.

NIM  : 123450026
Jalur: rnn (GRU)

    python models/123450026/run.py --seed 1
    python models/123450026/run.py --seed 2
    python models/123450026/run.py --seed 3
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

NIM = "123450026"
JALUR = "rnn"

DEVICE = torch.device("cpu")


# ==================================================================
# Utilitas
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
            f"{nama} harus berbentuk [N, T, F]. "
            f"Bentuk yang diterima: {X.shape}"
        )
    X = X.reshape(X.shape[0], X.shape[1], -1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def normalisasi(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    mean = X_train.mean(axis=(0, 1), keepdims=True)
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
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        skor.append(f1)
    return float(np.mean(skor))


# ==================================================================
# Model GRU Bidirectional
# ==================================================================

class ModelGRU(nn.Module):
    """GRU bidirectional 2 layer untuk klasifikasi sekuens IMU.

    Alasan arsitektur:
    - GRU: lebih ringan dari LSTM (tidak ada cell state), konvergensi
      lebih cepat pada dataset kecil (96 kondisi).
    - Bidirectional: menangkap konteks gerakan dari dua arah waktu.
    - 2 layer: kapasitas representasi lebih tinggi tanpa overfitting.
    - Dropout 0.4 antar layer + sebelum classifier: regularisasi
      karena data latih hanya ~72 sampel (6 partisipan × 12 kondisi).
    - Global average pooling (mean hidden states) alih-alih hanya
      state terakhir: memanfaatkan seluruh urutan waktu.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        jumlah_kelas: int,
        dropout: float = 0.4,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        # hidden_size * 2 karena bidirectional
        self.classifier = nn.Linear(hidden_size * 2, jumlah_kelas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output, _ = self.gru(x)                    # [B, T, H*2]
        fitur = output.mean(dim=1)                  # global mean pooling
        fitur = self.dropout(fitur)
        return self.classifier(fitur)


# ==================================================================
# Latih & Prediksi
# ==================================================================

def latih_dan_prediksi(
    seed: int,
    final: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    atur_seed(seed)

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()

    Xtr = persiapkan_fitur(Xtr, "X_train")
    Xva = persiapkan_fitur(Xva, "X_val")
    Xte = persiapkan_fitur(Xte, "X_test") if final and Xte is not None else None

    ytr = np.asarray(ytr, dtype=np.int64).ravel()
    yva = np.asarray(yva, dtype=np.int64).ravel()

    assert len(Xtr) == len(ytr) and len(Xva) == len(yva), \
        "Jumlah fitur dan label tidak sama."

    kelas = np.unique(ytr)
    jumlah_kelas = len(kelas)
    assert jumlah_kelas >= 2, f"Perlu minimal 2 kelas, ditemukan {jumlah_kelas}."

    Xtr, Xva, Xte = normalisasi(Xtr, Xva, Xte)

    # --- DataLoader ---
    X_train_t = torch.tensor(Xtr, dtype=torch.float32)
    y_train_t = torch.tensor(ytr, dtype=torch.long)
    X_valid_t = torch.tensor(Xva, dtype=torch.float32)

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=16, shuffle=True, generator=gen,
    )

    # --- Model ---
    model = ModelGRU(
        input_size=Xtr.shape[2],
        hidden_size=64,
        jumlah_kelas=jumlah_kelas,
        dropout=0.4,
    ).to(DEVICE)

    # Class weight untuk menangani ketidakseimbangan kelas
    frek = np.bincount(np.searchsorted(kelas, ytr), minlength=jumlah_kelas)
    bobot = len(ytr) / (jumlah_kelas * np.maximum(frek, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(bobot, dtype=torch.float32)
    )

    # AdamW: Adam + weight decay bawaan (lebih stabil dari Adam + L2 manual)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=1e-3
    )

    # ReduceLROnPlateau: turunkan LR bila val_f1 stagnan 4 epoch
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=4
    )

    # --- Training loop dengan early stopping ---
    epoch_maks = 50
    patience = 10
    terbaik_f1 = -1.0
    tanpa_perbaikan = 0
    bobot_terbaik = None

    for epoch in range(epoch_maks):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            logit = model(X_valid_t)
            pred_idx = logit.argmax(dim=1).numpy()
        pred_kelas = kelas[pred_idx]
        skor = hitung_macro_f1(yva, pred_kelas)
        scheduler.step(skor)

        print(f"Epoch {epoch + 1:02d}/{epoch_maks} | Macro-F1: {skor:.4f}")

        if skor > terbaik_f1:
            terbaik_f1 = skor
            bobot_terbaik = {
                k: v.detach().clone() for k, v in model.state_dict().items()
            }
            tanpa_perbaikan = 0
        else:
            tanpa_perbaikan += 1

        if tanpa_perbaikan >= patience:
            print(f"Early stopping aktif di epoch {epoch + 1}.")
            break

    # --- Prediksi dengan bobot terbaik ---
    model.load_state_dict(bobot_terbaik)
    model.eval()

    with torch.no_grad():
        pred_val = kelas[model(X_valid_t).argmax(dim=1).numpy()]
        pred_test = None
        if final and Xte is not None:
            X_test_t = torch.tensor(Xte, dtype=torch.float32)
            pred_test = kelas[model(X_test_t).argmax(dim=1).numpy()]

    print(f"Best val Macro-F1: {terbaik_f1:.4f}")
    return pred_val, pred_test


# ==================================================================
# Main — kontrak run_all.py
# ==================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="GRU Bidirectional — 123450026")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--final", action="store_true",
        help="sprint terakhir: evaluasi data uji sekali",
    )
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
        "--nim", NIM, "--model", JALUR,
        "--seed", str(a.seed),
        "--pred-val", str(path_val),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", a.perangkat,
    ]

    if pred_test is not None:
        path_test = out / "pred_test.npy"
        np.save(path_test, pred_test)
        perintah += ["--pred-test", str(path_test)]

    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
