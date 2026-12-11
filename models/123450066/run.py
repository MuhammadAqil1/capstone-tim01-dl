"""Model Patch-BiLSTM untuk pengenalan aktivitas di depan meja (Sprint 2).

NIM  : 123450066 — Muhammad Aqil Ramadhan
Jalur: rnn (Recurrent Neural Network)

Arsitektur Sprint 2:
  - Fitur       : 14 kanal (6 IMU + magnitudo ||a||, ||g|| + 6 turunan dx/dt), Z-score latih
  - Patch Stem  : Conv1d(14 -> 32, kernel=4, stride=4) + GELU + Dropout(0.2)
                  -> mengompres 100 frame menjadi 25 token temporal (@ 0.4 s/token)
  - Rekursif    : BiLSTM 2 layer (hidden=32, bidirectional=True) + LayerNorm(64)
  - Readout     : Global Mean + Max Pooling [B, 128] (mengganti last-step Sprint 1)
  - Classifier  : Dropout(0.2) -> Linear(128 -> 6)
  - Optimisasi  : AdamW (lr=1e-3, wd=1e-3) + CosineAnnealingLR + class weight + grad clip

    python models/123450066/run.py --seed 1 [--final]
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

NIM = "123450066"
JALUR = "rnn"
DEVICE = torch.device("cpu")

# ======================================================================
# Hiperparameter konfigurasi akhir Sprint 2
# ======================================================================
HIPER = {
    "jenis": "lstm",         # "lstm" | "gru"
    "hidden_size": 32,       # diturunkan dari 64 (Sprint 1) agar hemat parameter
    "num_layers": 2,
    "bidirectional": True,
    "patch_size": 4,         # 4 -> Conv1d kernel=4, stride=4 (25 token @ 0.4 s); 1 = frame-wise
    "pool": "meanmax",       # "meanmax" | "mean" | "last"
    "dropout": 0.2,
    "lr": 1e-3,
    "weight_decay": 1e-3,
    "batch_size": 16,
    "epoch_maks": 60,
    "patience": 15,
    "use_deriv_feat": True,  # Sprint 2: 14 kanal (IMU + ||a||, ||g|| + dx/dt)
    "aug_std": 0.0,          # >0: jitter + scaling saat training
    "koreksi": None,         # sakelar data.muat(): None (baku), True (buang 0-IMU)
    "geser_label": 0,        # sakelar data.muat(): 0 (baku), 2 (geser intra-blok)
}


# ======================================================================
# Utilitas
# ======================================================================

def atur_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def persiapkan_fitur(X: np.ndarray, nama: str, use_deriv: bool = False) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if X.ndim < 3:
        raise ValueError(
            f"{nama} harus berbentuk [N, T, F] atau [N, T, ...]. "
            f"Bentuk yang diterima: {X.shape}"
        )
    X = X.reshape(X.shape[0], X.shape[1], -1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if use_deriv:
        acc_mag = np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True)
        gyro_mag = np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)
        diff = np.diff(X, axis=1, prepend=X[:, :1, :])
        X = np.concatenate([X, acc_mag, gyro_mag, diff], axis=2)
    return X


def normalisasi(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray | None = None):
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
    if X_test is not None:
        X_test = (X_test - mean) / std
    return X_train, X_val, X_test


def augmentasi_batch(xb: torch.Tensor, aug_std: float) -> torch.Tensor:
    if aug_std <= 0.0:
        return xb
    noise = torch.randn_like(xb) * aug_std
    scale = 1.0 + torch.randn(xb.size(0), 1, xb.size(2), device=xb.device) * aug_std
    return xb * scale + noise


def hitung_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    skor = []
    for kelas in np.unique(np.concatenate([y_true, y_pred])):
        tp = int(np.sum((y_true == kelas) & (y_pred == kelas)))
        fp = int(np.sum((y_true != kelas) & (y_pred == kelas)))
        fn = int(np.sum((y_true == kelas) & (y_pred != kelas)))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        skor.append(f1)
    return float(np.mean(skor))


# ======================================================================
# Model Patch-RNN (BiLSTM / BiGRU)
# ======================================================================

class ModelPatchRNN(nn.Module):
    """Temporal Patch + Bidirectional RNN dengan Global Mean+Max Pooling.

    Alasan arsitektur Sprint 2:
    - Temporal patch (Conv1d stride=4): mengompres 100 frame menjadi 25 token 0.4 s
      untuk meredam derau 10 Hz sebelum diproses sel rekursif.
    - BiLSTM 2-layer hidden=32: memangkas parameter dari ~138k (Sprint 1) ke ~43.7k
      agar tidak overfit pada 72 sampel latih.
    - Global Mean+Max Pooling: menggabungkan dinamika keseluruhan dan puncak gerak
      secara simetris untuk forward & backward state (mengatasi bias output[:, -1, :]).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        jumlah_kelas: int,
        num_layers: int = 2,
        dropout: float = 0.2,
        jenis: str = "lstm",
        bidirectional: bool = True,
        patch_size: int = 4,
        pool: str = "meanmax",
    ) -> None:
        super().__init__()
        self.pool = pool
        if patch_size > 1:
            self.stem: nn.Module | None = nn.Sequential(
                nn.Conv1d(input_size, hidden_size, kernel_size=patch_size, stride=patch_size),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            rnn_in = hidden_size
        else:
            self.stem = None
            rnn_in = input_size

        cls_map = {"lstm": nn.LSTM, "gru": nn.GRU}
        if jenis not in cls_map:
            raise ValueError(f"jenis harus lstm atau gru, diterima {jenis}")

        self.rnn = cls_map[jenis](
            input_size=rnn_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        d_out = hidden_size * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(d_out)
        head_in = d_out * 2 if pool == "meanmax" else d_out
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(head_in, jumlah_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.stem is not None:
            x = self.stem(x.transpose(1, 2)).transpose(1, 2)
        out, _ = self.rnn(x)
        out = self.norm(out)
        if self.pool == "meanmax":
            fitur = torch.cat([out.mean(dim=1), out.max(dim=1).values], dim=1)
        elif self.pool == "mean":
            fitur = out.mean(dim=1)
        elif self.pool == "last":
            fitur = out[:, -1, :]
        else:
            raise ValueError(f"pool tidak dikenal: {self.pool}")
        return self.head(fitur)


# ======================================================================
# Latih & Prediksi
# ======================================================================

def latih_dan_prediksi(seed: int, final: bool = False, kembalikan_info: bool = False):
    atur_seed(seed)

    Xtr, ytr, Xva, yva, Xte, _ = data.muat(
        koreksi=HIPER["koreksi"],
        geser_label=int(HIPER["geser_label"]),
    )

    use_deriv = bool(HIPER["use_deriv_feat"])
    Xtr = persiapkan_fitur(Xtr, "X_train", use_deriv=use_deriv)
    Xva = persiapkan_fitur(Xva, "X_val", use_deriv=use_deriv)
    Xte = persiapkan_fitur(Xte, "X_test", use_deriv=use_deriv) if final and Xte is not None else None

    ytr = np.asarray(ytr, dtype=np.int64).ravel()
    yva = np.asarray(yva, dtype=np.int64).ravel()

    assert len(Xtr) == len(ytr) and len(Xva) == len(yva), "Jumlah fitur dan label tidak sama."

    kelas = np.unique(ytr)
    jumlah_kelas = len(kelas)
    assert jumlah_kelas >= 2, f"Perlu minimal 2 kelas, ditemukan {jumlah_kelas}."

    Xtr, Xva, Xte = normalisasi(Xtr, Xva, Xte)

    X_train_t = torch.tensor(Xtr, dtype=torch.float32)
    y_train_t = torch.tensor(ytr, dtype=torch.long)
    X_valid_t = torch.tensor(Xva, dtype=torch.float32)

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=int(HIPER["batch_size"]),
        shuffle=True,
        generator=gen,
    )

    model = ModelPatchRNN(
        input_size=Xtr.shape[2],
        hidden_size=int(HIPER["hidden_size"]),
        jumlah_kelas=jumlah_kelas,
        num_layers=int(HIPER["num_layers"]),
        dropout=float(HIPER["dropout"]),
        jenis=str(HIPER["jenis"]),
        bidirectional=bool(HIPER["bidirectional"]),
        patch_size=int(HIPER["patch_size"]),
        pool=str(HIPER["pool"]),
    ).to(DEVICE)

    frek = np.bincount(np.searchsorted(kelas, ytr), minlength=jumlah_kelas)
    bobot = len(ytr) / (jumlah_kelas * np.maximum(frek, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(bobot, dtype=torch.float32))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(HIPER["lr"]),
        weight_decay=float(HIPER["weight_decay"]),
    )
    epoch_maks = int(HIPER["epoch_maks"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epoch_maks, eta_min=1e-5
    )

    patience = int(HIPER["patience"])
    aug_std = float(HIPER["aug_std"])
    terbaik = -1.0
    epoch_terbaik = 0
    tanpa_perbaikan = 0
    bobot_terbaik = None

    for epoch in range(epoch_maks):
        model.train()
        for xb, yb in loader:
            xb_in = augmentasi_batch(xb, aug_std)
            optimizer.zero_grad()
            loss = criterion(model(xb_in), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            pred = model(X_valid_t).argmax(dim=1).numpy()
        skor = hitung_macro_f1(yva, kelas[pred])
        print(f"Epoch {epoch + 1:02d}/{epoch_maks} | Macro-F1: {skor:.4f}")

        if skor > terbaik:
            terbaik = skor
            epoch_terbaik = epoch + 1
            bobot_terbaik = {k: v.detach().clone() for k, v in model.state_dict().items()}
            tanpa_perbaikan = 0
        else:
            tanpa_perbaikan += 1

        if tanpa_perbaikan >= patience:
            print("Early stopping aktif.")
            break

    assert bobot_terbaik is not None
    model.load_state_dict(bobot_terbaik)
    model.eval()

    with torch.no_grad():
        pred_val = kelas[model(X_valid_t).argmax(dim=1).numpy()]
        pred_test = None
        if final and Xte is not None:
            X_test_t = torch.tensor(Xte, dtype=torch.float32)
            pred_test = kelas[model(X_test_t).argmax(dim=1).numpy()]

    if kembalikan_info:
        n_params = sum(p.numel() for p in model.parameters())
        info = {
            "y_val": yva,
            "epoch_terbaik": epoch_terbaik,
            "n_params": int(n_params),
            "n_train": int(len(Xtr)),
            "n_val": int(len(Xva)),
        }
        return pred_val, pred_test, info

    return pred_val, pred_test


# ======================================================================
# Main — kontrak run_all.py
# ======================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Patch-BiLSTM — 123450066 (Sprint 2)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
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
