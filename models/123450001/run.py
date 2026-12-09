"""Model Transformer Encoder untuk pengenalan aktivitas di depan meja.

NIM  : 123450001 — Rafi Diva Efangga
Jalur: trf (Transformer Encoder)

Arsitektur:
  - Input: sekuens IMU [N, 100, 6] (100 frame × 6 fitur)
  - Linear projection: 6 → d_model (embedding per frame)
  - Sinusoidal positional encoding
  - Transformer Encoder: 2 layer, 4 head, FFN 128
  - CLS token → LayerNorm → Linear → 6 kelas

Alasan pilihan:
  - Self-attention menangkap hubungan jarak jauh antar-frame tanpa bias rekursif.
  - Positional encoding sinusoidal tidak perlu dipelajari sehingga hemat parameter.
  - 2 layer encoder cukup untuk urutan pendek (100 frame) dan mencegah overfitting
    pada dataset kecil (72 sampel latih).

    python models/123450001/run.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import math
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

NIM = "123450001"
JALUR = "trf"

DEVICE = torch.device("cpu")

# ======================================================================
# Hiperparameter konfigurasi akhir
# ======================================================================
HIPER = {
    "d_model": 64,       # dimensi embedding
    "n_head": 4,         # jumlah attention head (d_model / n_head = 16)
    "n_layer": 2,        # jumlah TransformerEncoderLayer
    "d_ffn": 128,        # dimensi feed-forward network
    "dropout": 0.1,      # dropout rate (hasil grid, lihat catatan.md)
    "lr": 1e-3,          # learning rate AdamW (hasil grid)
    "weight_decay": 1e-3,
    "batch_size": 16,
    "epoch_maks": 50,
    "patience": 10,
    "pos_enc": True,     # ablation: False = tanpa positional encoding
    "pool": "cls",       # ablation: "cls" | "mean"
    "patch_size": 5,     # Sprint 2: 5 (temporal patch 0.5 s → 20 token; hasil ablation)
    "use_deriv_feat": False,  # Sprint 2: True = tambah magnitude + turunan 1 (14 fitur)
    "aug_std": 0.0,      # Sprint 2: >0 = jitter + scaling saat training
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
    if X.ndim != 3:
        raise ValueError(
            f"{nama} harus [N, T, F], diterima bentuk {X.shape}"
        )
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if use_deriv:
        acc_mag = np.linalg.norm(X[:, :, 0:3], axis=2, keepdims=True)
        gyro_mag = np.linalg.norm(X[:, :, 3:6], axis=2, keepdims=True)
        diff = np.diff(X, axis=1, prepend=X[:, :1, :])
        X = np.concatenate([X, acc_mag, gyro_mag, diff], axis=2)
    return X


def normalisasi(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray | None = None,
) -> tuple:
    mean = X_train.mean(axis=(0, 1), keepdims=True)   # [1, 1, F]
    std = X_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    X_train = (X_train - mean) / std
    X_val = (X_val - mean) / std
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
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        skor.append(f1)
    return float(np.mean(skor))


# ======================================================================
# Model Transformer Encoder untuk data sekuens IMU
# ======================================================================

class PosEncSinusoidal(nn.Module):
    """Positional encoding sinusoidal (Vaswani et al., 2017).

    Tidak perlu dipelajari → lebih hemat parameter dan lebih stabil
    pada sekuens dengan panjang tetap (100 frame).
    """

    def __init__(self, d_model: int, maks_panjang: int = 200) -> None:
        super().__init__()
        pe = torch.zeros(maks_panjang, d_model)
        pos = torch.arange(0, maks_panjang, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, L, d]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, d]
        return x + self.pe[:, : x.size(1)]


class ModelTransformer(nn.Module):
    """Transformer Encoder kecil untuk klasifikasi aktivitas IMU.

    Alasan arsitektur:
    - Linear projection (6→d_model): mempelajari representasi embedding
      per frame IMU sebelum masuk self-attention.
    - CLS token: menggabungkan seluruh informasi sekuens menjadi satu
      vektor klasifikasi (pola ViT/BERT).
    - 2 encoder layer: kapasitas cukup untuk urutan pendek 100 frame;
      lebih dari ini berisiko overfitting pada 72 sampel latih.
    - Pre-norm (norm_first=True): pelatihan lebih stabil tanpa LR warm-up.
    - Dropout 0.2: regularisasi ringan pada dataset kecil.
    """

    def __init__(
        self,
        input_size: int,
        d_model: int,
        n_head: int,
        n_layer: int,
        d_ffn: int,
        jumlah_kelas: int,
        dropout: float,
        pos_enc: bool = True,
        pool: str = "cls",
        patch_size: int = 1,
    ) -> None:
        super().__init__()
        self.use_pos = pos_enc
        self.pool = pool
        self.patch_size = patch_size
        # Proyeksi fitur IMU ke ruang embedding (frame-wise atau temporal patch)
        if patch_size > 1:
            self.proyeksi = nn.Conv1d(
                input_size, d_model, kernel_size=patch_size, stride=patch_size
            )
        else:
            self.proyeksi = nn.Linear(input_size, d_model)
        # CLS token yang dapat dipelajari
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        # Positional encoding sinusoidal
        self.pos_enc = PosEncSinusoidal(d_model)
        # Transformer Encoder
        lapisan = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_head,
            dim_feedforward=d_ffn,
            dropout=dropout,
            batch_first=True,
            norm_first=True,   # pre-norm lebih stabil
        )
        self.encoder = nn.TransformerEncoder(
            lapisan,
            num_layers=n_layer,
            enable_nested_tensor=False,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, jumlah_kelas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, F]  →  proyeksi ke [B, L_token, d]
        if self.patch_size > 1:
            x = self.proyeksi(x.transpose(1, 2)).transpose(1, 2)
        else:
            x = self.proyeksi(x)
        # Tambah CLS token: [B, T+1, d]
        cls = self.cls_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        # Positional encoding
        if self.use_pos:
            x = self.pos_enc(x)
        # Transformer encoder
        x = self.encoder(x)
        # CLS (posisi 0) atau mean pooling atas frame
        rep = x[:, 0] if self.pool == "cls" else x[:, 1:].mean(dim=1)
        cls_repr = self.norm(rep)
        cls_repr = self.dropout(cls_repr)
        return self.classifier(cls_repr)


# ======================================================================
# Fungsi utama: latih dan prediksi
# ======================================================================

def latih_dan_prediksi(
    seed: int,
    final: bool = False,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih Transformer Encoder dan kembalikan prediksi val (dan test jika final)."""
    atur_seed(seed)

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()

    use_deriv = HIPER.get("use_deriv_feat", False)
    Xtr = persiapkan_fitur(Xtr, "X_train", use_deriv=use_deriv)
    Xva = persiapkan_fitur(Xva, "X_val", use_deriv=use_deriv)
    Xte = persiapkan_fitur(Xte, "X_test", use_deriv=use_deriv) if final and Xte is not None else None

    ytr = np.asarray(ytr, dtype=np.int64).ravel()
    yva = np.asarray(yva, dtype=np.int64).ravel()

    assert len(Xtr) == len(ytr) and len(Xva) == len(yva), \
        "Jumlah sampel fitur dan label tidak sama."

    kelas = np.unique(ytr)
    jumlah_kelas = len(kelas)
    assert jumlah_kelas >= 2, f"Minimal 2 kelas, ditemukan {jumlah_kelas}."

    Xtr, Xva, Xte = normalisasi(Xtr, Xva, Xte)

    # --- DataLoader ---
    X_train_t = torch.tensor(Xtr, dtype=torch.float32)
    y_train_t = torch.tensor(ytr, dtype=torch.long)
    X_val_t = torch.tensor(Xva, dtype=torch.float32)

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=HIPER["batch_size"],
        shuffle=True,
        generator=gen,
    )

    # --- Model ---
    model = ModelTransformer(
        input_size=Xtr.shape[2],
        d_model=HIPER["d_model"],
        n_head=HIPER["n_head"],
        n_layer=HIPER["n_layer"],
        d_ffn=HIPER["d_ffn"],
        jumlah_kelas=jumlah_kelas,
        dropout=HIPER["dropout"],
        pos_enc=HIPER["pos_enc"],
        pool=HIPER["pool"],
        patch_size=HIPER.get("patch_size", 1),
    ).to(DEVICE)

    # Class weight (menangani ketidakseimbangan)
    frek = np.bincount(np.searchsorted(kelas, ytr), minlength=jumlah_kelas)
    bobot = len(ytr) / (jumlah_kelas * np.maximum(frek, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(bobot, dtype=torch.float32)
    )

    # AdamW: weight decay terpisah dari update gradien adaptif → lebih efektif
    # dari Adam+L2 untuk Transformer (Loshchilov & Hutter, 2019).
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=HIPER["lr"],
        weight_decay=HIPER["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=HIPER["epoch_maks"], eta_min=1e-5
    )

    # --- Training loop dengan early stopping ---
    terbaik_f1 = -1.0
    tanpa_perbaikan = 0
    bobot_terbaik = None

    aug_std = HIPER.get("aug_std", 0.0)
    for epoch in range(HIPER["epoch_maks"]):
        model.train()
        for xb, yb in loader:
            if aug_std > 0.0:
                scale = 1.0 + torch.randn(xb.size(0), 1, xb.size(2)) * aug_std
                xb = xb * scale + torch.randn_like(xb) * aug_std
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            logit = model(X_val_t)
            pred_idx = logit.argmax(dim=1).numpy()

        # Konversi indeks ke label kelas asli
        pred_label = kelas[pred_idx]
        skor = hitung_macro_f1(yva, pred_label)
        print(f"Epoch {epoch + 1:02d}/{HIPER['epoch_maks']} | Macro-F1: {skor:.4f}")

        if skor > terbaik_f1:
            terbaik_f1 = skor
            bobot_terbaik = {k: v.detach().clone() for k, v in model.state_dict().items()}
            tanpa_perbaikan = 0
        else:
            tanpa_perbaikan += 1

        if tanpa_perbaikan >= HIPER["patience"]:
            print(f"Early stopping aktif pada epoch {epoch + 1}.")
            break

    # --- Prediksi dengan bobot terbaik ---
    model.load_state_dict(bobot_terbaik)
    model.eval()

    with torch.no_grad():
        pred_val = kelas[model(X_val_t).argmax(dim=1).numpy()]
        pred_test = None
        if final and Xte is not None:
            X_test_t = torch.tensor(Xte, dtype=torch.float32)
            pred_test = kelas[model(X_test_t).argmax(dim=1).numpy()]

    print(f"Seed {seed} selesai — val Macro-F1 terbaik: {terbaik_f1:.4f}")
    return pred_val, pred_test


# ======================================================================
# Main — kontrak run_all.py
# ======================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Transformer Encoder — 123450001")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--final", action="store_true",
        help="sprint terakhir: evaluasi data uji sekali"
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
        "--nim", NIM,
        "--model", JALUR,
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
