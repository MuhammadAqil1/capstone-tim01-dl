"""Model CNN 1D Multi-Scale Dilated Residual untuk pengenalan aktivitas di depan meja.

NIM  : 122450102 — Daris Samudra
Jalur: cnn (Convolutional Neural Network 1D)
Sprint: 2 (penyempurnaan dari temuan Sprint 1)

Penyempurnaan Sprint 2 dibanding Sprint 1:
  - Mengganti Flatten(64×25=1600) → Linear(1600→128) (213.094 parameter) dengan
    Multi-Scale Dilated Stem (k=3, k=5, k=5 dilation=2) + Residual Dilated Block
    + Global Average & Max Pooling (GAP+GMP) → 34.030 parameter (6,3× lebih ringkas).
  - Mengganti Adam + ReduceLROnPlateau dengan AdamW (weight_decay=5e-3) +
    CosineAnnealingLR serta dropout seragam 0.20 untuk regularisasi lebih stabil.
  - Tetap memakai kontrak protokol tim yang dibekukan (src.protokol.data.muat()).

    python models/122450102/run.py --seed 1
    python models/122450102/run.py --seed 2
    python models/122450102/run.py --seed 3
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

NIM = "122450102"
JALUR = "cnn"

DEVICE = torch.device("cpu")

# ==================================================================
# Hiperparameter konfigurasi akhir Sprint 2
# ==================================================================
HIPER: dict = {
    "arch": "dilated_ms",      # "dilated_ms" (Sprint 2) | "sprint1_flatten" (pembanding)
    "base_ch": 24,
    "mid_ch": 64,
    "dropout": 0.20,
    "dropout_fc": 0.50,        # hanya dipakai jika arch == "sprint1_flatten"
    "lr": 1e-3,
    "weight_decay": 5e-3,
    "optimizer": "adamw",      # "adamw" | "adam"
    "scheduler": "cosine",     # "cosine" | "plateau"
    "batch_size": 16,
    "epoch_maks": 50,
    "patience": 12,
    "aug_noise": 0.0,          # C0: tanpa augmentasi (hasil ablation C0 vs C1)
    "aug_scale": 0.0,
    "aug_shift": 0,
    "label_shift": 0,          # 0 = protokol tim apa adanya; >0 hanya untuk ablation A0/A1
    "only_classes": None,      # None = semua 6 kelas; list int hanya untuk diagnostik kelas sulit
}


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
            f"{nama} harus berbentuk [N, T, F]. Bentuk yang diterima: {X.shape}"
        )
    X = X.reshape(X.shape[0], X.shape[1], -1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X


def normalisasi(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Z-score normalisasi statistik dari data latih."""
    mean = X_train.mean(axis=(0, 1), keepdims=True)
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


def augmentasi_imu(
    xb: torch.Tensor,
    noise: float = 0.0,
    scale: float = 0.0,
    shift: int = 0,
) -> torch.Tensor:
    """Augmentasi ringan deret waktu IMU saat pelatihan (ablation C0/C1)."""
    if noise <= 0 and scale <= 0 and shift <= 0:
        return xb
    B, _, F = xb.shape
    out = xb.clone()
    if shift > 0:
        shifts = torch.randint(-shift, shift + 1, (B,))
        for idx, s in enumerate(shifts.tolist()):
            if s != 0:
                out[idx] = torch.roll(out[idx], shifts=s, dims=0)
    if scale > 0:
        out = out * (1.0 + torch.randn(B, 1, F, device=out.device) * scale)
    if noise > 0:
        out = out + torch.randn_like(out) * noise
    return out


def muat_dengan_geser_label(shift: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pemuat khusus ablation A0/A1: pasangkan label kondisi k dengan IMU kondisi k+shift."""
    kondisi_list = data._baca_label()
    t_imu, fitur_imu = data._baca_imu()
    blocks: dict[str, list[dict]] = {}
    for k in kondisi_list:
        blocks.setdefault(k["partisipan"], []).append(k)

    X_all, y_all, pid_all = [], [], []
    for pid, rows in blocks.items():
        rows = sorted(rows, key=lambda r: r["no"])
        batas = len(rows) - shift if shift > 0 else len(rows)
        for idx in range(batas):
            lbl = rows[idx]
            sig = rows[idx + shift]
            seq = data._potong_dan_resample(t_imu, fitur_imu, sig["t_mulai"], sig["t_selesai"])
            X_all.append(seq)
            y_all.append(data.LABEL_KE_INT[lbl["aktivitas"]])
            pid_all.append(pid)

    X_all_arr = np.stack(X_all, axis=0)
    y_all_arr = np.array(y_all, dtype=np.int64)
    pid_arr = np.array(pid_all)
    m_tr = np.isin(pid_arr, data.PARTISIPAN_LATIH)
    m_va = np.isin(pid_arr, data.PARTISIPAN_VAL)
    return X_all_arr[m_tr], y_all_arr[m_tr], X_all_arr[m_va], y_all_arr[m_va]


# ==================================================================
# Arsitektur Model CNN 1D
# ==================================================================

class ModelCNNSprint1(nn.Module):
    """CNN 1D Sprint 1 (Flatten + FC besar, 213.094 parameter) untuk pembanding ablation."""

    def __init__(self, n_fitur: int, n_kelas: int, dropout_conv: float = 0.3, dropout_fc: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_fitur, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_conv),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(dropout_conv),
            nn.Flatten(),
            nn.Linear(64 * 25, 128),
            nn.ReLU(),
            nn.Dropout(dropout_fc),
            nn.Linear(128, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.permute(0, 2, 1))


class ModelCNNSprint2(nn.Module):
    """CNN 1D Multi-Scale Dilated Residual + Global Avg/Max Pooling (34.030 parameter).

    - Stem paralel 3 skala temporal: k=3 (0.3 s), k=5 (0.5 s), k=5 dilasi=2 (efektif 0.9 s).
    - Blok residual terdilasi (dilation=2) memperluas medan reseptif hingga ~1.5 s.
    - GAP + GMP merangkum statistik rata-rata dan puncak sinyal dengan jauh lebih
      sedikit parameter dibanding Flatten → Linear(1600→128).
    """

    def __init__(self, n_fitur: int, n_kelas: int, base_ch: int = 24, mid_ch: int = 64, dropout: float = 0.20):
        super().__init__()
        self.b1 = nn.Conv1d(n_fitur, base_ch, kernel_size=3, padding=1)
        self.b2 = nn.Conv1d(n_fitur, base_ch, kernel_size=5, padding=2)
        self.b3 = nn.Conv1d(n_fitur, base_ch, kernel_size=5, padding=4, dilation=2)
        c_mid = base_ch * 3
        self.bn1 = nn.BatchNorm1d(c_mid)
        self.act = nn.GELU()
        self.pool1 = nn.MaxPool1d(2)
        self.drop1 = nn.Dropout(dropout)

        self.c2a = nn.Conv1d(c_mid, mid_ch, kernel_size=3, padding=1)
        self.bn2a = nn.BatchNorm1d(mid_ch)
        self.c2b = nn.Conv1d(mid_ch, mid_ch, kernel_size=3, padding=2, dilation=2)
        self.bn2b = nn.BatchNorm1d(mid_ch)
        self.skip = nn.Conv1d(c_mid, mid_ch, kernel_size=1)
        self.drop2 = nn.Dropout(dropout)

        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(mid_ch * 2, n_kelas),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)  # [N, T, F] → [N, F, T]
        h = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        h = self.drop1(self.pool1(self.act(self.bn1(h))))

        res = self.skip(h)
        out = self.drop2(self.act(self.bn2a(self.c2a(h))))
        out = self.act(self.bn2b(self.c2b(out)) + res)

        feat = torch.cat([out.mean(dim=-1), out.amax(dim=-1)], dim=-1)
        return self.head(feat)


# ==================================================================
# Latih & Prediksi
# ==================================================================

def latih_dan_prediksi(
    seed: int,
    final: bool = False,
    kembalikan_info: bool = False,
):
    """Latih CNN 1D dan kembalikan (pred_val, pred_test|None[, info])."""
    atur_seed(seed)
    h = dict(HIPER)

    if h["label_shift"] > 0:
        Xtr, ytr, Xva, yva = muat_dengan_geser_label(int(h["label_shift"]))
        Xte = None
    else:
        Xtr, ytr, Xva, yva, Xte, _ = data.muat()

    Xtr = persiapkan_fitur(Xtr, "X_train")
    Xva = persiapkan_fitur(Xva, "X_val")
    Xte = persiapkan_fitur(Xte, "X_test") if final and Xte is not None else None

    ytr = np.asarray(ytr, dtype=np.int64).ravel()
    yva = np.asarray(yva, dtype=np.int64).ravel()

    if h["only_classes"] is not None:
        subset = np.array(h["only_classes"], dtype=np.int64)
        m_tr = np.isin(ytr, subset)
        m_va = np.isin(yva, subset)
        Xtr, ytr = Xtr[m_tr], ytr[m_tr]
        Xva, yva = Xva[m_va], yva[m_va]
        Xte = None

    assert len(Xtr) == len(ytr) and len(Xva) == len(yva), (
        "Jumlah sampel fitur dan label tidak sama."
    )

    kelas = np.unique(ytr)
    n_kelas = len(kelas)
    assert n_kelas >= 2, f"Perlu minimal 2 kelas, ditemukan {n_kelas}."

    # Petakan label ke indeks 0..n_kelas-1 agar mendukung subset kelas diagnostik
    ytr_idx = np.searchsorted(kelas, ytr)

    Xtr, Xva, Xte = normalisasi(Xtr, Xva, Xte)

    X_train_t = torch.tensor(Xtr, dtype=torch.float32)
    y_train_t = torch.tensor(ytr_idx, dtype=torch.long)
    X_valid_t = torch.tensor(Xva, dtype=torch.float32)

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=int(h["batch_size"]),
        shuffle=True,
        generator=gen,
    )

    n_fitur = Xtr.shape[2]
    if h["arch"] == "sprint1_flatten":
        model: nn.Module = ModelCNNSprint1(
            n_fitur=n_fitur,
            n_kelas=n_kelas,
            dropout_conv=float(h["dropout"]),
            dropout_fc=float(h["dropout_fc"]),
        ).to(DEVICE)
    else:
        model = ModelCNNSprint2(
            n_fitur=n_fitur,
            n_kelas=n_kelas,
            base_ch=int(h["base_ch"]),
            mid_ch=int(h["mid_ch"]),
            dropout=float(h["dropout"]),
        ).to(DEVICE)

    frek = np.bincount(ytr_idx, minlength=n_kelas)
    bobot = len(ytr_idx) / (n_kelas * np.maximum(frek, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(bobot, dtype=torch.float32).to(DEVICE)
    )

    opt_cls = torch.optim.AdamW if h["optimizer"] == "adamw" else torch.optim.Adam
    optimizer = opt_cls(
        model.parameters(),
        lr=float(h["lr"]),
        weight_decay=float(h["weight_decay"]),
    )

    epoch_maks = int(h["epoch_maks"])
    if h["scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epoch_maks, eta_min=1e-5
        )
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=5, factor=0.5, min_lr=1e-5
        )

    patience_es = int(h["patience"])
    terbaik_f1 = -1.0
    epoch_terbaik = 0
    tanpa_perbaikan = 0
    bobot_terbaik = None

    for epoch in range(epoch_maks):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            xb = augmentasi_imu(
                xb,
                noise=float(h["aug_noise"]),
                scale=float(h["aug_scale"]),
                shift=int(h["aug_shift"]),
            )
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_idx = model(X_valid_t.to(DEVICE)).argmax(dim=1).cpu().numpy()

        pred_kelas = kelas[pred_idx]
        skor = hitung_macro_f1(yva, pred_kelas)
        if h["scheduler"] == "cosine":
            scheduler.step()
        else:
            scheduler.step(skor)

        print(
            f"Epoch {epoch + 1:02d}/{epoch_maks} | Macro-F1 val: {skor:.4f} "
            f"| LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

        if skor > terbaik_f1:
            terbaik_f1 = skor
            epoch_terbaik = epoch + 1
            bobot_terbaik = {k: v.detach().clone() for k, v in model.state_dict().items()}
            tanpa_perbaikan = 0
        else:
            tanpa_perbaikan += 1

        if tanpa_perbaikan >= patience_es:
            print(
                f"Early stopping aktif pada epoch {epoch + 1}. "
                f"F1 terbaik: {terbaik_f1:.4f} (epoch {epoch_terbaik})"
            )
            break

    if bobot_terbaik is not None:
        model.load_state_dict(bobot_terbaik)
    model.eval()

    with torch.no_grad():
        pred_val = kelas[model(X_valid_t.to(DEVICE)).argmax(dim=1).cpu().numpy()]
        pred_test = None
        if final and Xte is not None:
            X_test_t = torch.tensor(Xte, dtype=torch.float32).to(DEVICE)
            pred_test = kelas[model(X_test_t).argmax(dim=1).cpu().numpy()]

    if kembalikan_info:
        info = {
            "epoch_terbaik": epoch_terbaik,
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "y_val": yva,
        }
        return pred_val, pred_test, info
    return pred_val, pred_test


# ==================================================================
# Main — kontrak run_all.py
# ==================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="CNN 1D Multi-Scale Dilated — 122450102")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--final",
        action="store_true",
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
