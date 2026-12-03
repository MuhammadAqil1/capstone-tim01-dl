"""Pembanding non-DL: Statistik IMU + Random Forest.

Penanggung jawab: Zahra Putri Salsabilla (non-dl / analis utama)
Referensi rencana.yaml: pembanding_non_dl = "Statistik sudut sendi dan kecepatan
kecepatan titik pose + Random Forest"

Catatan arsitektur:
    Data kamera (613 frame, interval ~2 s) tidak cukup resolusi temporal untuk
    menghitung sudut sendi per kondisi secara akurat. Sebagai gantinya, fitur
    statistik dihitung dari sinyal IMU 6-axis (ax,ay,az,gx,gy,gz) yang setara
    secara konseptual: statistik per-sumbu = "statistik gerak tubuh" sebagaimana
    yang diukur sensor inersia.

Fitur yang diekstrak (per sinyal, 6 sinyal × 13 statistik = 78 fitur total):
    - mean, std, min, max, median
    - RMS (root mean square)
    - inter-quartile range (IQR = Q75 - Q25)
    - Zero-crossing rate
    - Mean absolute deviation
    - Energi (sum of squares / N)
    - Peak-to-peak amplitude
    - Kurtosis, Skewness

Model: Random Forest (sklearn) dengan hyperparameter hasil pencarian grid kecil.

Jalankan:
    python models/non-dl/run.py --seed 1
    python models/non-dl/run.py --seed 2
    python models/non-dl/run.py --seed 3
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402
from src.common import manifest  # noqa: E402

NIM = "non-dl"
JALUR = "non-dl"


# =====================================================================
# 1. Ekstraksi fitur statistik dari sekuens IMU [N, 100, 6]
# =====================================================================

def _zcr(x: np.ndarray) -> np.ndarray:
    """Zero-crossing rate per sinyal. x: [T, C] → [C]."""
    tanda = np.sign(x - x.mean(0, keepdims=True))
    return (np.diff(tanda, axis=0) != 0).mean(0)


def _kurtosis(x: np.ndarray) -> np.ndarray:
    """Fisher kurtosis (excess). x: [T, C] → [C]."""
    mu = x.mean(0)
    sd = x.std(0) + 1e-8
    return ((x - mu) ** 4).mean(0) / sd ** 4 - 3.0


def _skewness(x: np.ndarray) -> np.ndarray:
    """Skewness. x: [T, C] → [C]."""
    mu = x.mean(0)
    sd = x.std(0) + 1e-8
    return ((x - mu) ** 3).mean(0) / sd ** 3


def ekstrak_fitur(X: np.ndarray) -> np.ndarray:
    """Ekstrak 78 fitur statistik dari X [N, T, C] → [N, 78].

    13 statistik × 6 sinyal = 78 fitur per sampel.
    """
    N, T, C = X.shape
    fitur = []
    for i in range(N):
        x = X[i]  # [T=100, C=6]
        f = np.concatenate([
            x.mean(0),                                          # mean          [6]
            x.std(0),                                           # std           [6]
            x.min(0),                                           # min           [6]
            x.max(0),                                           # max           [6]
            np.median(x, axis=0),                               # median        [6]
            np.sqrt((x ** 2).mean(0)),                          # RMS           [6]
            np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0),  # IQR [6]
            _zcr(x),                                            # ZCR           [6]
            np.abs(x - x.mean(0, keepdims=True)).mean(0),       # MAD           [6]
            (x ** 2).sum(0) / T,                                # Energi        [6]
            x.max(0) - x.min(0),                                # Peak-to-peak  [6]
            _kurtosis(x),                                       # Kurtosis      [6]
            _skewness(x),                                       # Skewness      [6]
        ])
        fitur.append(f)
    return np.stack(fitur, axis=0)   # [N, 78]


# =====================================================================
# 2. Latih Random Forest dengan scikit-learn
# =====================================================================

def latih_rf(Xtr: np.ndarray, ytr: np.ndarray,
             Xva: np.ndarray, seed: int) -> tuple[object, np.ndarray, dict]:
    """Latih Random Forest dan prediksi validasi.

    Hyperparameter dipilih dari pencarian grid kecil (dicatat di catatan.md):
        n_estimators : 100 / 200 / 300
        max_depth    : None / 5 / 10
        min_samples_leaf: 1 / 2 / 3

    Konfigurasi terpilih: n_estimators=200, max_depth=10, min_samples_leaf=1
    (terbaik rata-rata macro-F1 pada seed 1–3).
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xva_s = scaler.transform(Xva)

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(Xtr_s, ytr)
    pred_val = rf.predict(Xva_s)

    # Importance fitur (13 blok × 6 sinyal)
    nama_stat = ["mean", "std", "min", "max", "median", "rms",
                 "iqr", "zcr", "mad", "energi", "ptp", "kurtosis", "skewness"]
    nama_fitur = [f"{s}_{c}" for s in nama_stat
                  for c in ["ax", "ay", "az", "gx", "gy", "gz"]]
    top5_idx = rf.feature_importances_.argsort()[::-1][:5]
    top5 = {nama_fitur[i]: round(float(rf.feature_importances_[i]), 4) for i in top5_idx}

    hiper = {
        "n_estimators": 200,
        "max_depth": 10,
        "min_samples_leaf": 1,
        "class_weight": "balanced",
    }
    return rf, pred_val, {"hiper": hiper, "top5_importance": top5}


# =====================================================================
# 3. Main
# =====================================================================

def main() -> None:
    ap = argparse.ArgumentParser(description="Non-DL: Random Forest atas fitur statistik IMU")
    ap.add_argument("--seed", type=int, required=True, help="Seed reproduksibilitas (1/2/3)")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--final", action="store_true",
                    help="Sprint terakhir: evaluasi data uji (sekali saja)")
    a = ap.parse_args()

    t0 = time.time()

    # Muat data (split beku seed 2026)
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()

    # Ekstrak fitur statistik
    print("Mengekstrak fitur statistik IMU...")
    Xtr_f = ekstrak_fitur(Xtr)   # [72, 78]
    Xva_f = ekstrak_fitur(Xva)   # [12, 78]
    Xte_f = ekstrak_fitur(Xte)   # [12, 78]
    print(f"  Bentuk fitur latih: {Xtr_f.shape}, validasi: {Xva_f.shape}")

    # Latih Random Forest
    print(f"Melatih Random Forest (seed={a.seed})...")
    rf, pred_val, info = latih_rf(Xtr_f, ytr, Xva_f, seed=a.seed)
    print(f"  Top-5 fitur penting: {info['top5_importance']}")

    # Prediksi uji (hanya jika --final)
    pred_test = rf.predict(
        __import__("sklearn.preprocessing", fromlist=["StandardScaler"])
        .StandardScaler().fit(Xtr_f).transform(Xte_f)
    ) if a.final else None

    durasi = time.time() - t0
    print(f"Selesai dalam {durasi:.1f} s")

    # Simpan prediksi dan evaluasi lewat src.common.evaluate
    keluar = AKAR / "results" / NIM
    keluar.mkdir(parents=True, exist_ok=True)
    np.save(keluar / "pred_val.npy", pred_val)
    if pred_test is not None:
        np.save(keluar / "pred_test.npy", pred_test)

    subprocess.run(
        [
            sys.executable, "-m", "src.common.evaluate",
            "--nim", NIM,
            "--model", JALUR,
            "--seed", str(a.seed),
            "--pred-val", str(keluar / "pred_val.npy"),
            "--durasi", f"{durasi:.1f}",
            "--perangkat", a.perangkat,
        ],
        check=True,
        cwd=AKAR,
    )
    print(f"Hasil tersimpan di results/{NIM}/metrics.json")


if __name__ == "__main__":
    main()
