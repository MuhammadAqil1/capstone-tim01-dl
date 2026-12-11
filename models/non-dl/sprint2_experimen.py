"""Eksperimen Ablation Sprint 2 — Pembanding Non-DL (123450026 — Zahra Putri Salsabilla).

Ablation yang dijalankan (seed 1 untuk ablation, sesuai DoD A Sprint 2):
1. Ablation Fitur (N0 vs N1):
   - N0_tanpa_gerak : statistik posisi/amplitudo dasar (mean, std, min, max, median, IQR = 36 fitur)
   - N1_dengan_gerak: N0 + fitur dinamika gerak (turunan pertama dx/dt: mean|dx|, std(dx),
                      max|dx|, RMS(dx), ZCR, energi, serta energi FFT 3 pita frekuensi = 96 fitur)
2. Ablation Bobot Kelas & Classifier:
   - RF_balanced    : RandomForest(n_estimators=200, max_depth=10, class_weight="balanced")
   - RF_unweighted  : RandomForest(n_estimators=200, max_depth=10, class_weight=None)
   - SVM_rbf        : SVC(kernel="rbf", C=1.0, class_weight="balanced")
3. Ablation Filter 0-IMU:
   - data.muat() baku (72 latih) vs data.muat(koreksi=True) (69 latih)

Jalankan:
    python models/non-dl/sprint2_experimen.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import data  # noqa: E402


def _zcr(x: np.ndarray) -> np.ndarray:
    tanda = np.sign(x - x.mean(0, keepdims=True))
    return (np.diff(tanda, axis=0) != 0).mean(0)


def ekstrak_n0(X: np.ndarray) -> np.ndarray:
    """N0 (tanpa gerak): 6 statistik dasar × 6 kanal = 36 fitur."""
    fitur = []
    for x in X:
        f = np.concatenate([
            x.mean(0),
            x.std(0),
            x.min(0),
            x.max(0),
            np.median(x, axis=0),
            np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0),
        ])
        fitur.append(f)
    return np.nan_to_num(np.stack(fitur, axis=0), nan=0.0, posinf=0.0, neginf=0.0)


def ekstrak_n1(X: np.ndarray) -> np.ndarray:
    """N1 (dengan gerak): N0 (36) + turunan gerak dx/dt + energi + ZCR + FFT 3 pita = 96 fitur."""
    fitur = []
    for x in X:
        T = len(x)
        dx = np.diff(x, axis=0)  # kecepatan perubahan sinyal IMU
        # FFT magnitude 3 pita frekuensi (rendah, sedang, tinggi)
        fft_mag = np.abs(np.fft.rfft(x - x.mean(0, keepdims=True), axis=0))[1:]  # skip DC
        n_f = len(fft_mag)
        b1 = fft_mag[: max(1, n_f // 3)].mean(0)
        b2 = fft_mag[max(1, n_f // 3) : max(2, 2 * n_f // 3)].mean(0)
        b3 = fft_mag[max(2, 2 * n_f // 3) :].mean(0)

        f = np.concatenate([
            x.mean(0),
            x.std(0),
            x.min(0),
            x.max(0),
            np.median(x, axis=0),
            np.percentile(x, 75, axis=0) - np.percentile(x, 25, axis=0),
            # Fitur gerak & frekuensi (10 blok × 6 = 60 fitur)
            np.abs(dx).mean(0),
            dx.std(0),
            np.abs(dx).max(0),
            np.sqrt((dx ** 2).mean(0)),
            _zcr(x),
            (x ** 2).sum(0) / T,
            np.sqrt((x ** 2).mean(0)),
            b1,
            b2,
            b3,
        ])
        fitur.append(f)
    return np.nan_to_num(np.stack(fitur, axis=0), nan=0.0, posinf=0.0, neginf=0.0)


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


def evaluasi_varian(nama: str, clf, Xtr_f: np.ndarray, ytr: np.ndarray, Xva_f: np.ndarray, yva: np.ndarray) -> dict:
    t0 = time.time()
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr_f)
    Xva_s = scaler.transform(Xva_f)
    clf.fit(Xtr_s, ytr)
    pred = clf.predict(Xva_s)
    acc = float((pred == yva).mean())
    f1 = hitung_macro_f1(yva, pred)
    durasi = round(time.time() - t0, 3)
    print(f"[{nama}] n_fitur={Xtr_f.shape[1]} | val_acc={acc:.4f} | val_macro_f1={f1:.4f} | {durasi}s")
    return {
        "varian": nama,
        "n_fitur": int(Xtr_f.shape[1]),
        "n_train": int(len(ytr)),
        "n_val": int(len(yva)),
        "val_acc": round(acc, 6),
        "val_macro_f1": round(f1, 6),
        "durasi_detik": durasi,
    }


def main() -> None:
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    Xtr_n0, Xva_n0 = ekstrak_n0(Xtr), ekstrak_n0(Xva)
    Xtr_n1, Xva_n1 = ekstrak_n1(Xtr), ekstrak_n1(Xva)

    hasil = {}
    print("=== Ablation 1: Fitur Tanpa Gerak (N0) vs Dengan Gerak (N1), seed=1 ===")
    hasil["N0_RF_balanced"] = evaluasi_varian(
        "N0_RF_balanced",
        RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=1, n_jobs=-1),
        Xtr_n0, ytr, Xva_n0, yva,
    )
    hasil["N1_RF_balanced"] = evaluasi_varian(
        "N1_RF_balanced",
        RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=1, n_jobs=-1),
        Xtr_n1, ytr, Xva_n1, yva,
    )

    print("\n=== Ablation 2: Bobot Kelas & Jenis Classifier (pada fitur N1, seed=1) ===")
    hasil["N1_RF_unweighted"] = evaluasi_varian(
        "N1_RF_unweighted",
        RandomForestClassifier(n_estimators=200, max_depth=10, class_weight=None, random_state=1, n_jobs=-1),
        Xtr_n1, ytr, Xva_n1, yva,
    )
    hasil["N1_SVM_rbf_balanced"] = evaluasi_varian(
        "N1_SVM_rbf_balanced",
        SVC(kernel="rbf", C=1.0, class_weight="balanced", random_state=1),
        Xtr_n1, ytr, Xva_n1, yva,
    )

    print("\n=== Ablation 3: Filter 0-IMU (koreksi=True) pada N1_RF_balanced, seed=1 ===")
    Xtr_k, ytr_k, Xva_k, yva_k, _, _ = data.muat(koreksi=True)
    hasil["N1_RF_balanced_koreksi"] = evaluasi_varian(
        "N1_RF_balanced_koreksi",
        RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced", random_state=1, n_jobs=-1),
        ekstrak_n1(Xtr_k), ytr_k, ekstrak_n1(Xva_k), yva_k,
    )

    out = AKAR / "results" / "non-dl" / "experimen_sprint2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nTersimpan di {out}")


if __name__ == "__main__":
    main()
