"""Pembanding non-DL: Statistik Dasar IMU (N0) + Random Forest (Konfigurasi Akhir Sprint 2).

Penanggung jawab: 123450026 — Zahra Putri Salsabilla (Analis Utama & TL)

Hasil ablation Sprint 2 (models/non-dl/sprint2_experimen.py):
- N0 (36 fitur statistik dasar: mean, std, min, max, median, IQR × 6 kanal)
  mengungguli N1 (96 fitur dengan gerak dx/dt + FFT): val_macro_f1 0.1917 vs 0.1032
  pada seed 1 karena lebih tahan terhadap varians antar-individu pada 72 sampel latih.
- class_weight="balanced" mengungguli unweighted (0.1032 vs 0.0476).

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

NIM = "non-dl"
JALUR = "non-dl"


def ekstrak_fitur(X: np.ndarray) -> np.ndarray:
    """Ekstrak 36 fitur statistik dasar N0 dari X [N, T, C] -> [N, 36].

    6 statistik (mean, std, min, max, median, IQR) × 6 sinyal IMU.
    """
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


def latih_rf(
    Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, seed: int
) -> tuple[object, object, np.ndarray, dict]:
    """Latih Random Forest konfigurasi akhir Sprint 2."""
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

    nama_stat = ["mean", "std", "min", "max", "median", "iqr"]
    nama_fitur = [f"{s}_{c}" for s in nama_stat for c in ["ax", "ay", "az", "gx", "gy", "gz"]]
    top5_idx = rf.feature_importances_.argsort()[::-1][:5]
    top5 = {nama_fitur[i]: round(float(rf.feature_importances_[i]), 4) for i in top5_idx}

    return scaler, rf, pred_val, {"top5_importance": top5}


def main() -> None:
    ap = argparse.ArgumentParser(description="Non-DL Sprint 2: Random Forest atas 36 fitur statistik IMU (N0)")
    ap.add_argument("--seed", type=int, required=True, help="Seed reproduksibilitas (1/2/3)")
    ap.add_argument("--perangkat", default="cpu laptop")
    ap.add_argument("--final", action="store_true", help="Sprint terakhir: evaluasi data uji (sekali saja)")
    a = ap.parse_args()

    t0 = time.time()
    Xtr, ytr, Xva, _, Xte, _ = data.muat()

    Xtr_f = ekstrak_fitur(Xtr)
    Xva_f = ekstrak_fitur(Xva)
    Xte_f = ekstrak_fitur(Xte) if (a.final and Xte is not None) else None

    scaler, rf, pred_val, info = latih_rf(Xtr_f, ytr, Xva_f, seed=a.seed)
    print(f"RF (seed={a.seed}, n_fitur={Xtr_f.shape[1]}) | Top-5 fitur: {info['top5_importance']}")

    pred_test = rf.predict(scaler.transform(Xte_f)) if Xte_f is not None else None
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
