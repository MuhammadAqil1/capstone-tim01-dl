"""Eksperimen Sprint 2 Transformer (123450001): patch, fitur turunan, augmentasi.

    python models/123450001/sprint2_experimen.py

Menulis hasil ke results/123450001/experimen_sprint2.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
spec = importlib.util.spec_from_file_location("trf_run", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)

BASE = dict(run.HIPER)
_, _, _, YVA, _, _ = run.data.muat()
YVA = np.asarray(YVA)


def jalankan(nama: str, ubah: dict, seeds: list[int] = [1, 2, 3]) -> dict:
    run.HIPER.clear()
    run.HIPER.update(BASE)
    run.HIPER.update(ubah)
    acc, f1 = [], []
    t0 = time.time()
    for s in seeds:
        pred, _ = run.latih_dan_prediksi(s, False)
        acc.append(float((pred == YVA).mean()))
        f1.append(run.hitung_macro_f1(YVA, pred))
    r = {
        "varian": nama,
        "ubah": ubah,
        "seeds": seeds,
        "val_acc": [round(x, 6) for x in acc],
        "val_macro_f1": [round(x, 6) for x in f1],
        "acc_mean": round(float(np.mean(acc)), 6),
        "acc_sd": round(float(np.std(acc, ddof=1)), 6),
        "f1_mean": round(float(np.mean(f1)), 6),
        "f1_sd": round(float(np.std(f1, ddof=1)), 6),
        "detik": round(time.time() - t0, 1),
    }
    print("HASIL", json.dumps(r, ensure_ascii=False), flush=True)
    return r


def main() -> None:
    varian = [
        ("S1-base (frame-wise, 6 fitur, tanpa aug)", {}),
        ("A1: Temporal patch_size=5 (20 token)", {"patch_size": 5}),
        ("A2: Temporal patch_size=10 (10 token)", {"patch_size": 10}),
        ("B1: Fitur turunan IMU (14 fitur)", {"use_deriv_feat": True}),
        ("C1: Augmentasi jitter+scale (std=0.05)", {"aug_std": 0.05}),
        ("C2: Augmentasi jitter+scale (std=0.10)", {"aug_std": 0.10}),
        ("AB1: patch=5 + 14 fitur", {"patch_size": 5, "use_deriv_feat": True}),
        ("AB2: patch=10 + 14 fitur", {"patch_size": 10, "use_deriv_feat": True}),
        ("ABC1: patch=5 + 14 fitur + aug=0.05", {"patch_size": 5, "use_deriv_feat": True, "aug_std": 0.05}),
        ("ABC2: patch=10 + 14 fitur + aug=0.05", {"patch_size": 10, "use_deriv_feat": True, "aug_std": 0.05}),
    ]
    hasil = [jalankan(n, u) for n, u in varian]
    out = AKAR / "results" / run.NIM / "experimen_sprint2.json"
    out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Tulis", out)


if __name__ == "__main__":
    main()
