"""Ablation + pencarian hyperparameter Transformer (123450001) pada data asli.

    python models/123450001/experimen.py ablation   # 3 seed per varian
    python models/123450001/experimen.py grid       # seed 1 saja

Hasil ditulis ke results/123450001/experimen_<mode>.json (tidak menimpa metrics.json).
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


def jalankan(nama: str, ubah: dict, seeds: list[int]) -> dict:
    run.HIPER.clear()
    run.HIPER.update(BASE)
    run.HIPER.update(ubah)
    acc, f1 = [], []
    t0 = time.time()
    for s in seeds:
        pred, _ = run.latih_dan_prediksi(s, False)
        acc.append(float((pred == YVA).mean()))
        f1.append(run.hitung_macro_f1(YVA, pred))
    r = {"varian": nama, "ubah": ubah, "seeds": seeds, "val_acc": acc, "val_macro_f1": f1,
         "acc_mean": float(np.mean(acc)), "f1_mean": float(np.mean(f1)),
         "f1_sd": float(np.std(f1, ddof=1)) if len(f1) > 1 else 0.0, "detik": round(time.time() - t0, 1)}
    print("HASIL", json.dumps(r, ensure_ascii=False), flush=True)
    return r


def main() -> None:
    mode = sys.argv[1]
    hasil = []
    if mode == "ablation":
        varian = {"penuh (CLS+PE+dropout 0.2)": {}, "tanpa positional encoding": {"pos_enc": False},
                  "mean pooling": {"pool": "mean"}, "tanpa dropout": {"dropout": 0.0}}
        for n, u in varian.items():
            hasil.append(jalankan(n, u, [1, 2, 3]))
    else:
        for lr in (1e-4, 3e-4, 1e-3):
            for dr in (0.1, 0.2, 0.3):
                hasil.append(jalankan(f"lr={lr},dropout={dr}", {"lr": lr, "dropout": dr}, [1]))
        for u in ({"d_model": 32, "d_ffn": 64}, {"d_model": 128, "d_ffn": 256},
                  {"n_layer": 1}, {"n_layer": 3}, {"n_head": 2}, {"weight_decay": 1e-2}):
            hasil.append(jalankan(str(u), u, [1]))
    out = AKAR / "results" / run.NIM / f"experimen_{mode}.json"
    out.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Tulis", out)


if __name__ == "__main__":
    main()
