"""Skrip inferensi ringan (DoD B / B-min) — Tim 01 Pengenalan Aktivitas Meja.

Memuat model TorchScript jalur terpilih (`trf`, Transformer Patch-5 `123450001`)
beserta statistik normalisasi data latih, lalu menjalankan inferensi CPU pada
contoh dari partisipan validasi (`P01`, bukan data uji `P02`).

    python inferensi.py
    python inferensi.py --indeks 0 1 2 4 5
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch

AKAR = Path(__file__).resolve().parent
MODEL_PATH = AKAR / "results" / "bmin" / "model_trf_s2.torchscript"
NORM_PATH = AKAR / "results" / "bmin" / "norm_stats.json"


def prediksi_sekuens(model: torch.jit.ScriptModule, x_raw: np.ndarray, mean: np.ndarray, std: np.ndarray):
    x_norm = ((np.asarray(x_raw, dtype=np.float32) - mean) / std)[None, :, :]
    x_t = torch.tensor(x_norm, dtype=torch.float32)
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(x_t)
        prob = torch.softmax(logits, dim=1).squeeze(0).numpy()
    lat_ms = (time.perf_counter() - t0) * 1000.0
    idx = int(prob.argmax())
    return idx, float(prob[idx]), lat_ms


def main() -> None:
    ap = argparse.ArgumentParser(description="Inferensi B-min Tim 01 (Transformer Patch-5)")
    ap.add_argument("--indeks", type=int, nargs="+", default=[0, 1, 2, 4, 5],
                    help="indeks sampel pada split validasi P01 (0..11)")
    a = ap.parse_args()

    from src.protokol import data

    norm = json.loads(NORM_PATH.read_text("utf-8"))
    mean = np.array(norm["mean"], dtype=np.float32).reshape(1, -1)
    std = np.array(norm["std"], dtype=np.float32).reshape(1, -1)
    kelas = norm["kelas"]

    model = torch.jit.load(str(MODEL_PATH))
    model.eval()

    ukuran_kb = MODEL_PATH.stat().st_size / 1024.0
    print(f"Artefak  : {MODEL_PATH.relative_to(AKAR)} ({ukuran_kb:.2f} KB)")
    print(f"data_hash: {norm['data_hash']}")
    print("-" * 78)
    print(f"{'Idx':>3} | {'Part':<4} | {'Label Protokol':<28} | {'Prediksi':<28} | {'Prob':>6} | {'ms':>6}")
    print("-" * 78)

    lat_list = []
    benar = 0
    for idx in a.indeks:
        with contextlib.redirect_stdout(io.StringIO()):
            c = data.contoh_inferensi(split_nama="val", indeks=idx)
        pred_idx, prob, lat_ms = prediksi_sekuens(model, c["X"], mean, std)
        lat_list.append(lat_ms)
        benar += int(pred_idx == int(c["y"]))
        pid = c["partisipan"][0] if isinstance(c["partisipan"], list) else c["partisipan"]
        print(f"{idx:>3} | {pid:<4} | {c['aktivitas']:<28} | {kelas[pred_idx]:<28} | {prob:6.3f} | {lat_ms:6.3f}")

    print("-" * 78)
    print(f"Akurasi cuplikan ({len(a.indeks)} contoh val): {benar}/{len(a.indeks)} | Rata-rata latensi CPU: {np.mean(lat_list):.3f} ms")


if __name__ == "__main__":
    main()
