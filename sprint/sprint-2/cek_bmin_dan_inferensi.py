"""Koordinasi B-min & contoh inferensi protokol (122450102 — Jalur CNN).

Menjalankan:
    python sprint/sprint-2/cek_bmin_dan_inferensi.py

Keluaran:
- results/122450102/model_cnn_s2.pt       (ekspor TorchScript untuk deployment CPU)
- results/122450102/contoh_inferensi.json (contoh masukan + label protokol & prediksi)
- results/122450102/bmin_benchmark.json   (ringkasan ukuran ekspor, latensi CPU, & audit data_hash tim)
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

spec = importlib.util.spec_from_file_location("cnn_run", AKAR / "models" / "122450102" / "run.py")
cnn_run = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(cnn_run)


def main() -> None:
    out_dir = AKAR / "results" / "122450102"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Muat contoh inferensi protokol + normalisasi statistik latih
    with contextlib.redirect_stdout(io.StringIO()):
        Xtr, ytr, Xva, yva, _, _ = data.muat()
        contoh = data.contoh_inferensi(split_nama="val", indeks=0)

    Xtr_p = cnn_run.persiapkan_fitur(Xtr, "X_train")
    mean = Xtr_p.mean(axis=(0, 1), keepdims=True)
    std = np.where(Xtr_p.std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, Xtr_p.std(axis=(0, 1), keepdims=True))
    x_contoh_norm = ((contoh["X"][None, :, :] - mean) / std).astype(np.float32)

    # 2. Latih model konfigurasi akhir seed 3 & ekspor TorchScript (fallback karena onnx belum terpasang)
    cnn_run.atur_seed(3)
    model = cnn_run.ModelCNNSprint2(
        n_fitur=6,
        n_kelas=6,
        base_ch=int(cnn_run.HIPER["base_ch"]),
        mid_ch=int(cnn_run.HIPER["mid_ch"]),
        dropout=float(cnn_run.HIPER["dropout"]),
    )
    Xtr_n, Xva_n, _ = cnn_run.normalisasi(Xtr_p, cnn_run.persiapkan_fitur(Xva, "X_val"))
    gen = torch.Generator().manual_seed(3)
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(Xtr_n), torch.tensor(ytr)),
        batch_size=16, shuffle=True, generator=gen,
    )
    frek = np.bincount(ytr, minlength=6)
    w = len(ytr) / (6 * np.maximum(frek, 1))
    crit = torch.nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=1e-5)
    best_f1, best_sd, no_imp = -1.0, None, 0
    Xva_t = torch.tensor(Xva_n)
    for _ in range(50):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); crit(model(xb), yb).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            p = model(Xva_t).argmax(1).numpy()
        f1 = cnn_run.hitung_macro_f1(yva, p)
        sched.step()
        if f1 > best_f1:
            best_f1 = f1
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 12:
            break
    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()

    # Ekspor TorchScript
    x_dummy = torch.tensor(x_contoh_norm)
    traced = torch.jit.trace(model, x_dummy)
    ts_path = out_dir / "model_cnn_s2.pt"
    traced.save(str(ts_path))
    ts_kb = round(ts_path.stat().st_size / 1024.0, 2)

    # Uji inferensi contoh protokol (eager vs TorchScript)
    with torch.no_grad():
        logit_eager = model(x_dummy)
        logit_ts = traced(x_dummy)
        maks_selisih = float(torch.max(torch.abs(logit_eager - logit_ts)).item())
        prob = torch.softmax(logit_ts, dim=1).squeeze(0).numpy()
        pred_idx = int(prob.argmax())

    # Benchmark latensi CPU (TorchScript)
    x12 = torch.tensor(Xva_n, dtype=torch.float32)
    with torch.no_grad():
        for _ in range(10):
            traced(x_dummy)
        t0 = time.perf_counter()
        for _ in range(200):
            traced(x_dummy)
        lat_ts_1 = (time.perf_counter() - t0) * 1000 / 200

        t0 = time.perf_counter()
        for _ in range(200):
            traced(x12)
        lat_ts_12 = (time.perf_counter() - t0) * 1000 / 200

    contoh_out = {
        "split": contoh["split"],
        "indeks": contoh["indeks"],
        "partisipan": contoh["partisipan"],
        "bentuk_masukan": contoh["bentuk"],
        "label_asli_int": contoh["y"],
        "label_asli_nama": contoh["aktivitas"],
        "prediksi_int": pred_idx,
        "prediksi_nama": data.KELAS[pred_idx],
        "probabilitas": {data.KELAS[i]: round(float(prob[i]), 4) for i in range(6)},
        "cuplikan_5_frame_pertama": np.round(contoh["X"][:5], 1).tolist(),
        "data_hash": contoh["data_hash"],
    }
    (out_dir / "contoh_inferensi.json").write_text(
        json.dumps(contoh_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Audit kesamaan data_hash seluruh tim
    expected_hash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    audit_hash = {}
    for p in sorted((AKAR / "results").glob("*/metrics.json")):
        d = json.loads(p.read_text("utf-8"))
        audit_hash[p.parent.name] = {
            "model": d.get("model"),
            "data_hash": d.get("data_hash"),
            "cocok": d.get("data_hash") == expected_hash,
            "n_test": int(d.get("n_test", 0)),
        }

    bmin_out = {
        "nim": "122450102",
        "model": "ModelCNNSprint2",
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "format_ekspor": "TorchScript (.pt) — paket onnx/onnxruntime belum terpasang di lingkungan",
        "berkas_ekspor": "results/122450102/model_cnn_s2.pt",
        "ukuran_ekspor_kb": ts_kb,
        "selisih_maks_eager_vs_ts": round(maks_selisih, 8),
        "latensi_ts_batch1_ms": round(lat_ts_1, 3),
        "latensi_ts_batch12_ms": round(lat_ts_12, 3),
        "val_macro_f1_seed3": round(float(best_f1), 6),
        "data_hash_baku": expected_hash,
        "audit_hash_tim": audit_hash,
    }
    (out_dir / "bmin_benchmark.json").write_text(
        json.dumps(bmin_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(bmin_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
