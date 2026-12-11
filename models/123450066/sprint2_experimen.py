"""Eksperimen Sprint 2 RNN / Patch-BiLSTM (123450066): ablation & diagnostik kelas sulit.

    python models/123450066/sprint2_experimen.py

Menulis hasil ke results/123450066/experimen_sprint2.json.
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

spec = importlib.util.spec_from_file_location("rnn_run", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(run)

BASE = dict(run.HIPER)
NAMA_KELAS = list(run.data.KELAS)


def metrik_per_kelas(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    out = {}
    for c in range(len(NAMA_KELAS)):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[NAMA_KELAS[c]] = {"tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4)}
    return out


def matriks_kebingungan(y_true: np.ndarray, y_pred: np.ndarray) -> list[list[int]]:
    n = len(NAMA_KELAS)
    return [[int(np.sum((y_true == yt) & (y_pred == yp))) for yp in range(n)] for yt in range(n)]


def jalankan_varian(kelompok: str, nama: str, ubah: dict, seeds: list[int]) -> dict:
    run.HIPER.clear()
    run.HIPER.update(BASE)
    run.HIPER.update(ubah)

    accs, f1s, epochs, per_cls_runs, cm_sum = [], [], [], [], None
    n_params = 0
    n_train, n_val = 0, 0
    t0 = time.time()

    for s in seeds:
        with contextlib.redirect_stdout(io.StringIO()):
            pred, _, info = run.latih_dan_prediksi(s, final=False, kembalikan_info=True)
        yva = info["y_val"]
        n_params = info["n_params"]
        n_train = info["n_train"]
        n_val = info["n_val"]
        epochs.append(info["epoch_terbaik"])
        accs.append(float((pred == yva).mean()))
        f1s.append(run.hitung_macro_f1(yva, pred))
        per_cls_runs.append(metrik_per_kelas(yva, pred))
        cm = np.array(matriks_kebingungan(yva, pred))
        cm_sum = cm if cm_sum is None else (cm_sum + cm)

    rata_f1_kelas = {
        k: round(float(np.mean([r[k]["f1"] for r in per_cls_runs])), 4)
        for k in NAMA_KELAS
    }

    r = {
        "kelompok": kelompok,
        "varian": nama,
        "ubah": ubah,
        "seeds": seeds,
        "n_train": n_train,
        "n_val": n_val,
        "n_params": n_params,
        "epoch_terbaik": epochs,
        "val_acc": [round(x, 6) for x in accs],
        "val_macro_f1": [round(x, 6) for x in f1s],
        "acc_mean": round(float(np.mean(accs)), 6),
        "acc_sd": round(float(np.std(accs, ddof=1)), 6),
        "f1_mean": round(float(np.mean(f1s)), 6),
        "f1_sd": round(float(np.std(f1s, ddof=1)), 6),
        "detik_total": round(time.time() - t0, 2),
        "detik_per_run": round((time.time() - t0) / len(seeds), 2),
        "f1_per_kelas_rata2": rata_f1_kelas,
        "confusion_matrix_sum": cm_sum.tolist() if cm_sum is not None else [],
    }
    print(f"[{kelompok}] {nama}: acc={r['acc_mean']:.4f}+-{r['acc_sd']:.4f} | "
          f"F1={r['f1_mean']:.4f}+-{r['f1_sd']:.4f} | params={n_params} | {r['detik_per_run']}s/run",
          flush=True)
    return r


def ukur_latensi_dan_ukuran() -> dict:
    run.HIPER.clear()
    run.HIPER.update(BASE)
    in_size = 14 if BASE.get("use_deriv_feat", False) else 6
    model = run.ModelPatchRNN(
        input_size=in_size,
        hidden_size=int(run.HIPER["hidden_size"]),
        jumlah_kelas=6,
        num_layers=int(run.HIPER["num_layers"]),
        dropout=float(run.HIPER["dropout"]),
        jenis=str(run.HIPER["jenis"]),
        bidirectional=bool(run.HIPER["bidirectional"]),
        patch_size=int(run.HIPER["patch_size"]),
        pool=str(run.HIPER["pool"]),
    )
    model.eval()
    x1 = torch.randn(1, 100, in_size)
    with torch.no_grad():
        for _ in range(10):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(200):
            model(x1)
        lat_ms = (time.perf_counter() - t0) * 1000 / 200
    n_params = sum(p.numel() for p in model.parameters())
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    kb = round(len(buf.getvalue()) / 1024.0, 2)
    return {"n_params": int(n_params), "state_dict_kb": kb, "latensi_cpu_ms": round(lat_ms, 3)}


def main() -> None:
    seeds = [1, 2, 3]
    daftar = [
        ("evolusi", "S1-ref: BiLSTM L2 h=64, 6 kanal, tanpa patch, pool=last, drop=0.3",
         {"hidden_size": 64, "patch_size": 1, "pool": "last", "dropout": 0.3,
          "use_deriv_feat": False, "epoch_maks": 40, "patience": 8, "weight_decay": 1e-4}),
        ("evolusi", "S2-final: Patch-4 + BiLSTM L2 h=32 + 14 kanal + meanmax + drop=0.2", {}),

        ("ablation_arsitektur", "A0: 6 kanal dasar saja (tanpa magnitudo/turunan)", {"use_deriv_feat": False}),
        ("ablation_arsitektur", "A1: Tanpa patch (patch=1) + BiLSTM h=32 + meanmax", {"patch_size": 1}),
        ("ablation_arsitektur", "A2: Patch=5 (20 token) + BiLSTM h=32 + meanmax", {"patch_size": 5}),
        ("ablation_arsitektur", "A3: Patch=4 + BiGRU L2 h=32 + meanmax", {"jenis": "gru"}),
        ("ablation_arsitektur", "A4: Patch=4 + BiLSTM 1-layer h=32 + meanmax", {"num_layers": 1}),
        ("ablation_arsitektur", "A5: Patch=4 + LSTM Unidirectional L2 h=32 + meanmax", {"bidirectional": False}),
        ("ablation_arsitektur", "A6: Patch=4 + BiLSTM L2 h=32 + pool=last", {"pool": "last"}),

        ("ablation_reg_fitur", "R0: Tanpa dropout (dropout=0.0)", {"dropout": 0.0}),
        ("ablation_reg_fitur", "C1: Augmentasi jitter+scale (aug_std=0.05)", {"aug_std": 0.05}),

        ("ablation_protokol", "K1: Sakelar geser_label=2 (60 latih / 10 val)", {"geser_label": 2}),
        ("ablation_protokol", "K2: Sakelar koreksi=True (buang 3 kondisi 0-IMU -> 69/12)", {"koreksi": True}),
    ]

    hasil = [jalankan_varian(k, n, u, seeds) for k, n, u in daftar]
    efisiensi = ukur_latensi_dan_ukuran()
    print("EFISIENSI", json.dumps(efisiensi))

    out_dir = AKAR / "results" / run.NIM
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "experimen_sprint2.json"
    out_path.write_text(
        json.dumps({"efisiensi": efisiensi, "eksperimen": hasil}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Tersimpan ->", out_path)


if __name__ == "__main__":
    main()
