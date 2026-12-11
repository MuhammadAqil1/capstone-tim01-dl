"""Eksperimen Sprint 2 CNN 1D (122450102): ablation & diagnostik kelas sulit.

    python models/122450102/sprint2_experimen.py

Menulis hasil lengkap ke results/122450102/experimen_sprint2.json.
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

spec = importlib.util.spec_from_file_location("cnn_run", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(run)

BASE = dict(run.HIPER)
NAMA_KELAS = list(run.data.KELAS)


def metrik_per_kelas(y_true: np.ndarray, y_pred: np.ndarray, kelas_ids: list[int]) -> dict:
    out = {}
    for c in kelas_ids:
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        out[NAMA_KELAS[c]] = {"tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4)}
    return out


def matriks_kebingungan(y_true: np.ndarray, y_pred: np.ndarray, kelas_ids: list[int]) -> list[list[int]]:
    cm = []
    for yt in kelas_ids:
        cm.append([int(np.sum((y_true == yt) & (y_pred == yp))) for yp in kelas_ids])
    return cm


def jalankan_varian(kelompok: str, nama: str, ubah: dict, seeds: list[int]) -> dict:
    run.HIPER.clear()
    run.HIPER.update(BASE)
    run.HIPER.update(ubah)

    accs, f1s, epochs, per_cls_runs, cm_sum = [], [], [], [], None
    n_params = 0
    kelas_ids = list(ubah["only_classes"]) if ubah.get("only_classes") else list(range(len(NAMA_KELAS)))
    t0 = time.time()
    preds_all = []
    y_val_ref = None

    for s in seeds:
        with contextlib.redirect_stdout(io.StringIO()):
            pred, _, info = run.latih_dan_prediksi(s, final=False, kembalikan_info=True)
        yva = info["y_val"]
        y_val_ref = yva
        n_params = info["n_params"]
        epochs.append(info["epoch_terbaik"])
        accs.append(float((pred == yva).mean()))
        f1s.append(run.hitung_macro_f1(yva, pred))
        per_cls_runs.append(metrik_per_kelas(yva, pred, kelas_ids))
        cm = np.array(matriks_kebingungan(yva, pred, kelas_ids))
        cm_sum = cm if cm_sum is None else (cm_sum + cm)
        preds_all.append(pred.tolist())

    rata_f1_kelas = {
        NAMA_KELAS[c]: round(float(np.mean([r[NAMA_KELAS[c]]["f1"] for r in per_cls_runs])), 4)
        for c in kelas_ids
    }

    hasil = {
        "kelompok": kelompok,
        "varian": nama,
        "ubah": ubah,
        "seeds": seeds,
        "n_params": n_params,
        "n_val": int(len(y_val_ref)) if y_val_ref is not None else 0,
        "val_acc": [round(x, 6) for x in accs],
        "val_macro_f1": [round(x, 6) for x in f1s],
        "acc_mean": round(float(np.mean(accs)), 6),
        "acc_sd": round(float(np.std(accs, ddof=1)), 6) if len(accs) > 1 else 0.0,
        "f1_mean": round(float(np.mean(f1s)), 6),
        "f1_sd": round(float(np.std(f1s, ddof=1)), 6) if len(f1s) > 1 else 0.0,
        "epoch_terbaik": epochs,
        "f1_per_kelas_rata": rata_f1_kelas,
        "per_kelas_seed_akhir": per_cls_runs[-1],
        "confusion_matrix_akumulasi": cm_sum.tolist() if cm_sum is not None else [],
        "durasi_detik": round(time.time() - t0, 2),
    }
    print(
        f"[{kelompok}] {nama:44s} | F1={hasil['f1_mean']:.4f}±{hasil['f1_sd']:.4f} "
        f"| acc={hasil['acc_mean']:.4f} | ep={epochs}",
        flush=True,
    )
    return hasil


def ukur_efisiensi() -> dict:
    run.HIPER.clear()
    run.HIPER.update(BASE)
    model = run.ModelCNNSprint2(
        n_fitur=6,
        n_kelas=6,
        base_ch=int(BASE["base_ch"]),
        mid_ch=int(BASE["mid_ch"]),
        dropout=float(BASE["dropout"]),
    )
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    kb = round(len(buf.getvalue()) / 1024.0, 2)

    x1 = torch.randn(1, 100, 6)
    x12 = torch.randn(12, 100, 6)
    with torch.no_grad():
        for _ in range(10):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(100):
            model(x1)
        lat_1_ms = (time.perf_counter() - t0) * 1000 / 100

        t0 = time.perf_counter()
        for _ in range(100):
            model(x12)
        lat_12_ms = (time.perf_counter() - t0) * 1000 / 100

    return {
        "n_params": int(n_params),
        "state_dict_kb": kb,
        "latensi_batch1_ms": round(lat_1_ms, 3),
        "latensi_batch12_ms": round(lat_12_ms, 3),
    }


def main() -> None:
    eksperimen = [
        # 1. Ablation 1 (Utama): Sebelum vs Sesudah Koreksi Label (+2) pada IMU
        ("A_label_shift", "A0: Label apa adanya (shift=0, 72/12)", {"label_shift": 0}, [1]),
        ("A_label_shift", "A1: Koreksi label k->kondisi k+2 (60/10)", {"label_shift": 2}, [1]),
        ("A_label_shift", "A0-3seed: Label apa adanya (shift=0)", {"label_shift": 0}, [1, 2, 3]),
        ("A_label_shift", "A1-3seed: Koreksi label +2", {"label_shift": 2}, [1, 2, 3]),

        # 2. Ablation 2 (Khusus CNN C0/C1): Tanpa vs Dengan Augmentasi Ringan
        ("C_augmentasi", "C0: Tanpa augmentasi (konfigurasi akhir)", {}, [1, 2, 3]),
        ("C_augmentasi", "C1a: Time-shift ringan (<=8 frame / 8%)", {"aug_shift": 8}, [1, 2, 3]),
        ("C_augmentasi", "C1b: Jitter Gaussian ringan (std=0.02)", {"aug_noise": 0.02}, [1, 2, 3]),
        ("C_augmentasi", "C1c: Random scaling ringan (std=0.05)", {"aug_scale": 0.05}, [1, 2, 3]),
        ("C_augmentasi", "C1d: Gabungan augmentasi ringan", {"aug_shift": 8, "aug_noise": 0.03, "aug_scale": 0.05}, [1, 2, 3]),

        # 3. Ablation 3: Penyempurnaan Arsitektur & Regularisasi CNN
        ("B_arsitektur_reg", "S1: CNN Sprint 1 (Flatten, drop=0.3/0.5, Adam)", {"arch": "sprint1_flatten", "dropout": 0.3, "dropout_fc": 0.5, "weight_decay": 1e-4, "optimizer": "adam", "scheduler": "plateau", "epoch_maks": 60, "patience": 10}, [1, 2, 3]),
        ("B_arsitektur_reg", "R0: DilatedMS tanpa regularisasi (drop=0, wd=0)", {"dropout": 0.0, "weight_decay": 0.0}, [1, 2, 3]),
        ("B_arsitektur_reg", "R1: DilatedMS regularisasi sedang (drop=0.2, wd=5e-4)", {"dropout": 0.20, "weight_decay": 5e-4}, [1, 2, 3]),
        ("B_arsitektur_reg", "R2: DilatedMS akhir (drop=0.2, wd=5e-3)", {"dropout": 0.20, "weight_decay": 5e-3}, [1, 2, 3]),

        # 4. Diagnostik Kelas Sulit: 3 kelas tangan meja (duduk diam / mengetik / menulis)
        ("D_kelas_sulit", "D0: Khusus 3 kelas tangan [0,1,2] tanpa aug", {"only_classes": [0, 1, 2]}, [1, 2, 3]),
        ("D_kelas_sulit", "D1: Khusus 3 kelas tangan [0,1,2] + shift<=8", {"only_classes": [0, 1, 2], "aug_shift": 8}, [1, 2, 3]),
    ]

    hasil = [jalankan_varian(k, n, u, s) for k, n, u, s in eksperimen]
    efisiensi = ukur_efisiensi()
    paket = {"efisiensi_akhir": efisiensi, "eksperimen": hasil}
    out = AKAR / "results" / run.NIM / "experimen_sprint2.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(paket, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Efisiensi:", json.dumps(efisiensi, ensure_ascii=False))
    print("Tulis:", out)


if __name__ == "__main__":
    main()
