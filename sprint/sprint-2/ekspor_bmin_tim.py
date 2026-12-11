"""Benchmark & ekspor artefak inferensi B-min Tim 01 (Sprint 2).

Membandingkan kandidat DL utama (trf 123450001, rnn 123450066, cnn 122450102)
pada CPU yang sama (metrik, ukuran berkas TorchScript KB, latensi 1 contoh ms),
mengekspor jalur terpilih (trf Patch-5) ke results/bmin/model_trf_s2.torchscript
(ekstensi .torchscript agar ter-commit di git karena *.pt masuk .gitignore),
serta membangkitkan 5 contoh inferensi dari partisipan validasi P01.

    python sprint/sprint-2/ekspor_bmin_tim.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402


def _muat_modul(nama: str, path: Path):
    spec = importlib.util.spec_from_file_location(nama, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _ukur_ts(model: nn.Module, contoh: torch.Tensor, path_out: Path | None = None) -> tuple[float, float, float]:
    model.eval()
    traced = torch.jit.trace(model, contoh, check_trace=False)
    with torch.no_grad():
        selisih = float(torch.max(torch.abs(model(contoh) - traced(contoh))).item())
        for _ in range(20):
            traced(contoh)
        t0 = time.perf_counter()
        for _ in range(200):
            traced(contoh)
        lat_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

    if path_out is not None:
        traced.save(str(path_out))
        kb = path_out.stat().st_size / 1024.0
    else:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "tmp_model.torchscript"
            traced.save(str(p))
            kb = p.stat().st_size / 1024.0
    return round(kb, 2), round(lat_ms, 3), round(selisih, 8)


def _latih_trf_seed3(Xtr_raw: np.ndarray, ytr: np.ndarray, Xva_raw: np.ndarray, yva: np.ndarray):
    trf = _muat_modul("trf_run", AKAR / "models" / "123450001" / "run.py")
    trf.atur_seed(3)
    Xtr_p = trf.persiapkan_fitur(Xtr_raw, "X_train", use_deriv=False)
    Xva_p = trf.persiapkan_fitur(Xva_raw, "X_val", use_deriv=False)
    mean = Xtr_p.mean(axis=(0, 1), keepdims=True)
    std = np.where(Xtr_p.std(axis=(0, 1), keepdims=True) < 1e-6, 1.0, Xtr_p.std(axis=(0, 1), keepdims=True))
    Xtr_n = ((Xtr_p - mean) / std).astype(np.float32)
    Xva_n = ((Xva_p - mean) / std).astype(np.float32)

    loader = DataLoader(
        TensorDataset(torch.tensor(Xtr_n), torch.tensor(ytr, dtype=torch.long)),
        batch_size=int(trf.HIPER["batch_size"]),
        shuffle=True,
        generator=torch.Generator().manual_seed(3),
    )
    model = trf.ModelTransformer(
        input_size=6,
        d_model=int(trf.HIPER["d_model"]),
        n_head=int(trf.HIPER["n_head"]),
        n_layer=int(trf.HIPER["n_layer"]),
        d_ffn=int(trf.HIPER["d_ffn"]),
        jumlah_kelas=6,
        dropout=float(trf.HIPER["dropout"]),
        pos_enc=bool(trf.HIPER["pos_enc"]),
        pool=str(trf.HIPER["pool"]),
        patch_size=int(trf.HIPER["patch_size"]),
    )
    frek = np.bincount(ytr, minlength=6)
    w = len(ytr) / (6 * np.maximum(frek, 1))
    crit = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=float(trf.HIPER["lr"]), weight_decay=float(trf.HIPER["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(trf.HIPER["epoch_maks"]), eta_min=1e-5)

    best_f1, best_sd, no_imp = -1.0, None, 0
    Xva_t = torch.tensor(Xva_n)
    for _ in range(int(trf.HIPER["epoch_maks"])):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p = model(Xva_t).argmax(1).numpy()
        f1 = trf.hitung_macro_f1(yva, p)
        if f1 > best_f1:
            best_f1 = f1
            best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= int(trf.HIPER["patience"]):
            break
    assert best_sd is not None
    model.load_state_dict(best_sd)
    model.eval()
    return model, mean, std, Xva_n


def main() -> None:
    out_dir = AKAR / "results" / "bmin"
    out_dir.mkdir(parents=True, exist_ok=True)

    with contextlib.redirect_stdout(io.StringIO()):
        Xtr, ytr, Xva, yva, _, _ = data.muat()
    ytr = np.asarray(ytr, dtype=np.int64).ravel()
    yva = np.asarray(yva, dtype=np.int64).ravel()

    # 1. Latih & ekspor jalur terpilih: Transformer Patch-5 (123450001)
    model_trf, mean_trf, std_trf, Xva_trf_n = _latih_trf_seed3(Xtr, ytr, Xva, yva)
    ts_path = out_dir / "model_trf_s2.torchscript"
    kb_trf, lat_trf, diff_trf = _ukur_ts(model_trf, torch.randn(1, 100, 6), ts_path)

    # Simpan parameter normalisasi latih + metadata protokol
    expected_hash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    norm_out = {
        "nim_terpilih": "123450001",
        "model": "ModelTransformer (Patch-5)",
        "jalur": "trf",
        "kelas": list(data.KELAS),
        "mean": mean_trf.reshape(-1).tolist(),
        "std": std_trf.reshape(-1).tolist(),
        "bentuk_masukan": [100, 6],
        "data_hash": expected_hash,
    }
    (out_dir / "norm_stats.json").write_text(
        json.dumps(norm_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # 2. Benchmark ukuran & latensi TorchScript dua pembanding DL lainnya (rnn & cnn) di CPU yang sama
    rnn_mod = _muat_modul("rnn_run", AKAR / "models" / "123450066" / "run.py")
    model_rnn = rnn_mod.ModelPatchRNN(
        input_size=14, hidden_size=32, jumlah_kelas=6, num_layers=2,
        dropout=0.2, jenis="lstm", bidirectional=True, patch_size=4, pool="meanmax",
    )
    kb_rnn, lat_rnn, _ = _ukur_ts(model_rnn, torch.randn(1, 100, 14))

    cnn_mod = _muat_modul("cnn_run", AKAR / "models" / "122450102" / "run.py")
    model_cnn = cnn_mod.ModelCNNSprint2(
        n_fitur=6, n_kelas=6,
        base_ch=int(cnn_mod.HIPER["base_ch"]),
        mid_ch=int(cnn_mod.HIPER["mid_ch"]),
        dropout=float(cnn_mod.HIPER["dropout"]),
    )
    kb_cnn, lat_cnn, _ = _ukur_ts(model_cnn, torch.randn(1, 100, 6))

    # 3. 5 contoh inferensi dari partisipan validasi P01 (indeks 0, 1, 2, 4, 5 -> 5 kelas berbeda)
    traced_loaded = torch.jit.load(str(ts_path))
    traced_loaded.eval()
    indeks_uji_val = [0, 1, 2, 4, 5]
    contoh_list = []
    for idx in indeks_uji_val:
        with contextlib.redirect_stdout(io.StringIO()):
            c = data.contoh_inferensi(split_nama="val", indeks=idx)
        x_in = torch.tensor(Xva_trf_n[idx : idx + 1], dtype=torch.float32)
        t0 = time.perf_counter()
        with torch.no_grad():
            logits = traced_loaded(x_in)
            prob = torch.softmax(logits, dim=1).squeeze(0).numpy()
        lat_satu_ms = (time.perf_counter() - t0) * 1000.0
        pred_idx = int(prob.argmax())
        contoh_list.append({
            "indeks_val": idx,
            "partisipan": c["partisipan"][0] if isinstance(c["partisipan"], list) else c["partisipan"],
            "label_asli_int": int(c["y"]),
            "label_asli": c["aktivitas"],
            "prediksi_int": pred_idx,
            "prediksi": data.KELAS[pred_idx],
            "keyakinan": round(float(prob[pred_idx]), 4),
            "benar": bool(pred_idx == int(c["y"])),
            "latensi_ms": round(lat_satu_ms, 3),
        })

    (out_dir / "contoh_inferensi_val.json").write_text(
        json.dumps(contoh_list, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    ringkas = {
        "jalur_terpilih": "trf",
        "nim_terpilih": "123450001",
        "artefak_ekspor": "results/bmin/model_trf_s2.torchscript",
        "ukuran_kb": kb_trf,
        "latensi_cpu_1sampel_ms": lat_trf,
        "selisih_eager_vs_ts": diff_trf,
        "format_ekspor": "TorchScript (.torchscript — paket onnx/onnxruntime belum terpasang)",
        "data_hash": expected_hash,
        "perbandingan_kandidat_cpu": [
            {
                "jalur": "trf (123450001)",
                "n_params": int(sum(p.numel() for p in model_trf.parameters())),
                "val_macro_f1_3seed": "0.4892 ± 0.1140",
                "ukuran_ts_kb": kb_trf,
                "latensi_cpu_ms": lat_trf,
            },
            {
                "jalur": "rnn (123450066)",
                "n_params": int(sum(p.numel() for p in model_rnn.parameters())),
                "val_macro_f1_3seed": "0.3593 ± 0.1063",
                "ukuran_ts_kb": kb_rnn,
                "latensi_cpu_ms": lat_rnn,
            },
            {
                "jalur": "cnn (122450102)",
                "n_params": int(sum(p.numel() for p in model_cnn.parameters())),
                "val_macro_f1_3seed": "0.3161 ± 0.0780",
                "ukuran_ts_kb": kb_cnn,
                "latensi_cpu_ms": lat_cnn,
            },
        ],
        "contoh_validasi": contoh_list,
    }
    (out_dir / "bmin_benchmark_tim.json").write_text(
        json.dumps(ringkas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(ringkas, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
