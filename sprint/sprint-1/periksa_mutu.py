"""Skrip pemeriksaan mutu data & kesamaan data_hash Tim 01 (read-only).

Dijalankan anggota yang memiliki salinan data lokal di data/:
    python sprint/sprint-1/periksa_mutu.py

Skrip ini tidak mengubah src/protokol/ maupun src/common/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402


def main() -> None:
    sesi = AKAR / "data" / data.SESI
    web = AKAR / "data" / "tim01_web-20261116-142455-6139"

    # 1. Verifikasi integritas berkas terhadap manifest.json sesi
    sesi_man = json.loads((sesi / "manifest.json").read_text("utf-8"))
    sha_cek = {}
    for nama, meta in sesi_man["berkas"].items():
        p = sesi / nama
        if not p.exists():
            sha_cek[nama] = {"ada": False}
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        b = p.stat().st_size
        sha_cek[nama] = {
            "ada": True,
            "bytes_aktual": b,
            "bytes_manifest": meta["bytes"],
            "sha256_cocok": h == meta["sha256"],
        }

    # 2. Baca label.csv & cek jumlah kondisi
    with open(sesi / "label.csv", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))

    per_pid = dict(sorted(Counter(r["partisipan"].strip() for r in labels).items()))
    per_akt = dict(Counter(r["aktivitas"].strip() for r in labels))
    durasi = [float(r["t_selesai_host"]) - float(r["t_mulai_host"]) for r in labels]

    # 3. Baca imu.csv & catat baris rusak yang dilewati
    total_baris_imu = 0
    baris_rusak = []
    t_imu_list = []
    with open(sesi / "imu.csv", encoding="utf-8") as f:
        for nomor_baris, r in enumerate(csv.DictReader(f), start=2):
            total_baris_imu += 1
            try:
                t = float(r["t_host"])
                _ = [float(r[k]) for k in data.KOLOM_FITUR]
                t_imu_list.append(t)
            except (ValueError, TypeError) as err:
                baris_rusak.append({"baris_csv": nomor_baris, "alasan": str(err)})

    t_imu = np.array(t_imu_list, dtype=np.float64)
    kondisi_kosong = []
    kondisi_rendah = []
    for r in labels:
        ts, te = float(r["t_mulai_host"]), float(r["t_selesai_host"])
        cnt = int(((t_imu >= ts) & (t_imu <= te)).sum())
        info = {
            "no": int(r["no"]),
            "blok": int(r["blok"]),
            "partisipan": r["partisipan"].strip(),
            "aktivitas": r["aktivitas"].strip(),
            "mulai_iso": r["mulai_iso"],
            "n_imu": cnt,
        }
        if cnt == 0:
            kondisi_kosong.append(info)
        elif cnt < 100:
            kondisi_rendah.append(info)

    # 4. Catatan log.txt
    log_lines = (sesi / "log.txt").read_text("utf-8").splitlines()
    wifi_putus = sum("Wi-Fi ke ESP32 putus" in l for l in log_lines)
    antrean_penuh = sum("antrean perintah penuh" in l for l in log_lines)

    # 5. Kamera web (jika tersedia lokal)
    info_web = {"tersedia": web.exists()}
    if web.exists():
        rekam = json.loads((web / "rekam-web.json").read_text("utf-8"))
        with open(web / "kamera_index.csv", encoding="utf-8") as f:
            krows = list(csv.DictReader(f))
        kt = np.array([float(r["t_host"]) for r in krows])
        kdt = np.diff(kt)
        info_web.update({
            "kamera": rekam["perangkat"].get("kamera"),
            "resolusi": rekam["perangkat"].get("resolusi"),
            "n_bingkai": len(krows),
            "selang_median_ms": round(float(np.median(kdt)) * 1000, 1),
            "celah_maks_s": round(float(kdt.max()), 2),
            "celah_gt_3s": int((kdt > 3.0).sum()),
        })

    # 6. Kesamaan data_hash seluruh tim
    expected_hash = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    hash_tim = {}
    for p in sorted((AKAR / "results").glob("*/metrics.json")):
        d = json.loads(p.read_text("utf-8"))
        hash_tim[p.parent.name] = {
            "model": d.get("model"),
            "seed": d.get("seed"),
            "n_val": d.get("n_val"),
            "data_hash": d.get("data_hash"),
            "cocok": d.get("data_hash") == expected_hash,
        }

    ringkasan = {
        "sesi": data.SESI,
        "tanggal_slot": "2026-11-16",
        "sha256_berkas": sha_cek,
        "n_kondisi": len(labels),
        "per_partisipan": per_pid,
        "per_aktivitas": per_akt,
        "durasi_kondisi_s": {
            "min": round(min(durasi), 4),
            "median": round(float(np.median(durasi)), 4),
            "maks": round(max(durasi), 4),
        },
        "imu": {
            "total_baris": total_baris_imu,
            "valid": len(t_imu_list),
            "dikeluarkan_rusak": len(baris_rusak),
            "detail_baris_rusak": baris_rusak,
            "kondisi_0_sampel": kondisi_kosong,
            "kondisi_kurang_100_sampel": kondisi_rendah,
        },
        "log_sesi": {
            "total_baris": len(log_lines),
            "wifi_putus": wifi_putus,
            "antrean_penuh": antrean_penuh,
        },
        "rekam_web": info_web,
        "data_hash_baku": expected_hash,
        "kesamaan_data_hash_tim": hash_tim,
    }
    print(json.dumps(ringkasan, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
