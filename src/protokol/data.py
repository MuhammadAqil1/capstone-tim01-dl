"""Pemuat data kasus Tim 01 — Pengenalan aktivitas di depan meja.

Dibekukan setelah Sprint 0 dengan persetujuan pembimbing.

Kontrak:
    TUGAS = "klasifikasi"
    muat() -> (X_train, y_train, X_val, y_val, X_test, y_test)

Data: sesi sesi-20261116-142449 (Eksperimen · tim 1).
      8 partisipan (P01–P08), 6 aktivitas, 96 kondisi (12 per partisipan, 2 ulangan × 6 aktivitas).
      Sensor: IMU (akselerometer ax,ay,az + giroskop gx,gy,gz) = 6 fitur.
      Tiap kondisi 10 detik, label dari label.csv (isyarat sudah dikoreksi oleh rencana eksperimen).

Split: per partisipan — seed 2026 menentukan pembagian latih/val/test.
Masukan model: urutan IMU 10 fps resampled, 10 s = 100 frame → [N, 100, 6].
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from src.common import manifest, split

TUGAS = "klasifikasi"

# =====================================================================
# KONSTANTA KASUS TIM
# =====================================================================
SESI = "sesi-20261116-142449"
PARTISIPAN = ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
KELAS = [
    "duduk diam",
    "mengetik",
    "menulis",
    "berdiri",
    "berjalan melintas",
    "mengambil barang dari kotak",
]
LABEL_KE_INT = {k: i for i, k in enumerate(KELAS)}
KOLOM_FITUR = ["ax", "ay", "az", "gx", "gy", "gz"]   # 6 fitur dari IMU
JUMLAH_FITUR = len(KOLOM_FITUR)                        # 6
FPS_TARGET = 10         # resample ke 10 fps (sesuai rencana.yaml: masukan_model 10 fps)
DURASI_KONDISI = 10     # detik per kondisi
PANJANG_SEKUENS = FPS_TARGET * DURASI_KONDISI           # 100 frame

# =====================================================================
# Split partisipan (beku seed 2026)
# Dari 8 partisipan: 6 latih, 1 validasi, 1 uji
# =====================================================================
_idx_latih, _idx_holdout = split.indeks(len(PARTISIPAN), porsi_val=0.25)
_idx_val = _idx_holdout[:1]
_idx_test = _idx_holdout[1:]

PARTISIPAN_LATIH = [PARTISIPAN[i] for i in sorted(_idx_latih)]
PARTISIPAN_VAL = [PARTISIPAN[i] for i in sorted(_idx_val)]
PARTISIPAN_TEST = [PARTISIPAN[i] for i in sorted(_idx_test)]


def _baca_label():
    """Baca label.csv → daftar dict per kondisi dengan t_mulai, t_selesai, partisipan, aktivitas."""
    path = manifest.AKAR / "data" / SESI / "label.csv"
    if not path.exists():
        raise FileNotFoundError(f"label.csv tidak ditemukan di {path}")
    kondisi = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kondisi.append({
                "no": int(row["no"]),
                "partisipan": row["partisipan"].strip(),
                "aktivitas": row["aktivitas"].strip(),
                "t_mulai": float(row["t_mulai_host"]),
                "t_selesai": float(row["t_selesai_host"]),
            })
    return kondisi


def _baca_imu():
    """Baca imu.csv → arrays t_host, fitur [N, 6]."""
    path = manifest.AKAR / "data" / SESI / "imu.csv"
    if not path.exists():
        raise FileNotFoundError(f"imu.csv tidak ditemukan di {path}")

    t_list = []
    fitur_list = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                t = float(row["t_host"])
                vals = [
                    float(row["ax"]), float(row["ay"]), float(row["az"]),
                    float(row["gx"]), float(row["gy"]), float(row["gz"]),
                ]
            except (ValueError, TypeError):
                continue  # lewati baris rusak (misal log ESP32 tercampur)
            t_list.append(t)
            fitur_list.append(vals)

    return np.array(t_list, dtype=np.float64), np.array(fitur_list, dtype=np.float32)


def _potong_dan_resample(t_imu, fitur_imu, t_mulai, t_selesai):
    """Potong IMU untuk satu kondisi dan resample ke FPS_TARGET × DURASI_KONDISI frame.

    Menggunakan nearest-neighbor interpolasi pada grid waktu tetap 10 fps.
    """
    # Cari indeks dalam rentang [t_mulai, t_selesai)
    i_start = np.searchsorted(t_imu, t_mulai, side="left")
    i_end = np.searchsorted(t_imu, t_selesai, side="right")
    t_seg = t_imu[i_start:i_end]
    f_seg = fitur_imu[i_start:i_end]

    if len(t_seg) == 0:
        return np.zeros((PANJANG_SEKUENS, JUMLAH_FITUR), dtype=np.float32)

    # Grid waktu tetap: 100 titik merata dalam 10 detik
    t_grid = np.linspace(t_mulai, t_selesai, PANJANG_SEKUENS, endpoint=False)

    # Nearest-neighbor: untuk tiap titik grid, cari frame IMU terdekat
    idx = np.searchsorted(t_seg, t_grid, side="right")
    idx = np.clip(idx, 0, len(t_seg) - 1)

    return f_seg[idx]


def muat():
    """Muat dataset Tim 01 — pengenalan aktivitas di depan meja.

    Returns:
        X_train [N_tr, 100, 6], y_train [N_tr],
        X_val   [N_va, 100, 6], y_val   [N_va],
        X_test  [N_te, 100, 6], y_test  [N_te]
    """
    _ = manifest.baca()  # validasi MANIFEST

    # 1. Baca label dan IMU
    kondisi_list = _baca_label()
    t_imu, fitur_imu = _baca_imu()

    # 2. Potong tiap kondisi, resample, dan kelompokkan per partisipan
    X_semua, y_semua, pid_semua = [], [], []
    for kond in kondisi_list:
        aksi = kond["aktivitas"]
        if aksi not in LABEL_KE_INT:
            print(f"PERINGATAN: aktivitas '{aksi}' tidak dikenal, dilewati")
            continue
        sekuens = _potong_dan_resample(t_imu, fitur_imu, kond["t_mulai"], kond["t_selesai"])
        X_semua.append(sekuens)
        y_semua.append(LABEL_KE_INT[aksi])
        pid_semua.append(kond["partisipan"])

    X_semua = np.stack(X_semua, axis=0)         # [96, 100, 6]
    y_semua = np.array(y_semua, dtype=np.int64)
    pid_semua = np.array(pid_semua)

    # 3. Split per partisipan
    mask_tr = np.isin(pid_semua, PARTISIPAN_LATIH)
    mask_va = np.isin(pid_semua, PARTISIPAN_VAL)
    mask_te = np.isin(pid_semua, PARTISIPAN_TEST)

    X_train, y_train = X_semua[mask_tr], y_semua[mask_tr]
    X_val, y_val = X_semua[mask_va], y_semua[mask_va]
    X_test, y_test = X_semua[mask_te], y_semua[mask_te]

    print(f"Data dimuat: latih={len(X_train)} ({PARTISIPAN_LATIH}), "
          f"val={len(X_val)} ({PARTISIPAN_VAL}), "
          f"test={len(X_test)} ({PARTISIPAN_TEST})")
    print(f"Bentuk X: {X_train.shape}, kelas: {np.unique(y_train)}")

    return X_train, y_train, X_val, y_val, X_test, y_test
