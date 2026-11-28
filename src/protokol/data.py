"""Pemuat data kasus Tim 01 — Pengenalan aktivitas di depan meja.

Dibekukan setelah Sprint 0 dengan persetujuan pembimbing.

Kontrak:
    TUGAS = "klasifikasi"
    muat() -> (X_train, y_train, X_val, y_val, X_test, y_test)

Data: sesi sesi-20261116-142449 + rekaman web 2 s.
      8 partisipan (P01–P08), 6 aktivitas, pose 33 landmark × 3 koordinat = 99 fitur.
      Label isyarat dikoreksi: aktivitas terlihat dua kondisi kemudian di dalam blok.

Split: per partisipan (uji per partisipan).
       Indeks partisipan ditentukan oleh split.indeks agar beku di semua laptop.
"""
from __future__ import annotations

import numpy as np

from src.common import manifest, split

TUGAS = "klasifikasi"

# =====================================================================
# KONSTANTA KASUS TIM — sesuaikan bila format data berbeda
# =====================================================================
PARTISIPAN = ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]
KELAS = [
    "duduk_diam",
    "mengetik",
    "menulis",
    "berdiri",
    "berjalan_melintas",
    "mengambil_barang",
]
LABEL_KE_INT = {k: i for i, k in enumerate(KELAS)}
JUMLAH_FITUR = 99          # 33 landmark × 3 koordinat
PANJANG_SEKUENS = 90       # frame setelah potong & resample (sesuaikan)
FPS_TARGET = 10            # target sampling rate (sesuaikan)
DETIK_BUANG_AWAL = 1.0     # buang 1 s awal tiap kondisi (delay isyarat)
GESER_LABEL = 2            # label isyarat dikoreksi: geser −2 kondisi dalam blok

# =====================================================================
# Partisipan mana yang masuk latih / validasi / uji
# Ditentukan oleh split.indeks agar beku (seed 2026) di semua laptop.
# Dari 8 partisipan: 6 latih, 1 validasi, 1 uji.
# =====================================================================
_idx_latih, _idx_holdout = split.indeks(len(PARTISIPAN), porsi_val=0.25)
# porsi_val=0.25 dari 8 → 2 partisipan holdout; ambil 1 val, 1 test
_idx_val = _idx_holdout[:1]
_idx_test = _idx_holdout[1:]

PARTISIPAN_LATIH = [PARTISIPAN[i] for i in sorted(_idx_latih)]
PARTISIPAN_VAL = [PARTISIPAN[i] for i in sorted(_idx_val)]
PARTISIPAN_TEST = [PARTISIPAN[i] for i in sorted(_idx_test)]


def _baca_sesi():
    """Baca data sesi dari berkas di data/.

    PENTING: Sesuaikan fungsi ini dengan format berkas yang diunduh.
    Fungsi ini harus mengembalikan daftar dict per kondisi:
        [{"partisipan": "P01", "aktivitas": "mengetik", "pose": np.array [T, 99]}, ...]

    Contoh di bawah mengasumsikan Parquet; ganti dengan format yang benar.
    """
    import pandas as pd

    m = manifest.baca()
    # --- Baca berkas utama -----------------------------------------------------------
    # Ganti baris di bawah sesuai format data yang sebenarnya.
    berkas = manifest.AKAR / m["berkas"][0]
    if not berkas.exists():
        raise FileNotFoundError(
            f"Berkas data {berkas} tidak ditemukan. "
            f"Unduh dari {m.get('sumber', '?')} dan taruh di data/."
        )

    df = pd.read_parquet(berkas) if berkas.suffix == ".parquet" else pd.read_csv(berkas)

    # --- SESUAIKAN BAGIAN INI dengan kolom yang ada di data --------------------------
    # Contoh asumsi kolom:
    #   partisipan  : str  ("P01", "P02", ...)
    #   blok        : int  (nomor blok / urutan kondisi dalam sesi)
    #   kondisi     : int  (urutan kondisi dalam blok)
    #   aktivitas   : str  (label isyarat — BELUM dikoreksi)
    #   frame       : int  (nomor frame dalam kondisi)
    #   timestamp_s : float (waktu dalam detik sejak awal kondisi)
    #   x0 .. x32, y0 .. y32, z0 .. z32 : float (99 kolom koordinat pose)
    #
    # Jika kolom berbeda, ubah nama di bawah ini.
    # ---------------------------------------------------------------------------------

    kol_partisipan = "partisipan"      # GANTI sesuai kolom di data
    kol_blok = "blok"                  # GANTI
    kol_kondisi = "kondisi"            # GANTI (urutan kondisi dalam blok)
    kol_aktivitas = "aktivitas"        # GANTI (label isyarat asli)
    kol_timestamp = "timestamp_s"      # GANTI (waktu sejak awal kondisi, detik)
    # Kolom fitur pose: semua kolom selain metadata di atas
    kol_meta = {kol_partisipan, kol_blok, kol_kondisi, kol_aktivitas, kol_timestamp, "frame"}
    kol_fitur = [c for c in df.columns if c not in kol_meta]

    if len(kol_fitur) != JUMLAH_FITUR:
        print(f"PERINGATAN: jumlah kolom fitur = {len(kol_fitur)}, diharapkan {JUMLAH_FITUR}")

    kondisi_list = []
    for (pid, blk, kond), grp in df.groupby([kol_partisipan, kol_blok, kol_kondisi]):
        grp = grp.sort_values(kol_timestamp)
        kondisi_list.append({
            "partisipan": pid,
            "blok": blk,
            "kondisi": int(kond),
            "aktivitas_isyarat": grp[kol_aktivitas].iloc[0],
            "pose": grp[kol_fitur].to_numpy(np.float32),
            "timestamp": grp[kol_timestamp].to_numpy(np.float64),
        })

    return kondisi_list


def _koreksi_label(kondisi_list):
    """Koreksi label isyarat: aktivitas terlihat dua kondisi kemudian di dalam blok.

    Artinya isyarat pada kondisi ke-i menghasilkan aktivitas yang teramati pada kondisi ke-i+2.
    Jadi label yang benar untuk data di kondisi ke-k adalah isyarat dari kondisi ke-(k-2).

    Kondisi di awal blok yang tidak punya isyarat 2 langkah sebelumnya dibuang.
    """
    # Kelompokkan per blok (partisipan × blok)
    dari_blok = {}
    for kond in kondisi_list:
        kunci = (kond["partisipan"], kond["blok"])
        dari_blok.setdefault(kunci, []).append(kond)

    hasil = []
    for kunci in sorted(dari_blok):
        daftar = sorted(dari_blok[kunci], key=lambda x: x["kondisi"])
        # Buat pemetaan kondisi → isyarat
        isyarat = {d["kondisi"]: d["aktivitas_isyarat"] for d in daftar}
        for d in daftar:
            k = d["kondisi"]
            # Label yang benar = isyarat dari GESER_LABEL kondisi sebelumnya
            k_sumber = k - GESER_LABEL
            if k_sumber not in isyarat:
                continue  # buang: belum ada isyarat yang mendahului
            d["aktivitas"] = isyarat[k_sumber]
            hasil.append(d)

    return hasil


def _potong_dan_pad(pose, timestamp):
    """Buang DETIK_BUANG_AWAL detik awal, lalu pad/truncate ke PANJANG_SEKUENS frame."""
    # Buang frame di awal
    mask = timestamp >= (timestamp[0] + DETIK_BUANG_AWAL)
    pose = pose[mask]

    # Pad atau truncate
    if len(pose) == 0:
        return np.zeros((PANJANG_SEKUENS, pose.shape[1] if pose.ndim > 1 else JUMLAH_FITUR), np.float32)
    if len(pose) >= PANJANG_SEKUENS:
        return pose[:PANJANG_SEKUENS]
    # Pad dengan nol di akhir
    pad = np.zeros((PANJANG_SEKUENS - len(pose), pose.shape[1]), np.float32)
    return np.vstack([pose, pad])


def muat():
    """Muat dataset Tim 01 — pengenalan aktivitas di depan meja.

    Returns:
        X_train [N_tr, T, F], y_train [N_tr],
        X_val [N_va, T, F], y_val [N_va],
        X_test [N_te, T, F], y_test [N_te]
    """
    m = manifest.baca()

    # 1. Baca data sesi
    kondisi_list = _baca_sesi()

    # 2. Koreksi label isyarat (geser −2 kondisi dalam blok)
    kondisi_list = _koreksi_label(kondisi_list)

    # 3. Potong, buang 1 s awal, pad ke panjang tetap
    X_semua, y_semua, pid_semua = [], [], []
    for kond in kondisi_list:
        aksi = kond["aktivitas"]
        if aksi not in LABEL_KE_INT:
            print(f"PERINGATAN: aktivitas '{aksi}' tidak dikenal, dilewati")
            continue
        sekuens = _potong_dan_pad(kond["pose"], kond["timestamp"])
        X_semua.append(sekuens)
        y_semua.append(LABEL_KE_INT[aksi])
        pid_semua.append(kond["partisipan"])

    X_semua = np.stack(X_semua, axis=0)         # [N, T, F]
    y_semua = np.array(y_semua, dtype=np.int64)  # [N]
    pid_semua = np.array(pid_semua)              # [N]

    # 4. Split per partisipan
    mask_tr = np.isin(pid_semua, PARTISIPAN_LATIH)
    mask_va = np.isin(pid_semua, PARTISIPAN_VAL)
    mask_te = np.isin(pid_semua, PARTISIPAN_TEST)

    X_train, y_train = X_semua[mask_tr], y_semua[mask_tr]
    X_val, y_val = X_semua[mask_va], y_semua[mask_va]
    X_test, y_test = X_semua[mask_te], y_semua[mask_te]

    # Ganti NaN dengan 0
    X_train = np.nan_to_num(X_train, nan=0.0)
    X_val = np.nan_to_num(X_val, nan=0.0)
    X_test = np.nan_to_num(X_test, nan=0.0)

    print(f"Data dimuat: latih={len(X_train)} ({PARTISIPAN_LATIH}), "
          f"val={len(X_val)} ({PARTISIPAN_VAL}), "
          f"test={len(X_test)} ({PARTISIPAN_TEST})")
    print(f"Bentuk X: {X_train.shape}, kelas: {np.unique(y_train)}")

    return X_train, y_train, X_val, y_val, X_test, y_test
