"""Pemuat data kasus Tim 01 — Pengenalan aktivitas di depan meja.

Protokol tim (Sprint 0 -> pembaruan Sprint 2 terdokumentasi di PROTOKOL.md).

Kontrak:
    TUGAS = "klasifikasi"
    muat(koreksi=None, geser_label=0, filter_kosong=False) -> (X_train, y_train, X_val, y_val, X_test, y_test)

Data: sesi sesi-20261116-142449 (Eksperimen · tim 1, 16 Nov 2026).
      8 partisipan (P01–P08), 6 aktivitas, 96 kondisi (12 per partisipan, 2 ulangan × 6 aktivitas).
      Sensor: IMU (akselerometer ax,ay,az + giroskop gx,gy,gz) = 6 fitur.
      Tiap kondisi 10 detik, label dari label.csv.

Pembaruan Sprint 2:
- Menjaga pemanggilan baku ``muat()`` kompatibel penuh dengan seluruh jalur tim
  (72 latih / 12 val / 12 uji, [N, 100, 6], data_hash 67c190e262b6dde004d840d262ddcdf9).
- Menambahkan sakelar satu-panggilan untuk ablation sebelum vs sesudah koreksi:
  * ``koreksi=True`` / ``filter_kosong=True``: menyaring 3 kondisi 0-IMU (#13, #18, #29)
    akibat putus Wi-Fi ESP32.
  * ``geser_label=2``: memasangkan label kondisi k dengan jendela sinyal kondisi k+2 di dalam
    blok partisipan yang sama (membuang 2 kondisi akhir tiap blok = 16 kondisi).
- Menambahkan ``contoh_inferensi()`` (contoh masukan + label protokol) untuk koordinasi B-min.

Split: per partisipan — seed 2026 menentukan pembagian latih/val/test (6 / 1 / 1).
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


def pemisah_partisipan() -> dict[str, list[str]]:
    """Kembalikan pembagian partisipan yang saling lepas antara latih, validasi, dan uji."""
    return {
        "latih": list(PARTISIPAN_LATIH),
        "val": list(PARTISIPAN_VAL),
        "test": list(PARTISIPAN_TEST),
    }


def _baca_label(path: Path | None = None):
    """Baca label.csv → daftar dict per kondisi dengan t_mulai, t_selesai, partisipan, aktivitas."""
    if path is None:
        path = manifest.AKAR / "data" / SESI / "label.csv"
    if not path.exists():
        raise FileNotFoundError(f"label.csv tidak ditemukan di {path}")
    kondisi = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            kondisi.append({
                "no": int(row["no"]),
                "blok": row.get("blok", row["partisipan"]).strip(),
                "partisipan": row["partisipan"].strip(),
                "aktivitas": row["aktivitas"].strip(),
                "t_mulai": float(row["t_mulai_host"]),
                "t_selesai": float(row["t_selesai_host"]),
            })
    return kondisi


def _baca_imu(path: Path | None = None):
    """Baca imu.csv → arrays t_host, fitur [N, 6] (melewati baris rusak akibat log ESP32)."""
    if path is None:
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
                continue  # lewati baris rusak (misal log ESP32 '# antrean perintah penuh' tercampur)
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


def saring_kondisi_berurutan(
    kondisi_list: list[dict],
    geser_kondisi: int = 0,
) -> tuple[list[tuple[dict, dict]], list[int]]:
    """Pasangkan tiap kondisi label dengan kondisi jendela sinyal (geser_kondisi >= 0).

    Menjamin penggeseran TIDAK pernah menyeberang blok partisipan yang berbeda:
    kondisi akhir blok yang tidak memiliki pasangan k + geser_kondisi dibuang.

    Returns:
        pasangan: daftar (kondisi_label, kondisi_sinyal)
        dibuang : daftar nomor kondisi yang dibuang karena batas blok
    """
    if geser_kondisi < 0:
        raise ValueError("geser_kondisi harus >= 0")
    urut = sorted(kondisi_list, key=lambda c: c["no"])
    if geser_kondisi == 0:
        return [(c, c) for c in urut], []

    pasangan: list[tuple[dict, dict]] = []
    dibuang: list[int] = []
    for i, c_lbl in enumerate(urut):
        j = i + geser_kondisi
        if (
            j < len(urut)
            and urut[j]["partisipan"] == c_lbl["partisipan"]
            and urut[j].get("blok", urut[j]["partisipan"]) == c_lbl.get("blok", c_lbl["partisipan"])
        ):
            pasangan.append((c_lbl, urut[j]))
        else:
            dibuang.append(int(c_lbl["no"]))
    return pasangan, dibuang


def _hitung_sampel_segmen(t_imu: np.ndarray, t_mulai: float, t_selesai: float) -> int:
    i_start = int(np.searchsorted(t_imu, t_mulai, side="left"))
    i_end = int(np.searchsorted(t_imu, t_selesai, side="right"))
    return max(0, i_end - i_start)


def muat(
    koreksi: bool | None = None,
    geser_label: int = 0,
    filter_kosong: bool = False,
):
    """Muat dataset Tim 01 — pengenalan aktivitas di depan meja.

    Args:
        koreksi: Sakelar satu-klik untuk ablation Sprint 2:
            - None  : perilaku baku tim (96 kondisi penuh, geser_label=0, filter_kosong=False)
            - False : versi sebelum koreksi (geser_label=0, filter_kosong=False)
            - True  : aktifkan filter kondisi 0-IMU (mengeluarkan #13, #18, #29)
        geser_label: Geser label intra-blok (0 = apa adanya, 2 = kondisi k → IMU k+2).
        filter_kosong: True untuk membuang kondisi yang memiliki 0 sampel IMU.

    Returns:
        X_train [N_tr, 100, 6], y_train [N_tr],
        X_val   [N_va, 100, 6], y_val   [N_va],
        X_test  [N_te, 100, 6], y_test  [N_te]
    """
    if koreksi is True:
        filter_kosong = True
    elif koreksi is False:
        geser_label = 0
        filter_kosong = False

    _ = manifest.baca()  # validasi MANIFEST

    # 1. Baca label dan IMU
    kondisi_list = _baca_label()
    t_imu, fitur_imu = _baca_imu()

    # 2. Pasangkan label & jendela sinyal (dengan batas blok bila geser_label > 0)
    pasangan, dibuang_geser = saring_kondisi_berurutan(kondisi_list, geser_kondisi=geser_label)

    # 3. Potong tiap kondisi, resample, dan kelompokkan per partisipan
    X_semua, y_semua, pid_semua, dibuang_kosong = [], [], [], []
    for k_lbl, k_sig in pasangan:
        aksi = k_lbl["aktivitas"]
        if aksi not in LABEL_KE_INT:
            print(f"PERINGATAN: aktivitas '{aksi}' tidak dikenal, dilewati")
            continue
        if filter_kosong and _hitung_sampel_segmen(t_imu, k_sig["t_mulai"], k_sig["t_selesai"]) == 0:
            dibuang_kosong.append(int(k_lbl["no"]))
            continue
        sekuens = _potong_dan_resample(t_imu, fitur_imu, k_sig["t_mulai"], k_sig["t_selesai"])
        X_semua.append(sekuens)
        y_semua.append(LABEL_KE_INT[aksi])
        pid_semua.append(k_lbl["partisipan"])

    X_semua = np.stack(X_semua, axis=0)         # [N, 100, 6]
    y_semua = np.array(y_semua, dtype=np.int64)
    pid_semua = np.array(pid_semua)

    # 4. Split per partisipan
    mask_tr = np.isin(pid_semua, PARTISIPAN_LATIH)
    mask_va = np.isin(pid_semua, PARTISIPAN_VAL)
    mask_te = np.isin(pid_semua, PARTISIPAN_TEST)

    X_train, y_train = X_semua[mask_tr], y_semua[mask_tr]
    X_val, y_val = X_semua[mask_va], y_semua[mask_va]
    X_test, y_test = X_semua[mask_te], y_semua[mask_te]

    ekstra = ""
    if geser_label > 0 or filter_kosong:
        ekstra = f" [geser={geser_label} (-{len(dibuang_geser)}), filter_kosong={filter_kosong} (-{len(dibuang_kosong)})]"
    print(
        f"Data dimuat{ekstra}: latih={len(X_train)} ({PARTISIPAN_LATIH}), "
        f"val={len(X_val)} ({PARTISIPAN_VAL}), "
        f"test={len(X_test)} ({PARTISIPAN_TEST})"
    )
    print(f"Bentuk X: {X_train.shape}, kelas: {np.unique(y_train)}")

    return X_train, y_train, X_val, y_val, X_test, y_test


def contoh_inferensi(split_nama: str = "val", indeks: int = 0) -> dict:
    """Siapkan satu contoh inferensi siap pakai beserta label protokol tim."""
    X_tr, y_tr, X_va, y_va, X_te, y_te = muat()
    peta = {
        "train": (X_tr, y_tr, PARTISIPAN_LATIH),
        "val": (X_va, y_va, PARTISIPAN_VAL),
        "test": (X_te, y_te, PARTISIPAN_TEST),
    }
    if split_nama not in peta:
        raise ValueError(f"split_nama harus salah satu dari {list(peta)}, diterima {split_nama}")
    X_s, y_s, pids = peta[split_nama]
    if not 0 <= indeks < len(X_s):
        raise IndexError(f"indeks {indeks} di luar jangkauan [0, {len(X_s) - 1}]")
    label_int = int(y_s[indeks])
    return {
        "split": split_nama,
        "indeks": indeks,
        "partisipan": pids if len(pids) == 1 else pids,
        "X": X_s[indeks],
        "y": label_int,
        "aktivitas": KELAS[label_int],
        "bentuk": list(X_s[indeks].shape),
        "data_hash": manifest.data_hash(f"split:{split.SEED_SPLIT}".encode()),
    }
