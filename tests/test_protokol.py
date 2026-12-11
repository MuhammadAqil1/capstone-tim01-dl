"""Uji protokol Tim 01 (pemotong jendela, batas blok, pemisah partisipan, sakelar koreksi, dan data_hash).

    python -m pytest -q
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.common import manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402


def test_pemisah_partisipan_disjoint():
    """Tidak ada satu partisipan pun yang muncul di latih, validasi, dan uji sekaligus."""
    bagian = data.pemisah_partisipan()
    latih = set(bagian["latih"])
    val = set(bagian["val"])
    test = set(bagian["test"])

    assert len(latih) == 6 and len(val) == 1 and len(test) == 1
    assert latih.isdisjoint(val)
    assert latih.isdisjoint(test)
    assert val.isdisjoint(test)
    assert latih | val | test == set(data.PARTISIPAN)


def test_pemotong_jendela_resample():
    """Pemotong menghasilkan tepat [100, 6] dan mengembalikan nol bila segmen kosong."""
    t_imu = np.linspace(100.0, 110.0, 200, endpoint=False)
    fitur = np.arange(200 * 6, dtype=np.float32).reshape(200, 6)

    potongan = data._potong_dan_resample(t_imu, fitur, 100.0, 110.0)
    assert potongan.shape == (data.PANJANG_SEKUENS, data.JUMLAH_FITUR)
    assert potongan.dtype == np.float32

    kosong = data._potong_dan_resample(t_imu, fitur, 500.0, 510.0)
    assert kosong.shape == (data.PANJANG_SEKUENS, data.JUMLAH_FITUR)
    assert float(np.abs(kosong).sum()) == 0.0


def test_saring_geser_tidak_menyeberang_blok():
    """Sakelar geser_kondisi=2 wajib membuang 2 kondisi terakhir tiap blok partisipan."""
    sintetis = []
    no = 1
    for blok_idx, pid in enumerate(["P01", "P02"], start=1):
        for _ in range(5):
            sintetis.append({
                "no": no,
                "blok": str(blok_idx),
                "partisipan": pid,
                "aktivitas": "duduk diam",
                "t_mulai": float(no * 10),
                "t_selesai": float(no * 10 + 10),
            })
            no += 1

    pasangan_0, buang_0 = data.saring_kondisi_berurutan(sintetis, geser_kondisi=0)
    assert len(pasangan_0) == 10 and buang_0 == []

    pasangan_2, buang_2 = data.saring_kondisi_berurutan(sintetis, geser_kondisi=2)
    assert buang_2 == [4, 5, 9, 10]
    assert [c_lbl["no"] for c_lbl, _ in pasangan_2] == [1, 2, 3, 6, 7, 8]
    for c_lbl, c_sig in pasangan_2:
        assert c_lbl["partisipan"] == c_sig["partisipan"]
        assert c_sig["no"] == c_lbl["no"] + 2


def test_kesamaan_data_hash_tim_dan_final_belum_disentuh():
    """Seluruh results/*/metrics.json memakai data_hash identik dan belum menyentuh data uji."""
    daftar = sorted((AKAR / "results").glob("*/metrics.json"))
    assert len(daftar) >= 5, "Hasil model anggota tim belum lengkap."

    semua_hash = set()
    for p in daftar:
        isi = json.loads(p.read_text("utf-8"))
        semua_hash.add(isi.get("data_hash"))
        assert int(isi.get("n_test", 0)) == 0, f"{p} sudah menyentuh data uji (n_test != 0)!"

    assert len(semua_hash) == 1, f"Terdapat data_hash berbeda di tim: {semua_hash}"


DATA_ADA = (AKAR / "data" / data.SESI / "imu.csv").exists() and (AKAR / "data" / data.SESI / "label.csv").exists()
nyata = pytest.mark.skipif(not DATA_ADA, reason="data sesi lokal belum diunduh")


@nyata
def test_muat_baku_dan_sakelar_koreksi():
    """Verifikasi pemuatan baku (72/12/12), filter 0-IMU (69/12/12), dan sakelar geser +2 (60/10/10)."""
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    assert Xtr.shape == (72, 100, 6) and Xva.shape == (12, 100, 6) and Xte.shape == (12, 100, 6)
    assert set(np.unique(ytr).tolist()) == set(range(6))
    assert set(np.unique(yva).tolist()) == set(range(6))

    Xtr_k, ytr_k, Xva_k, _, Xte_k, _ = data.muat(koreksi=True)
    assert Xtr_k.shape == (69, 100, 6) and Xva_k.shape == (12, 100, 6) and Xte_k.shape == (12, 100, 6)
    assert int(np.all(Xtr_k == 0, axis=(1, 2)).sum()) == 0

    Xtr_g, ytr_g, Xva_g, _, Xte_g, _ = data.muat(geser_label=2)
    assert Xtr_g.shape == (60, 100, 6) and Xva_g.shape == (10, 100, 6) and Xte_g.shape == (10, 100, 6)

    expected = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    m_cnn = json.loads((AKAR / "results" / "122450102" / "metrics.json").read_text("utf-8"))
    assert m_cnn["data_hash"] == expected


@nyata
def test_contoh_inferensi_valid():
    """Contoh inferensi mengembalikan bentuk [100, 6], label valid, dan data_hash baku."""
    contoh = data.contoh_inferensi(split_nama="val", indeks=0)
    assert contoh["X"].shape == (100, 6)
    assert 0 <= contoh["y"] < len(data.KELAS)
    assert contoh["aktivitas"] == data.KELAS[contoh["y"]]
    assert contoh["data_hash"] == manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
