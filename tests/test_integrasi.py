"""Audit artefak Sprint 2 tanpa mengevaluasi P02."""
import json
from pathlib import Path

import numpy as np
import pytest

from src.common.evaluate import metrik_klasifikasi
from src.protokol import data

ROOT = Path(__file__).resolve().parents[1]
HASH = "67c190e262b6dde004d840d262ddcdf9"
JALUR = ["baseline", "122450102", "123450001", "123450026", "123450066", "ae", "non-dl"]


@pytest.fixture(scope="module")
def label_val():
    folder = ROOT / "data" / data.SESI
    if not all((folder / nama).is_file() for nama in ("imu.csv", "label.csv")):
        pytest.skip("CSV sesi belum tersedia")
    return np.asarray(data.muat()[3])


@pytest.mark.parametrize("nama", JALUR)
def test_artefak(nama):
    folder = ROOT / "results" / nama
    hasil = json.loads((folder / "metrics.json").read_text("utf-8"))
    assert hasil["data_hash"] == HASH
    assert (hasil["n_val"], hasil["n_test"]) == (12, 0)
    assert not any(k.startswith("test_") for k in hasil["metrik"])
    pred = np.load(folder / "pred_val.npy")
    assert pred.shape == (12,) and np.isin(pred, np.arange(6)).all()


@pytest.mark.parametrize("nama", JALUR)
def test_metrik(nama, label_val):
    folder = ROOT / "results" / nama
    hasil = json.loads((folder / "metrics.json").read_text("utf-8"))
    skor = metrik_klasifikasi(label_val, np.load(folder / "pred_val.npy"))
    for k, v in skor.items():
        assert hasil["metrik"]["val_" + k] == pytest.approx(v, abs=1e-6)
