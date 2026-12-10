"""Uji pemisah per partisipan: tidak ada satuan yang muncul di dua sisi split."""
from __future__ import annotations

import numpy as np
import pytest

from src.protokol import sesi


def _data_contoh() -> dict:
    peserta = np.array(
        ["P01"] * 4 + ["P02"] * 4 + ["P03"] * 4 + ["P04"] * 4 + ["P05"] * 4
    )
    # kondisi harus unik per peserta: 4 kondisi untuk tiap peserta.
    kondisi = np.array(
        [f"{p}-K{j + 1:02d}" for p in ("P01", "P02", "P03", "P04", "P05") for j in range(4)]
    )
    frame = np.arange(len(peserta), dtype=int)
    y = np.tile(np.arange(4, dtype=int), 5)
    X = np.zeros((len(peserta), 21, 3), np.float32)
    return {"X": X, "y": y, "peserta": peserta, "kondisi": kondisi, "frame": frame}


def _irisan_terlarang(d: dict, s: dict) -> list[str]:
    salah = []
    for unit in ("peserta", "kondisi", "frame"):
        latih = set(d[unit][s["latih"]].astype(str).tolist())
        validasi = set(d[unit][s["validasi"]].astype(str).tolist())
        uji = set(d[unit][s["uji"]].astype(str).tolist())
        if latih & validasi or latih & uji or validasi & uji:
            salah.append(unit)
    return salah


def test_split_beku_tidak_beririsan():
    d = _data_contoh()
    meta = {
        "split_beku": {
            "latih": ["P01", "P02", "P03"],
            "validasi": ["P04"],
            "uji": ["P05"],
        }
    }
    s = sesi.bagi(d, meta)
    assert _irisan_terlarang(d, s) == []
    assert set(d["peserta"][s["latih"]].tolist()) == {"P01", "P02", "P03"}
    assert set(d["peserta"][s["validasi"]].tolist()) == {"P04"}
    assert set(d["peserta"][s["uji"]].tolist()) == {"P05"}


def test_lipat_groupkfold_tidak_beririsan():
    d = _data_contoh()
    for p in ("P01", "P02", "P03", "P04", "P05"):
        s = sesi.bagi(d, meta=None, lipat=p)
        assert _irisan_terlarang(d, s) == []
        assert set(d["peserta"][s["uji"]].tolist()) == {p}
        assert p not in set(d["peserta"][s["latih"]].tolist())
        assert p not in set(d["peserta"][s["validasi"]].tolist())


def test_split_eksplisit_tumpang_tindih_ditolak():
    d = _data_contoh()
    with pytest.raises(ValueError):
        sesi.bagi(d, meta=None, latih=["P01"], validasi=["P01"], uji=["P02"])


def test_data_nyata_tidak_beririsan():
    d, meta = sesi.muat_mentah()
    s = sesi.bagi(d, meta)
    assert _irisan_terlarang(d, s) == []

    # Pemeriksaan tambahan: tidak ada kondisi/frame yang sama di latih dan validasi.
    latih_kondisi = set(d["kondisi"][s["latih"]].astype(str).tolist())
    val_kondisi = set(d["kondisi"][s["validasi"]].astype(str).tolist())
    latih_frame = set(d["frame"][s["latih"]].astype(int).tolist())
    val_frame = set(d["frame"][s["validasi"]].astype(int).tolist())
    assert latih_kondisi.isdisjoint(val_kondisi)
    assert latih_frame.isdisjoint(val_frame)
