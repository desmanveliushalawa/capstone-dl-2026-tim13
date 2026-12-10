"""Uji aturan pemotongan jendela Sprint 2.

Fokus: buang 1 detik pertama, batas akhir eksklusif, hanya frame bertangan,
hanya frame di dalam blok peserta, dan dua slot berurutan tidak beririsan.
"""
from __future__ import annotations

import numpy as np
from pemotong import potong


def test_opsi_bawaan_sesuai_protokol():
    opsi = potong.Opsi()
    assert opsi.durasi == 3.0
    assert opsi.buang == 1.0
    assert opsi.jeda == 0.5
    assert opsi.slot == "rencana"


def test_buang_satu_detik_pertama():
    t = np.arange(0.0, 10.0, 1.0)
    valid = np.ones(len(t), bool)
    idx = potong.pilih_indeks(valid, t, mulai=0.0, akhir=3.0, buang=1.0, a=0, z=10)
    assert idx.tolist() == [1, 2]


def test_batas_akhir_eksklusif():
    t = np.arange(0.0, 10.0, 1.0)
    valid = np.ones(len(t), bool)
    idx = potong.pilih_indeks(valid, t, mulai=0.0, akhir=3.0, buang=0.0, a=0, z=10)
    assert idx.tolist() == [0, 1, 2]
    assert 3 not in idx.tolist()


def test_hanya_frame_bertangan():
    t = np.arange(0.0, 6.0, 1.0)
    valid = np.array([True, False, True, False, True, False])
    idx = potong.pilih_indeks(valid, t, mulai=0.0, akhir=6.0, buang=0.0, a=0, z=6)
    assert idx.tolist() == [0, 2, 4]


def test_hanya_dalam_blok_peserta():
    t = np.arange(0.0, 12.0, 1.0)
    valid = np.ones(len(t), bool)
    idx = potong.pilih_indeks(valid, t, mulai=0.0, akhir=12.0, buang=0.0, a=4, z=8)
    assert idx.tolist() == [4, 5, 6, 7]


def test_slot_terlalu_pendek_tidak_menghasilkan_frame():
    t = np.arange(0.0, 5.0, 1.0)
    valid = np.ones(len(t), bool)
    idx = potong.pilih_indeks(valid, t, mulai=0.0, akhir=1.0, buang=1.0, a=0, z=5)
    assert idx.size == 0


def test_dua_slot_berurutan_tidak_beririsan():
    t = np.arange(0.0, 10.0, 1.0)
    valid = np.ones(len(t), bool)
    slot_1 = potong.pilih_indeks(valid, t, mulai=0.0, akhir=3.0, buang=1.0, a=0, z=10)
    slot_2 = potong.pilih_indeks(valid, t, mulai=3.5, akhir=6.5, buang=1.0, a=0, z=10)
    assert set(slot_1.tolist()).isdisjoint(set(slot_2.tolist()))
    assert slot_1.tolist() == [1, 2]
    assert slot_2.tolist() == [5, 6]
