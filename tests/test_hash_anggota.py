"""Uji konsistensi hash dan status data uji Sprint 2."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

AKAR = Path(__file__).resolve().parents[1]
MANIFEST = AKAR / "data" / "MANIFEST.json"
SESI = AKAR / "sprint" / "sprint-1" / "sesi_simulasi"


def _metrics() -> list[Path]:
    return sorted((AKAR / "results").glob("*/metrics.json"))


def test_semua_anggota_memakai_data_hash_yang_sama():
    berkas = _metrics()
    if not berkas:
        pytest.skip("belum ada results/*/metrics.json")
    hashes = set()
    for p in berkas:
        d = json.loads(p.read_text(encoding="utf-8"))
        hashes.add(d.get("data_hash"))
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert hashes == {manifest.get("data_hash")}


def test_data_uji_final_belum_disentuh():
    for p in _metrics():
        d = json.loads(p.read_text(encoding="utf-8"))
        assert int(d.get("n_test") or 0) == 0, f"{p} sudah mengevaluasi data uji"
        assert not any(k.startswith("test_") for k in d.get("metrik", {})), p


def test_hash_sesi_konsisten_dengan_sesi_json():
    raw = hashlib.sha256((SESI / "dataset.npz").read_bytes()).hexdigest()[:32]
    meta = json.loads((SESI / "sesi.json").read_text(encoding="utf-8"))
    assert meta.get("hash_dataset") == raw


def test_hash_sesi_di_manifest_sama_dengan_berkas():
    raw = hashlib.sha256((SESI / "dataset.npz").read_bytes()).hexdigest()[:32]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert (manifest.get("sesi_simulasi") or {}).get("data_hash") == raw
