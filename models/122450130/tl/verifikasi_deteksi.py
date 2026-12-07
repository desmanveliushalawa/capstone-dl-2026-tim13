"""Verifikasi ulang rasio deteksi tangan MediaPipe pada cache Sprint 1.

Cache ``landmark_mentah.npz`` dibuat 26 Nov 2026 dan tidak menyimpan versi
MediaPipe. Skrip ini menjalankan ulang deteksi pada frame yang sama dengan
MediaPipe yang terpasang sekarang, lalu membandingkan jumlah frame bertangan
dengan cache. Dataset tidak diubah.

    python models/122450130/tl/verifikasi_deteksi.py
"""
from __future__ import annotations

import argparse
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(AKAR / "models" / "122450130"))

from pemotong import deteksi, rekaman  # noqa: E402

SESI = AKAR / "sprint" / "sprint-1" / "sesi_simulasi"
CACHE = SESI / "landmark_mentah.npz"
TAR = AKAR / "data" / "tim13_web-20261118-123656-9367.tar"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maks", type=int, default=0, help="batasi jumlah frame (0 = semua)")
    args = ap.parse_args()

    z = np.load(CACHE, allow_pickle=False)
    nama = z["nama"].astype(str)
    t = np.asarray(z["t_host"], np.float64)
    valid_cache = np.asarray(z["valid"], bool)
    n = len(nama) if args.maks <= 0 else min(args.maks, len(nama))

    import mediapipe as mp

    print(f"MediaPipe {mp.__version__}; memeriksa {n}/{len(nama)} frame ...", flush=True)
    hit = 0
    mulai = time.time()
    t_acuan = float(t[0])
    with tarfile.open(TAR) as tf, deteksi.DetektorTangan(conf=0.1, num_hands=1, mode="VIDEO") as det:
        for i in range(n):
            img = rekaman.baca_citra(tf, nama[i])
            lm, _, _, _ = det.deteksi(img, int(round((float(t[i]) - t_acuan) * 1000)))
            if lm is not None:
                hit += 1
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{n} deteksi={hit} ({time.time() - mulai:.1f}s)", flush=True)

    print(
        f"cache={int(valid_cache[:n].sum())}/{n} | ulang={hit}/{n} | "
        f"sama={hit == int(valid_cache[:n].sum())} | {time.time() - mulai:.1f}s"
    )


if __name__ == "__main__":
    main()
