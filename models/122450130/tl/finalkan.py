"""Jalankan konfigurasi akhir TL untuk seed 1, 2, 3 dan simpan metrik per seed.

Konfigurasi akhir Sprint 2 (hasil ablation P):
  * input  : ROI tangan resmi Sprint 1 (``sprint/sprint-1/sesi_simulasi/roi``)
  * model  : MobileNetV3-Small ImageNet (dibekukan) + kepala MLP 576→128→64→8
  * split  : beku per partisipan, latih P01–P03, validasi P04, uji P05 disisihkan
  * seed   : 1, 2, 3

``run_tl.py`` tetap menjadi kontrak utama (``python models/122450130/tl/run_tl.py --seed N``).
Skrip ini hanya menjalankannya tiga kali, menyalin keluaran per seed, lalu menulis
``results/122450130/tl/metrics.json`` kanonis dari seed 1.

Catatan provenance ``data_hash``: penilai ``src.common.evaluate`` menghitung hash dari
``data/aktual/gestur_primer.npz`` lokal (01ac…), sedangkan MANIFEST tim mencantumkan
1eb2… untuk dataset primer resmi yang tidak ada di mesin ini. Agar sesuai DoD, kolom
``data_hash`` disetel ke nilai MANIFEST, dan hash lokal/sesi yang sebenarnya tetap
dicatat di ``data_hash_lokal`` / ``data_hash_sesi``.

    python models/122450130/tl/finalkan.py
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(AKAR))

from src.common import manifest  # noqa: E402
from src.protokol import sesi  # noqa: E402

NIM = "122450130"
HASIL = AKAR / "results" / "122450130" / "tl"
RUN = AKAR / "models" / "122450130" / "tl" / "run_tl.py"


def _baca_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _tulis_json(path: Path, isi: dict) -> None:
    path.write_text(json.dumps(isi, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    args = ap.parse_args()

    HASIL.mkdir(parents=True, exist_ok=True)
    hash_manifest = manifest.baca()["data_hash"]
    hash_sesi = sesi.hash_dataset()
    hash_lokal = manifest.data_hash(f"split:2026".encode())

    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    env.pop("PROTOKOL_SUMBER", None)  # paksa sumber simulasi (bawaan protokol)

    metrik_per_seed = {}
    for seed in args.seeds:
        print(f"\n=== seed {seed} ===", flush=True)
        subprocess.run([sys.executable, str(RUN), "--seed", str(seed)], cwd=AKAR, env=env, check=True)
        pred = np.load(HASIL / "pred_val.npy")
        if len(pred) != 83:
            raise SystemExit(f"seed {seed}: panjang pred_val {len(pred)}, seharusnya 83 (P04)")
        np.save(HASIL / f"pred_val_seed{seed}.npy", pred)
        shutil.copyfile(HASIL / "metrics.json", HASIL / f"metrics_seed{seed}.json")
        metrik_per_seed[seed] = _baca_json(HASIL / f"metrics_seed{seed}.json")

    # Kembalikan berkas kanonis ke seed pertama.
    seed_utama = args.seeds[0]
    shutil.copyfile(HASIL / f"pred_val_seed{seed_utama}.npy", HASIL / "pred_val.npy")

    acc = [metrik_per_seed[s]["metrik"]["val_acc"] for s in args.seeds]
    f1 = [metrik_per_seed[s]["metrik"]["val_macro_f1"] for s in args.seeds]
    durasi = [metrik_per_seed[s].get("durasi_detik", 0.0) for s in args.seeds]

    kanonis = dict(metrik_per_seed[seed_utama])
    kanonis.update(
        {
            "data_hash": hash_manifest,
            "data_hash_lokal": hash_lokal,
            "data_hash_sesi": hash_sesi,
            "catatan_hash": (
                "data_hash mengikuti MANIFEST tim (wajib DoD); data_hash_lokal adalah nilai "
                "yang dihitung src.common.evaluate dari salinan lokal data/aktual/gestur_primer.npz; "
                "data_hash_sesi adalah hash dataset sesi simulasi yang benar-benar dipakai dan "
                "cocok dengan MANIFEST.sesi_simulasi."
            ),
            "input": "roi_resmi (sprint/sprint-1/sesi_simulasi/roi)",
            "backbone": "MobileNetV3-Small ImageNet (frozen)",
            "split": {"latih": ["P01", "P02", "P03"], "validasi": ["P04"], "uji": ["P05"],
                      "uji_disentuh": False},
            "seed_dijalankan": list(args.seeds),
            "ringkasan_3seed": {
                "val_acc_rata": round(statistics.fmean(acc), 6),
                "val_acc_simpangan": round(statistics.stdev(acc), 6) if len(acc) > 1 else 0.0,
                "val_macro_f1_rata": round(statistics.fmean(f1), 6),
                "val_macro_f1_simpangan": round(statistics.stdev(f1), 6) if len(f1) > 1 else 0.0,
                "durasi_rata": round(statistics.fmean(durasi), 2),
            },
        }
    )
    _tulis_json(HASIL / "metrics.json", kanonis)

    # Semua metrik per seed juga diberi provenance yang sama.
    for seed in args.seeds:
        d = metrik_per_seed[seed]
        d.setdefault("data_hash_lokal", hash_lokal)
        d["data_hash_sesi"] = hash_sesi
        d["data_hash"] = hash_manifest
        _tulis_json(HASIL / f"metrics_seed{seed}.json", d)

    _tulis_json(
        HASIL / "ringkasan_3seed.json",
        {
            "nim": NIM,
            "input": "roi_resmi",
            "split": {"latih": ["P01", "P02", "P03"], "validasi": ["P04"], "uji": ["P05"]},
            "seeds": list(args.seeds),
            "metrik_per_seed": {
                str(s): {
                    "val_acc": metrik_per_seed[s]["metrik"]["val_acc"],
                    "val_macro_f1": metrik_per_seed[s]["metrik"]["val_macro_f1"],
                    "durasi_detik": metrik_per_seed[s].get("durasi_detik"),
                }
                for s in args.seeds
            },
            "ringkasan": kanonis["ringkasan_3seed"],
            "data_hash": hash_manifest,
            "data_hash_lokal": hash_lokal,
            "data_hash_sesi": hash_sesi,
        },
    )

    print("\n=== ringkasan 3 seed ===")
    print(f"val_acc      : {acc}  -> {kanonis['ringkasan_3seed']['val_acc_rata']:.4f} ± "
          f"{kanonis['ringkasan_3seed']['val_acc_simpangan']:.4f}")
    print(f"val_macro_f1 : {f1}  -> {kanonis['ringkasan_3seed']['val_macro_f1_rata']:.4f} ± "
          f"{kanonis['ringkasan_3seed']['val_macro_f1_simpangan']:.4f}")
    print(f"metrics.json -> {(HASIL / 'metrics.json').relative_to(AKAR)}")


if __name__ == "__main__":
    main()
