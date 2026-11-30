"""1D-CNN untuk klasifikasi 8 gestur tangan (Tim 13, jalur ``cnn``).

Melatih pada **data primer meja 18 Nov** ``data/aktual/gestur_primer.npz`` (sesuai
``data/MANIFEST.json``, ``data_hash = 1eb2c0788c58a99821d9b44aea1f7c48``) dan dapat
juga dijalankan pada sesi simulasi.

    python models/122450130/run_cnn.py                        # data primer, seed 1
    python models/122450130/run_cnn.py --sumber aktual --seeds 1 2 3
    python models/122450130/run_cnn.py --sumber simulasi
    python models/122450130/run_cnn.py --ablation tanpa_bn

Masukan  : X [N, 21, 3] -> di-*permute* menjadi [N, 3, 21] (channel-first).
Keluaran : logit [N, 8] -> argmax = label gestur 0..7.

Arsitektur (sama dengan konfigurasi Sprint 1 tim):
``Conv1d(3->16, k=3)`` -> ``BatchNorm1d`` -> ReLU -> ``MaxPool1d(2)`` ->
``Conv1d(16->32, k=3)`` -> ``BatchNorm1d`` -> ReLU -> ``AdaptiveAvgPool1d(1)`` ->
Flatten -> ``Dropout(0.2)`` -> ``Linear(32->8)``.

Praproses protokol: standardisasi per koordinat memakai statistik data latih saja.
Data uji (bila ada, mis. ``P05`` pada split beku simulasi) hanya dipakai dengan
``--final`` di sprint terakhir.

Catatan angka (``catatan_cnn.md``): seed 1 pada data primer menghasilkan
``0.363636 / 0.299523`` — pasangan yang tercatat di ``reports/hasil_komparasi.md``
dan di MANIFEST-based catatan tim.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "cnn"                                   # cnn | tl | rnn | trf | ae

N_TITIK, N_FITUR, N_KELAS = 21, 3, 8
HP = dict(kanal=(16, 32), dropout=0.2, lr=3e-3, wd=1e-4, epoch=50, batch=32)
AKRONIM = {"dasar": "dasar", "tanpa_bn": "nobn", "tanpa_dropout": "nodrop"}


def standarisasi(Xtr: np.ndarray, *lain: np.ndarray | None):
    """Standardisasi per koordinat (21x3) dengan statistik data latih saja (praproses protokol)."""
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return [(None if X is None else ((X - mu) / sd).astype(np.float32)) for X in (Xtr, *lain)]


def muat_data(lipat: str | None = None):
    """Ambil X/y lewat protokol beku.

    ``lipat=None`` memakai ``data.muat()`` (sumber = ``PROTOKOL_SUMBER``: ``aktual`` atau
    ``simulasi``). ``lipat=Pxx`` memakai GroupKFold per partisipan pada sesi simulasi;
    ``data.muat_detail`` sudah menormalisasi pose + standardisasi dari data latih lipatan.
    """
    if lipat is None:
        Xtr, ytr, Xva, yva, Xte, yte = data.muat()
        Xtr, Xva, Xte = standarisasi(np.asarray(Xtr, np.float32), np.asarray(Xva, np.float32),
                                     None if Xte is None else np.asarray(Xte, np.float32))
        return {"latih": (Xtr, np.asarray(ytr)),
                "validasi": (Xva, np.asarray(yva)),
                "uji": (None, None) if Xte is None else (Xte, np.asarray(yte))}
    d = data.muat_detail(lipat=lipat)
    return {"latih": (np.asarray(d["X_latih"], np.float32), np.asarray(d["y_latih"])),
            "validasi": (np.asarray(d["X_validasi"], np.float32), np.asarray(d["y_validasi"])),
            "uji": (np.asarray(d["X_uji"], np.float32), np.asarray(d["y_uji"]))}


def latih_dan_prediksi(seed: int, final: bool, ablation: str = "dasar", lipat: str | None = None
                       ) -> tuple[np.ndarray, np.ndarray | None]:
    """Kembalikan (pred_val, pred_test|None)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    m = muat_data(lipat)
    Xtr, ytr = m["latih"]
    Xva, _ = m["validasi"]
    Xte, _ = m["uji"]
    assert Xtr.shape[1:] == (N_TITIK, N_FITUR), f"masukan harus [N, 21, 3], dapat {Xtr.shape}"

    def ke_tensor(arr):                                   # [N, 21, 3] -> [N, 3, 21]
        return None if arr is None else torch.from_numpy(arr).permute(0, 2, 1)

    X_train, X_val = ke_tensor(Xtr), ke_tensor(Xva)
    X_test = ke_tensor(Xte) if (final and Xte is not None) else None
    y_train = torch.as_tensor(ytr, dtype=torch.long)
    pakai_bn = ablation != "tanpa_bn"
    dropout = 0.0 if ablation == "tanpa_dropout" else HP["dropout"]
    c1, c2 = HP["kanal"]

    class CNN1DGestur(nn.Module):
        """Dua blok konvolusi 1D menyapu 21 titik landmark (setelah permute channel-first)."""

        def __init__(self):
            super().__init__()
            blok = [nn.Conv1d(N_FITUR, c1, kernel_size=3, padding=1)]
            if pakai_bn:
                blok.append(nn.BatchNorm1d(c1))
            blok += [nn.ReLU(), nn.MaxPool1d(kernel_size=2),
                     nn.Conv1d(c1, c2, kernel_size=3, padding=1)]
            if pakai_bn:
                blok.append(nn.BatchNorm1d(c2))
            blok += [nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten()]
            self.net = nn.Sequential(*blok)
            self.drop = nn.Dropout(dropout)
            self.kepala = nn.Linear(c2, N_KELAS)

        def forward(self, x):                                              # x: [B, 3, 21]
            return self.kepala(self.drop(self.net(x)))                     # logit [B, 8]

    model = CNN1DGestur()
    # Adam: adaptif terhadap gradien lapisan konvolusi pada dataset kecil; L2 lewat weight_decay.
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(HP["epoch"]):
        urut = torch.randperm(len(X_train), generator=gen)
        for i in range(0, len(X_train), HP["batch"]):
            b = urut[i:i + HP["batch"]]
            if len(b) < 2:                        # BatchNorm butuh >1 sampel per batch
                continue
            opt.zero_grad()
            nn.functional.cross_entropy(model(X_train[b]), y_train[b]).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logit_val = model(X_val)
        assert logit_val.shape == (len(X_val), N_KELAS), logit_val.shape
        pred_val = logit_val.argmax(1).numpy()
        pred_test = model(X_test).argmax(1).numpy() if X_test is not None else None
    print(
        f"[{NIM}|{JALUR}] sumber={data.sumber_aktif()} | varian={ablation}"
        + (f" | lipat={lipat}" if lipat else "") + f" | seed={seed} | "
        f"input_train={tuple(X_train.shape)} | input_val={tuple(X_val.shape)} | "
        f"output={tuple(logit_val.shape)} | pred_val={pred_val.shape}"
    )
    return pred_val, pred_test


def _tulis_per_partisipan(lipat: str, akhiran: str, seeds: list[int]) -> None:
    """Catat F1-makro per partisipan untuk satu lipatan (metrik utama PROTOKOL.md)."""
    from src.protokol import metrik

    d = data.muat_detail(lipat=lipat)
    y_uji, y_val = np.asarray(d["y_uji"]), np.asarray(d["y_validasi"])
    baris = []
    for seed in seeds:
        p_test = AKAR / "results" / NIM / f"pred_test{akhiran}_seed{seed}_{JALUR}.npy"
        p_val = AKAR / "results" / NIM / f"pred_val{akhiran}_seed{seed}_{JALUR}.npy"
        if not (p_test.exists() and p_val.exists()):
            continue
        pred_uji, pred_val = np.load(p_test), np.load(p_val)
        if len(pred_uji) != len(y_uji) or len(pred_val) != len(y_val):
            raise SystemExit(f"{lipat}: panjang prediksi tidak cocok dengan label lipatan")
        rinci = metrik.per_peserta(y_uji, pred_uji, d["peserta_uji"])
        baris.append({
            "seed": seed,
            "peserta_lipat": sorted(set(d["peserta_uji"].tolist())),
            "peserta_validasi": sorted(set(d["peserta_validasi"].tolist())),
            "n_uji": int(len(y_uji)), "n_validasi": int(len(y_val)),
            "f1_makro": metrik.f1_makro(y_uji, pred_uji),
            "akurasi": metrik.akurasi(y_uji, pred_uji),
            "f1_makro_validasi": metrik.f1_makro(y_val, pred_val),
            "per_peserta": rinci,
            "ringkas": metrik.ringkas(rinci),
            "matriks_konfusi": metrik.matriks_konfusi(y_uji, pred_uji, list(range(N_KELAS))).tolist(),
        })
    if not baris:
        return
    inti = akhiran.replace(f"_lipat{lipat}", "")
    tujuan = AKAR / "results" / NIM / f"per_partisipan_lipat{lipat}{inti}{'_' + JALUR}.json"
    tujuan.write_text(json.dumps({"lipat": lipat, "ablation": inti.strip("_") or "dasar",
                                  "runs": baris}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("per partisipan ->", tujuan.relative_to(AKAR))


def _tag(sumber: str, akhiran: str) -> str:
    """Awalan berkas hasil yang khas per jalur model + sumber data."""
    return f"{JALUR}_metrics_{'aktual' if sumber == 'aktual' else 'sim'}{akhiran}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="beberapa seed sekali jalan; metrik tiap seed ditulis ke berkas terpisah")
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--lipat", default=None, help="GroupKFold simulasi: partisipan yang menjadi uji, mis. P04")
    ap.add_argument("--ablation", default="dasar", choices=["dasar", "tanpa_bn", "tanpa_dropout"],
                    help="varian ablation; lihat catatan_cnn.md")
    ap.add_argument("--sumber", default=None, choices=["simulasi", "aktual"],
                    help="setel PROTOKOL_SUMBER; bawaan berkas ini: aktual (data primer meja 18 Nov)")
    ap.add_argument("--tanpa-penilai", action="store_true",
                    help="hanya simpan pred_val; jangan panggil src.common.evaluate")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    # Berkas ini dilatih untuk data primer meja; simulasi tetap bisa lewat --sumber simulasi.
    os.environ["PROTOKOL_SUMBER"] = a.sumber or os.environ.get("PROTOKOL_SUMBER") or "aktual"
    sumber = data.sumber_aktif()
    seeds = a.seeds if a.seeds else [a.seed]
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    akhiran = "" if a.ablation == "dasar" else f"_{AKRONIM[a.ablation]}"
    if a.lipat:
        akhiran += f"_lipat{a.lipat}"
    tag = _tag(sumber, akhiran)

    for seed in seeds:
        t0 = time.time()
        # Pada lipatan: pred_val = peserta validasi (siklik), pred_test = peserta lipat.
        pred_val, pred_test = latih_dan_prediksi(seed, a.final or bool(a.lipat), a.ablation, a.lipat)
        durasi = time.time() - t0
        if a.lipat:
            np.save(out / f"pred_test{akhiran}_seed{seed}_{JALUR}.npy", np.asarray(pred_test))
            np.save(out / f"pred_val{akhiran}_seed{seed}_{JALUR}.npy", np.asarray(pred_val))
            _tulis_per_partisipan(a.lipat, akhiran, seeds)
            print(f"  lipat {a.lipat}: pred_test -> {out.name}/pred_test{akhiran}_seed{seed}_{JALUR}.npy "
                  f"({durasi:.1f} s)")
            continue

        pv = out / f"pred_val_{tag}_seed{seed}.npy"
        np.save(pv, np.asarray(pred_val))
        if a.tanpa_penilai:
            print(f"  pred_val -> {pv.relative_to(AKAR)}")
            continue
        tujuan = out / f"{tag}_seed{seed}.json"
        perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR,
                    "--seed", str(seed), "--pred-val", str(pv), "--durasi", f"{durasi:.1f}",
                    "--perangkat", a.perangkat, "--out", str(tujuan)]
        if pred_test is not None:
            pt = out / f"pred_test_{tag}_seed{seed}.npy"
            np.save(pt, np.asarray(pred_test))
            perintah += ["--pred-test", str(pt)]
        subprocess.run(perintah, check=True, cwd=AKAR, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        # Salinan kanonik skema Workbench: hanya untuk konfigurasi tugas (data primer, dasar, seed 1).
        if sumber == "aktual" and a.ablation == "dasar" and not a.lipat and seed == 1 and len(seeds) == 1:
            (out / "metrics.json").write_text(tujuan.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"  metrics.json (kanonik) <- {tujuan.name}")


if __name__ == "__main__":
    main()
