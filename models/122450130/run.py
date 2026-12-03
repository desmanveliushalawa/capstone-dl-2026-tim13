"""Transformer encoder kecil untuk klasifikasi 8 gestur tangan (Tim 13, jalur trf).

    python models/122450130/run.py --seed 1 [--final]
    python models/122450130/run.py --seed 1 --sumber simulasi
    python models/122450130/run.py --seed 1 --ablation tanpa_posisi
    python models/122450130/run.py --seed 1 --lipat P04 --tanpa-penilai

Masukan  : X [N, 21, 3]  -> 21 titik MediaPipe (x, y, z) menjadi 21 token, tiap token 3 fitur.
Keluaran : logit [N, 8]  -> argmax = label gestur 0..7 (klasifikasi, lihat PROTOKOL.md).

Praproses mengikuti protokol beku: standardisasi per koordinat memakai statistik data
latih saja. Arsitektur mengikuti jalur ``trf`` tim (token CLS + embedding posisi,
pre-norm, 2 lapis, 4 head, d_model=32) agar angka dapat dibandingkan dengan anggota
lain, dengan tambahan yang tidak mengubah input/output:

  * ``--ablation pooling``  : mean pooling token titik menggantikan token CLS;
  * ``--ablation tanpa_posisi`` : tanpa embedding posisi (21 token sebagai himpunan);
Perihal angka: seed 1 pada data simulasi menghasilkan ``0.036145 / 0.020833`` (sama dengan
catatan tim). Pada data primer, hasil pengukuran ulang 3 seed adalah
``0.262626 ± 0.046289`` (akurasi) / ``0.218962 ± 0.042707`` (F1-makro); angka
``0.272727 / 0.277679`` pada catatan lama tidak tereproduksi — lihat ``catatan.md`` §5.1.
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
JALUR = "trf"                                   # cnn | tl | rnn | trf | ae

N_TITIK, N_FITUR, N_KELAS = 21, 3, 8
HP = dict(d_model=32, nhead=4, layers=2, ff=64, dropout=0.1, lr=2e-3, wd=1e-2, epoch=50, batch=32)
AKRONIM = {"cls": "cls", "pooling": "pool", "tanpa_posisi": "nopos"}


def standarisasi(Xtr: np.ndarray, *lain: np.ndarray | None):
    """Standarisasi per koordinat (21x3) dengan statistik data latih saja (praproses protokol)."""
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return [(None if X is None else ((X - mu) / sd).astype(np.float32)) for X in (Xtr, *lain)]


def muat_data(lipat: str | None = None):
    """Ambil X/y lewat protokol beku; ``lipat`` memakai GroupKFold per partisipan."""
    if lipat is None:
        Xtr, ytr, Xva, yva, Xte, yte = data.muat()
        return (np.asarray(Xtr, np.float32), np.asarray(ytr),
                np.asarray(Xva, np.float32), np.asarray(yva),
                None if Xte is None else np.asarray(Xte, np.float32),
                None if yte is None else np.asarray(yte))
    # Lipatan per partisipan (metrik utama PROTOKOL.md): peserta ``lipat`` = uji,
    # peserta berikutnya (siklik) = validasi, sisanya latih. muat_detail() sudah
    # melakukan normalisasi pose + standardisasi memakai statistik latih lipatan ini.
    d = data.muat_detail(lipat=lipat)
    return "detail", d


def latih_dan_prediksi(seed: int, final: bool, ablation: str = "cls", lipat: str | None = None
                       ) -> tuple[np.ndarray, np.ndarray | None]:
    """Kembalikan (pred_val, pred_test|None)."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    muatan = muat_data(lipat)
    if lipat is None:
        Xtr, ytr, Xva, _, Xte, _ = muatan
        Xtr, Xva, Xte = standarisasi(Xtr, Xva, Xte)          # statistik latih saja
    else:
        # muat_detail() sudah menormalisasi pose dan menstandardisasi dengan statistik
        # data latih lipatan ini, jadi tidak perlu standarisasi ulang di sini.
        _, d = muatan
        Xtr, ytr, Xva, Xte = d["X_latih"], d["y_latih"], d["X_validasi"], d["X_uji"]
    assert Xtr.shape[1:] == (N_TITIK, N_FITUR), f"masukan harus [N, 21, 3], dapat {Xtr.shape}"
    Xtr, Xva = torch.from_numpy(np.asarray(Xtr, np.float32)), torch.from_numpy(np.asarray(Xva, np.float32))
    Xte = None if Xte is None else torch.from_numpy(np.asarray(Xte, np.float32))
    ytr = torch.as_tensor(np.asarray(ytr), dtype=torch.long)

    pakai_cls = ablation != "pooling"
    pakai_pos = ablation != "tanpa_posisi"
    n_token = N_TITIK + (1 if pakai_cls else 0)

    class TransformerGestur(nn.Module):
        def __init__(self, d, nhead, layers, ff, dropout):
            """d = d_model, nhead = kepala atensi, ff = dim_feedforward."""
            super().__init__()
            self.embed = nn.Linear(N_FITUR, d)                                # token = satu titik
            self.pakai_pos = pakai_pos
            self.pos = nn.Parameter(torch.zeros(1, n_token, d))               # identitas sendi (+ CLS)
            nn.init.normal_(self.pos, std=0.02)
            if pakai_cls:
                self.cls = nn.Parameter(torch.zeros(1, 1, d))
            lap = nn.TransformerEncoderLayer(d, nhead, ff, dropout, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(lap, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.kepala = nn.Linear(d, N_KELAS)

        def forward(self, x):                                                 # x: [B, 21, 3]
            h = self.embed(x)                                                 # [B, 21, d]
            if pakai_cls:
                h = torch.cat([self.cls.expand(len(x), -1, -1), h], dim=1)    # [B, 22, d]
            if self.pakai_pos:
                h = h + self.pos
            h = self.enc(h)
            z = self.norm(h[:, 0] if pakai_cls else h.mean(dim=1))            # CLS atau mean pooling
            return self.kepala(z)                                             # logit [B, 8]

    m = TransformerGestur(HP["d_model"], HP["nhead"], HP["layers"], HP["ff"], HP["dropout"])
    # AdamW: adaptif per parameter (Transformer peka terhadap skala gradien) + weight decay terpisah
    opt = torch.optim.AdamW(m.parameters(), lr=HP["lr"], weight_decay=HP["wd"])
    langkah = HP["epoch"] * int(np.ceil(len(Xtr) / HP["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=HP["lr"], total_steps=langkah, pct_start=0.1)
    gen = torch.Generator().manual_seed(seed)
    m.train()
    for _ in range(HP["epoch"]):
        urut = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), HP["batch"]):
            b = urut[i:i + HP["batch"]]
            if len(b) < 2:                                                    # BatchNorm tak dipakai,
                continue                                                      # tapi batch 1 tetap dilewati
            opt.zero_grad()
            nn.functional.cross_entropy(m(Xtr[b]), ytr[b]).backward()
            opt.step()
            sched.step()

    m.eval()
    with torch.no_grad():
        logit_val = m(Xva)
        assert logit_val.shape == (len(Xva), N_KELAS), logit_val.shape
        pred_val = logit_val.argmax(1).numpy()
        pred_test = m(Xte).argmax(1).numpy() if final and Xte is not None else None
    print(
        f"[{NIM}|{JALUR}] sumber={data.sumber_aktif()} | varian={ablation}"
        + (f" | lipat={lipat}" if lipat else "") + f" | seed={seed} | "
        f"input_train={tuple(Xtr.shape)} | input_val={tuple(Xva.shape)} | "
        f"output={tuple(logit_val.shape)} | pred_val={pred_val.shape}"
    )
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1, help="random seed (default: 1)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="beberapa seed sekali jalan; hasil tiap seed ditulis ke berkas terpisah")
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--lipat", default=None, help="GroupKFold: partisipan yang menjadi uji, mis. P04")
    ap.add_argument("--ablation", default="cls", choices=["cls", "pooling", "tanpa_posisi"],
                    help="varian ablation; lihat catatan.md")
    ap.add_argument("--sumber", default=None, choices=["simulasi", "aktual"],
                    help="setel PROTOKOL_SUMBER (bawaan: variabel lingkungan / simulasi)")
    ap.add_argument("--tanpa-penilai", action="store_true",
                    help="hanya simpan pred_val; jangan panggil src.common.evaluate")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    if a.sumber:
        os.environ["PROTOKOL_SUMBER"] = a.sumber
    sumber = data.sumber_aktif()
    seeds = a.seeds if a.seeds else [a.seed]
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    akhiran = "" if a.ablation == "cls" else f"_{AKRONIM[a.ablation]}"
    if a.lipat:
        akhiran += f"_lipat{a.lipat}"
    tag = f"{JALUR}_metrics_{'aktual' if sumber == 'aktual' else 'sim'}{akhiran}"

    for seed in seeds:
        t0 = time.time()
        # Untuk lipatan, pred_val berisi prediksi peserta validasi (siklik) dan
        # pred_test berisi prediksi peserta lipat. Tanpa --final, pred_test tidak dibuat.
        pred_val, pred_test = latih_dan_prediksi(seed, a.final or bool(a.lipat), a.ablation, a.lipat)
        durasi = time.time() - t0
        if a.lipat:
            np.save(out / f"pred_test{akhiran}_seed{seed}_{JALUR}.npy", np.asarray(pred_test))
            np.save(out / f"pred_val{akhiran}_seed{seed}_{JALUR}.npy", np.asarray(pred_val))
            _tulis_per_partisipan(a.lipat, akhiran, [seed])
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

    if a.lipat:
        _tulis_per_partisipan(a.lipat, akhiran, seeds)


def _tulis_per_partisipan(lipat: str, akhiran: str, seeds: list[int]) -> None:
    """Catat metrik per partisipan untuk satu lipatannya (metrik utama protokol)."""
    from src.protokol import metrik

    d = data.muat_detail(lipat=lipat)
    y_uji = np.asarray(d["y_uji"])
    y_val = np.asarray(d["y_validasi"])
    baris = []
    for seed in seeds:
        p_test = AKAR / "results" / NIM / f"pred_test{akhiran}_seed{seed}_{JALUR}.npy"
        p_val = AKAR / "results" / NIM / f"pred_val{akhiran}_seed{seed}_{JALUR}.npy"
        if not (p_test.exists() and p_val.exists()):
            continue
        pred_uji = np.load(p_test)
        pred_val = np.load(p_val)
        if len(pred_uji) != len(y_uji) or len(pred_val) != len(y_val):
            raise SystemExit(
                f"{lipat}: panjang prediksi uji {len(pred_uji)} vs label {len(y_uji)}, "
                f"validasi {len(pred_val)} vs {len(y_val)}")
        rinci = metrik.per_peserta(y_uji, pred_uji, d["peserta_uji"])
        baris.append({
            "seed": seed,
            "peserta_lipat": sorted(set(d["peserta_uji"].tolist())),
            "peserta_validasi": sorted(set(d["peserta_validasi"].tolist())),
            "n_uji": int(len(y_uji)),
            "n_validasi": int(len(y_val)),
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
    tujuan = AKAR / "results" / NIM / f"per_partisipan_lipat{lipat}{inti}_{JALUR}.json"
    tujuan.write_text(json.dumps({"lipat": lipat, "ablation": inti.strip("_") or "cls",
                                  "runs": baris}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("per partisipan ->", tujuan.relative_to(AKAR))


if __name__ == "__main__":
    main()
