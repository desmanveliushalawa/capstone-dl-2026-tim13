"""Transformer encoder kecil untuk klasifikasi 8 gestur tangan (Tim 13, jalur trf).

    python models/123450032/run.py --seed 1 [--final]                # konfigurasi resmi -> results/<nim>/metrics.json
    python models/123450032/run.py --seed 1 --pooling mean --tag a1   # percobaan -> results/<nim>/percobaan/ (metrics.json resmi aman)

Masukan  : X [N, 21, 3]  -> 21 titik MediaPipe (x, y, z) sebagai 21 token, tiap token 3 fitur.
Keluaran : logit [N, 8]  -> argmax = label gestur 0..7 (klasifikasi, lihat src/protokol/PROTOKOL.md).

Potongan tangan (citra) belum ada di src.protokol.data.muat() (protokol beku, hanya landmark),
jadi model ini baru memakai token landmark. Potongan citra untuk MobileNet ada di jalur TL.

Sprint 2: bangun_model() dan latih_prediksi() dibuat modular agar ``sweep.py`` memakai model
yang sama persis dengan run.py (ablation pooling CLS/mean, embedding posisi, normalisasi pose,
penyetelan lapis, d_model, dropout, laju belajar).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data, sesi  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM
JALUR = "trf"                                   # cnn | tl | rnn | trf | ae

N_TITIK, N_FITUR, N_KELAS = 21, 3, 8
# Konfigurasi resmi. dim_feedforward = 2 * d_model (64 untuk d_model=32, sama seperti Sprint 1).
HP = dict(d_model=32, nhead=4, layers=2, dropout=0.1, lr=2e-3, wd=1e-2, epoch=50, batch=32,
          pooling="cls", pos=True, norm_pose=False)


def standarisasi(Xtr: np.ndarray, *lain: np.ndarray | None):
    """Standarisasi per koordinat (21x3) dengan statistik data latih saja (praproses protokol)."""
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True) + 1e-6
    return [(None if X is None else ((X - mu) / sd).astype(np.float32)) for X in (Xtr, *lain)]


def siapkan(hp: dict, Xtr: np.ndarray, *lain: np.ndarray | None):
    """Normalisasi pose per sampel (opsional) lalu standarisasi dari data latih saja."""
    arr = [None if X is None else np.asarray(X, np.float32) for X in (Xtr, *lain)]
    if hp["norm_pose"]:
        arr = [None if X is None else sesi.normalkan_pose(X) for X in arr]
    return standarisasi(*arr)


def bangun_model(hp: dict):
    """Transformer encoder atas 21 token titik tangan. Urutan pembuatan parameter dijaga tetap
    agar hasil konfigurasi resmi identik dengan Sprint 1 pada seed yang sama."""
    import torch
    from torch import nn

    class TransformerGestur(nn.Module):
        def __init__(self):
            super().__init__()
            d, pakai_cls = hp["d_model"], hp["pooling"] == "cls"
            n_token = N_TITIK + (1 if pakai_cls else 0)
            self.embed = nn.Linear(N_FITUR, d)                                # token = satu titik
            if hp["pos"]:                                                     # posisi = identitas sendi
                self.pos = nn.Parameter(torch.zeros(1, n_token, d))
                nn.init.normal_(self.pos, std=0.02)
            else:
                self.pos = None
            self.cls = nn.Parameter(torch.zeros(1, 1, d)) if pakai_cls else None
            lap = nn.TransformerEncoderLayer(d, hp["nhead"], 2 * d, hp["dropout"],
                                             batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(lap, hp["layers"], enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
            self.kepala = nn.Linear(d, N_KELAS)

        def forward(self, x):                                                 # x: [B, 21, 3]
            h = self.embed(x)
            if self.cls is not None:
                h = torch.cat([self.cls.expand(len(x), -1, -1), h], dim=1)
            if self.pos is not None:
                h = h + self.pos
            z = self.enc(h)
            z = z[:, 0] if self.cls is not None else z.mean(dim=1)            # CLS atau mean pooling
            return self.kepala(self.norm(z))                                  # logit [B, 8]

    return TransformerGestur()


def latih_prediksi(hp: dict, Xtr: np.ndarray, ytr: np.ndarray, daftar_eval: list, seed: int):
    """Latih dari nol pada (Xtr, ytr) yang SUDAH dipraproses, lalu prediksi tiap larik di daftar_eval.

    Kembalikan (daftar prediksi, bentuk logit eval pertama, jumlah parameter)."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)
    Xt = torch.from_numpy(np.asarray(Xtr, np.float32))
    yt = torch.as_tensor(np.asarray(ytr), dtype=torch.long)

    m = bangun_model(hp)
    # AdamW: adaptif per parameter (Transformer peka terhadap skala gradien) + weight decay terpisah
    opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=hp["wd"])
    langkah = hp["epoch"] * int(np.ceil(len(Xt) / hp["batch"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=langkah, pct_start=0.1)
    gen = torch.Generator().manual_seed(seed)
    m.train()
    for _ in range(hp["epoch"]):
        urut = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), hp["batch"]):
            b = urut[i:i + hp["batch"]]
            opt.zero_grad()
            nn.functional.cross_entropy(m(Xt[b]), yt[b]).backward()
            opt.step()
            sched.step()

    m.eval()
    preds, bentuk = [], None
    with torch.no_grad():
        for Xe in daftar_eval:
            logit = m(torch.from_numpy(np.asarray(Xe, np.float32)))
            assert logit.shape == (len(Xe), N_KELAS), logit.shape
            bentuk = bentuk or tuple(logit.shape)
            preds.append(logit.argmax(1).numpy())
    return preds, bentuk, sum(p.numel() for p in m.parameters())


def latih_dan_prediksi(seed: int, final: bool, hp: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """Kembalikan (pred_val, pred_test|None) pada split resmi protokol (data.muat())."""
    Xtr, ytr, Xva, _, Xte, _ = data.muat()
    assert Xtr.shape[1:] == (N_TITIK, N_FITUR), f"masukan harus [N, 21, 3], dapat {Xtr.shape}"
    Xtr, Xva, Xte = siapkan(hp, Xtr, Xva, Xte)
    evals = [Xva] + ([Xte] if final and Xte is not None else [])
    preds, bentuk, n_param = latih_prediksi(hp, Xtr, ytr, evals, seed)
    print(
        f"[{NIM}|{JALUR}] sumber={data.sumber_aktif()} | "
        f"input_train={tuple(Xtr.shape)} | input_val={tuple(Xva.shape)} | "
        f"output={bentuk} | pred_val={preds[0].shape} | parameter={n_param}"
    )
    return preds[0], (preds[1] if len(preds) > 1 else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    # Percobaan (Sprint 2). Tanpa opsi di bawah, yang jalan adalah konfigurasi resmi HP di atas.
    ap.add_argument("--pooling", choices=["cls", "mean"], default=None)
    ap.add_argument("--tanpa-pos", action="store_true", help="tanpa embedding posisi")
    ap.add_argument("--norm-pose", action="store_true", help="normalisasi pose (sesi.normalkan_pose)")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--d-model", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--epoch", type=int, default=None)
    ap.add_argument("--tag", default=None, help="nama percobaan; hasil masuk results/<nim>/percobaan/")
    a = ap.parse_args()

    hp = dict(HP)
    ubah = {"pooling": a.pooling, "layers": a.layers, "d_model": a.d_model, "dropout": a.dropout,
            "lr": a.lr, "epoch": a.epoch}
    ubah = {k: v for k, v in ubah.items() if v is not None}
    if a.tanpa_pos:
        ubah["pos"] = False
    if a.norm_pose:
        ubah["norm_pose"] = True
    hp.update(ubah)
    percobaan = bool(ubah) or a.tag is not None     # percobaan tidak boleh menimpa metrics.json resmi
    if percobaan and a.final:
        raise SystemExit("--final hanya untuk konfigurasi resmi, bukan percobaan")
    if percobaan:
        print(f"[percobaan] perubahan dari konfigurasi resmi: {ubah or '(tidak ada)'}")

    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final, hp)
    durasi = time.time() - t0
    out = AKAR / "results" / NIM / ("percobaan" if percobaan else "")
    out.mkdir(parents=True, exist_ok=True)
    nama = f"_{a.tag or 'percobaan'}_seed{a.seed}" if percobaan else ""
    np.save(out / f"pred_val{nama}.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / f"pred_val{nama}.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if percobaan:
        perintah += ["--out", str(out / f"metrics{nama}.json")]
    if pred_test is not None:
        np.save(out / f"pred_test{nama}.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / f"pred_test{nama}.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


if __name__ == "__main__":
    main()