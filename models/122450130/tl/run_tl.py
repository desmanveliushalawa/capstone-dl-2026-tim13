"""Runner Transfer Learning (TL) untuk 122450130.

NIM: 122450130 (Bastian Heskia Silaban - Tim 13)
Jalur: tl

Ini adalah salinan runner TL dari ``models/122450125/run.py`` yang tidak diubah.
Satu-satunya perbedaan adalah ``NIM`` dan folder keluaran: hasil ditulis ke
``results/122450130/tl`` supaya artefak CNN di ``results/122450130/metrics.json``
tetap utuh.

Pada sumber `simulasi` (memiliki potongan citra tangan ROI 224x224 di `sprint/sprint-1/sesi_simulasi/roi/`),
model mengekstrak fitur dari backbone pralatih ImageNet **MobileNetV3-Small** (dibekukan) lalu
melatih classifier head pada representasi 576D. Pada sumber `aktual` (hanya menyimpan landmark
21x3 tanpa berkas ROI), model beralih ke `TransferMLPGesture` pada 63 fitur koordinat pose.

    python models/122450130/tl/run_tl.py --seed 1 [--final]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402  (protokol tim yang dibekukan)

NIM = "122450130"
JALUR = "tl"                                   # cnn | tl | rnn | trf | ae
ROI_DIR = AKAR / "sprint" / "sprint-1" / "sesi_simulasi" / "roi"


def _muat_tensor_roi(peserta: np.ndarray, kondisi: np.ndarray):
    """Memuat potongan citra tangan ROI 224x224 dan menormalisasi dengan statistik ImageNet."""
    import torch
    from PIL import Image

    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    imgs = []
    for p, k in zip(peserta, kondisi):
        path = ROI_DIR / str(p) / f"{k}.jpg"
        if not path.exists():
            raise FileNotFoundError(f"Potongan ROI tidak ditemukan: {path}")
        arr = np.asarray(Image.open(path).convert("RGB").resize((224, 224)), dtype=np.float32) / 255.0
        arr = (arr.transpose(2, 0, 1) - mean) / std
        imgs.append(arr)
    return torch.from_numpy(np.stack(imgs, axis=0))


def _ekstrak_mobilenet(backbone, x_img, batch_size: int = 32):
    import torch

    feats = []
    with torch.no_grad():
        for i in range(0, len(x_img), batch_size):
            b = x_img[i:i + batch_size]
            f = backbone.avgpool(backbone.features(b)).flatten(1)
            feats.append(f)
    return torch.cat(feats, dim=0)


def _latih_head_tl(seed: int, X_tr, y_tr, X_va, X_te, in_dim: int, num_classes: int = 8):
    import torch
    import torch.nn as nn

    class TLHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(64, num_classes),
            )

        def forward(self, x):
            return self.net(x)

    model = TLHead()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)

    batch_size = 32
    n_samples = len(X_tr)
    model.train()
    for _ in range(50):
        perm = torch.randperm(n_samples, generator=gen)
        for i in range(0, n_samples, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = criterion(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits_val = model(X_va)
        pred_val = logits_val.argmax(1).numpy()
        pred_test = model(X_te).argmax(1).numpy() if X_te is not None else None
    return pred_val, pred_test, tuple(logits_val.shape)


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Melatih model Transfer Learning pada ROI citra tangan (simulasi) atau landmark (aktual)."""
    import torch
    from torchvision import models

    torch.manual_seed(seed)
    np.random.seed(seed)
    sumber = data.sumber_aktif()

    if sumber == "simulasi" and ROI_DIR.exists():
        d = data.muat_detail()
        X_img_tr = _muat_tensor_roi(d["peserta_latih"], d["kondisi_latih"])
        X_img_va = _muat_tensor_roi(d["peserta_validasi"], d["kondisi_validasi"])
        X_img_te = _muat_tensor_roi(d["peserta_uji"], d["kondisi_uji"]) if final else None

        backbone = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        for p in backbone.parameters():
            p.requires_grad_(False)
        backbone.eval()

        F_tr = _ekstrak_mobilenet(backbone, X_img_tr)
        F_va = _ekstrak_mobilenet(backbone, X_img_va)
        F_te = _ekstrak_mobilenet(backbone, X_img_te) if X_img_te is not None else None
        y_tr = torch.tensor(np.asarray(d["y_latih"]), dtype=torch.long)

        pred_val, pred_test, out_shape = _latih_head_tl(seed, F_tr, y_tr, F_va, F_te, in_dim=F_tr.shape[1])
        print(
            f"[{NIM}|{JALUR}] sumber={sumber} | mode=MobileNetV3-Small(ROI) | "
            f"input_train={tuple(X_img_tr.shape)} | input_val={tuple(X_img_va.shape)} | "
            f"embed={F_tr.shape[1]}D | output={out_shape}"
        )
        return pred_val, pred_test

    Xtr, ytr, Xva, _, Xte, _ = data.muat()
    Xtr_np = np.asarray(Xtr, dtype=np.float32)
    Xva_np = np.asarray(Xva, dtype=np.float32)
    mu = Xtr_np.mean(axis=0, keepdims=True)
    sd = np.where(Xtr_np.std(axis=0, keepdims=True) < 1e-6, 1.0, Xtr_np.std(axis=0, keepdims=True))
    Xtr_np = ((Xtr_np - mu) / sd).reshape(len(Xtr_np), -1)
    Xva_np = ((Xva_np - mu) / sd).reshape(len(Xva_np), -1)
    X_tr = torch.from_numpy(Xtr_np)
    X_va = torch.from_numpy(Xva_np)
    X_te = torch.from_numpy(((np.asarray(Xte, dtype=np.float32) - mu) / sd).reshape(len(Xte), -1)) if final and Xte is not None else None
    y_tr = torch.tensor(np.asarray(ytr), dtype=torch.long)

    pred_val, pred_test, out_shape = _latih_head_tl(seed, X_tr, y_tr, X_va, X_te, in_dim=X_tr.shape[1])
    print(
        f"[{NIM}|{JALUR}] sumber={sumber} | mode=TransferMLP(landmark) | "
        f"input_train={tuple(X_tr.shape)} | input_val={tuple(X_va.shape)} | output={out_shape}"
    )
    return pred_val, pred_test


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()
    t0 = time.time()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
    durasi = time.time() - t0
    out = AKAR / "results" / "122450130" / "tl"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "pred_val.npy", np.asarray(pred_val))
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR, "--seed", str(a.seed),
                "--pred-val", str(out / "pred_val.npy"), "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
                "--out", str(out / "metrics.json")]
    if pred_test is not None:
        np.save(out / "pred_test.npy", np.asarray(pred_test))
        perintah += ["--pred-test", str(out / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR, env=dict(os.environ, PYTHONIOENCODING="utf-8"))


if __name__ == "__main__":
    main()
