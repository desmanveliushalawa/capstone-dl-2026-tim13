"""Model RNN (BiGRU / BiLSTM) untuk Klasifikasi 8 Gestur Tangan Meja 5V — Sprint 2.
NIM: 123450021 (Khoirul Muttoharoh - Tim 13)
Jalur: rnn

Penyempurnaan Sprint 2 dari temuan Sprint 1:
  1. Fitur topologi anatomis 10-dimensi per sendi berdasarkan pohon rangka MediaPipe
     (koordinat, vektor tulang ke sendi induk, vektor & jarak ke pergelangan tangan),
     mengatasi diskontinuitas lompatan indeks antar-ujung jari (4->5, 8->9, dst.).
  2. Arsitektur lebih ringan: 1-Layer BiGRU (hidden=16, ~3,3k parameter vs ~29k di Sprint 1)
     + LayerNorm + Attention Pooling + Dropout(0.3) untuk menekan overfitting pada N kecil.
  3. Pelatihan AdamW (lr=3e-3, wd=1e-2) + Label Smoothing (0.05) + Jitter Pose (sigma=0.05).

Penggunaan:
    python models/123450021/run.py --seed 1
    python models/123450021/run.py --seeds 1 2 3
    python models/123450021/run.py --seeds 1 2 3 --lipat P04
    python models/123450021/run.py --seed 1 --ablation sprint1_bilstm
"""
from __future__ import annotations

import torch
import torch.nn as nn

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

torch.set_num_threads(1)

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data, metrik, sesi  # noqa: E402  (protokol tim yang dibekukan)

NIM = Path(__file__).resolve().parent.name     # nama folder = NIM (123450021)
JALUR = "rnn"                                   # cnn | tl | rnn | trf | ae
N_TITIK, N_FITUR, N_KELAS = 21, 3, 8
LABEL = list(range(N_KELAS))

# Pohon induk anatomis 21 landmark MediaPipe Hands:
# 0=wrist, 1-4=jempol, 5-8=telunjuk, 9-12=tengah, 13-16=manis, 17-20=kelingking
MP_PARENT = [0, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]

AKRONIM_ABLATION = {
    "akhir": "akhir",
    "sprint1_bilstm": "s1_bilstm",
    "tanpa_tulang": "no_bone",
    "mean_pool": "mean",
}


def tambah_fitur_tulang(X: np.ndarray) -> np.ndarray:
    """Konstruksi 10 fitur per titik sendi [N, 21, 10]:
    [x, y, z, bone_dx, bone_dy, bone_dz, wrist_dx, wrist_dy, wrist_dz, dist_wrist].
    """
    X = np.asarray(X, dtype=np.float32)
    bone = X - X[:, MP_PARENT, :]
    wrist = X - X[:, 0:1, :]
    dist = np.linalg.norm(wrist, axis=-1, keepdims=True)
    return np.concatenate([X, bone, wrist, dist], axis=-1).astype(np.float32)


def standarisasi_fitur(Xtr: np.ndarray, *lain: np.ndarray | None) -> list[np.ndarray | None]:
    """Standarisasi per-titik per-kanal memakai mean/std data latih saja."""
    mu = Xtr.mean(axis=0, keepdims=True)
    sd = Xtr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return [(None if X is None else ((X - mu) / sd).astype(np.float32)) for X in (Xtr, *lain)]


class RNNKonfigurasi(nn.Module):
    """Model sekuensial BiGRU / BiLSTM atas urutan 21 landmark tangan."""

    def __init__(self, in_dim: int, ablation: str = "akhir"):
        super().__init__()
        self.ablation = ablation
        if ablation == "sprint1_bilstm":
            self.norm_in = nn.Identity()
            self.rnn = nn.LSTM(
                input_size=in_dim,
                hidden_size=32,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.2,
            )
            self.attn = None
            self.drop = nn.Dropout(0.2)
            self.fc = nn.Linear(64, N_KELAS)
        else:
            hidden = 16
            self.norm_in = nn.LayerNorm(in_dim)
            self.rnn = nn.GRU(
                input_size=in_dim,
                hidden_size=hidden,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.attn = None if ablation == "mean_pool" else nn.Linear(hidden * 2, 1)
            self.drop = nn.Dropout(0.3)
            self.fc = nn.Linear(hidden * 2, N_KELAS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm_in(x)
        out, _ = self.rnn(x)
        if self.attn is not None:
            w = torch.softmax(self.attn(out), dim=1)
            feat = (out * w).sum(dim=1)
        else:
            feat = out.mean(dim=1)
        return self.fc(self.drop(feat))


def _siapkan_data(sumber: str, lipat: str | None) -> dict:
    """Muat split latih/validasi/(uji) sesuai protokol beku; P05 tetap disisihkan bila bukan final."""
    if lipat is not None:
        if sumber != "simulasi":
            raise ValueError("--lipat GroupKFold hanya berlaku untuk sumber 'simulasi'.")
        data_raw, meta = sesi.muat_mentah()
        semua = sesi.daftar_peserta(data_raw)
        uji_akhir = (meta.get("split_beku") or {}).get("uji", [semua[-1]])[0]
        cv = [p for p in semua if p != uji_akhir]
        if lipat not in cv:
            raise ValueError(f"Peserta {lipat!r} bukan peserta CV {cv} (uji akhir {uji_akhir} disisihkan).")
        idx_u = cv.index(lipat)
        p_val = cv[(idx_u + 1) % len(cv)]
        p_latih = [p for p in cv if p not in (lipat, p_val)]
        d = sesi.muat_detail(latih=p_latih, validasi=[p_val], uji=[lipat])
        return {
            "Xtr_pose": d["X_pose_latih"],
            "Xtr_z": d["X_latih"],
            "ytr": d["y_latih"],
            "Xva_pose": d["X_pose_validasi"],
            "Xva_z": d["X_validasi"],
            "yva": d["y_validasi"],
            "Xte_pose": d["X_pose_uji"],
            "Xte_z": d["X_uji"],
            "yte": d["y_uji"],
            "peserta_uji": d["peserta_uji"],
            "peserta_validasi": d["peserta_validasi"],
        }

    if sumber == "simulasi":
        d = sesi.muat_detail()
        return {
            "Xtr_pose": d["X_pose_latih"],
            "Xtr_z": d["X_latih"],
            "ytr": d["y_latih"],
            "Xva_pose": d["X_pose_validasi"],
            "Xva_z": d["X_validasi"],
            "yva": d["y_validasi"],
            "Xte_pose": d["X_pose_uji"],
            "Xte_z": d["X_uji"],
            "yte": d["y_uji"],
            "peserta_uji": d["peserta_uji"],
            "peserta_validasi": d["peserta_validasi"],
        }

    # Sumber aktual: data.muat() mengembalikan koordinat mentah; normalisasi pose dihitung bersih per sampel
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    Xtr_pose = sesi.normalkan_pose(np.asarray(Xtr, np.float32))
    Xva_pose = sesi.normalkan_pose(np.asarray(Xva, np.float32))
    Xte_pose = None if Xte is None else sesi.normalkan_pose(np.asarray(Xte, np.float32))
    Xtr_z, Xva_z, Xte_z = standarisasi_fitur(Xtr_pose, Xva_pose, Xte_pose)
    return {
        "Xtr_pose": Xtr_pose,
        "Xtr_z": Xtr_z,
        "ytr": np.asarray(ytr, np.int64),
        "Xva_pose": Xva_pose,
        "Xva_z": Xva_z,
        "yva": np.asarray(yva, np.int64),
        "Xte_pose": Xte_pose,
        "Xte_z": Xte_z,
        "yte": yte,
        "peserta_uji": None,
        "peserta_validasi": None,
    }


def latih_dan_prediksi(
    seed: int,
    final: bool,
    ablation: str = "akhir",
    lipat: str | None = None,
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Melatih konfigurasi RNN terpilih dan mengembalikan (pred_val, pred_test|None, bundle_data)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    sumber = data.sumber_aktif()
    d = _siapkan_data(sumber, lipat)

    if ablation in ("sprint1_bilstm", "tanpa_tulang"):
        Xtr_np = d["Xtr_z"] if ablation == "sprint1_bilstm" else d["Xtr_pose"]
        Xva_np = d["Xva_z"] if ablation == "sprint1_bilstm" else d["Xva_pose"]
        Xte_np = d["Xte_z"] if ablation == "sprint1_bilstm" else d["Xte_pose"]
        if ablation == "tanpa_tulang":
            Xtr_np, Xva_np, Xte_np = standarisasi_fitur(Xtr_np, Xva_np, Xte_np)
    else:
        Xtr_f = tambah_fitur_tulang(d["Xtr_pose"])
        Xva_f = tambah_fitur_tulang(d["Xva_pose"])
        Xte_f = None if d["Xte_pose"] is None else tambah_fitur_tulang(d["Xte_pose"])
        Xtr_np, Xva_np, Xte_np = standarisasi_fitur(Xtr_f, Xva_f, Xte_f)

    X_train = torch.tensor(Xtr_np, dtype=torch.float32)
    y_train = torch.tensor(d["ytr"], dtype=torch.long)
    X_val = torch.tensor(Xva_np, dtype=torch.float32)
    evaluasi_uji = (lipat is not None) or final
    X_test = torch.tensor(Xte_np, dtype=torch.float32) if (evaluasi_uji and Xte_np is not None) else None

    model = RNNKonfigurasi(in_dim=X_train.shape[-1], ablation=ablation)

    if ablation == "sprint1_bilstm":
        opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        epochs, jitter = 50, 0.0
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        epochs, jitter = 60, 0.05

    batch_size = 32
    gen = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X_train), generator=gen)
        for i in range(0, len(X_train), batch_size):
            idx = perm[i : i + batch_size]
            bx, by = X_train[idx], y_train[idx]
            if jitter > 0.0:
                bx = bx + torch.randn_like(bx) * jitter
            opt.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits_val = model(X_val)
        pred_val = logits_val.argmax(dim=1).numpy()
        pred_test = model(X_test).argmax(dim=1).numpy() if X_test is not None else None

    print(
        f"[{NIM}|{JALUR}|{ablation}] sumber={sumber} | input_train={tuple(X_train.shape)} | "
        f"input_val={tuple(X_val.shape)} | output={tuple(logits_val.shape)} | pred_val={pred_val.shape}"
    )
    return pred_val, pred_test, d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="beberapa seed berurutan (mis. 1 2 3)")
    ap.add_argument("--final", action="store_true", help="sprint terakhir saja; jangan dipakai di Sprint 2")
    ap.add_argument("--ablation", default="akhir", choices=list(AKRONIM_ABLATION.keys()))
    ap.add_argument("--lipat", default=None, help="GroupKFold simulasi: P01..P04 (P05 tetap disisihkan)")
    ap.add_argument("--sumber", default=None, choices=["simulasi", "aktual"])
    ap.add_argument("--tanpa-penilai", action="store_true")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    if a.sumber:
        os.environ["PROTOKOL_SUMBER"] = a.sumber
    sumber = data.sumber_aktif()
    seeds = a.seeds if a.seeds else [a.seed]
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    tag_abl = AKRONIM_ABLATION[a.ablation]

    berkas_aktual = AKAR / "data" / "aktual" / "gestur_primer.npz"

    if a.lipat:
        runs = []
        for s in seeds:
            t0 = time.time()
            pred_val, pred_test, d = latih_dan_prediksi(s, final=False, ablation=a.ablation, lipat=a.lipat)
            durasi = time.time() - t0
            pv = out / f"pred_val_{tag_abl}_lipat{a.lipat}_seed{s}_{JALUR}.npy"
            pt = out / f"pred_test_{tag_abl}_lipat{a.lipat}_seed{s}_{JALUR}.npy"
            np.save(pv, np.asarray(pred_val))
            np.save(pt, np.asarray(pred_test))
            yte = np.asarray(d["yte"])
            yva = np.asarray(d["yva"])
            rinci = metrik.per_peserta(yte, pred_test, d["peserta_uji"], LABEL)
            runs.append({
                "seed": s,
                "peserta_lipat": a.lipat,
                "n_uji": int(len(yte)),
                "akurasi": round(metrik.akurasi(yte, pred_test), 6),
                "f1_makro": round(metrik.f1_makro(yte, pred_test, LABEL), 6),
                "akurasi_val_siklik": round(metrik.akurasi(yva, pred_val), 6),
                "f1_makro_val_siklik": round(metrik.f1_makro(yva, pred_val, LABEL), 6),
                "durasi_detik": round(durasi, 2),
                "per_peserta": rinci,
                "matriks_konfusi": metrik.matriks_konfusi(yte, pred_test, LABEL).tolist(),
            })
        tujuan = out / f"per_partisipan_lipat{a.lipat}_{tag_abl}_{JALUR}.json"
        tujuan.write_text(
            json.dumps({"lipat": a.lipat, "ablation": a.ablation, "data_hash": sesi.hash_dataset(), "runs": runs},
                       indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"lipat {a.lipat} -> {tujuan.relative_to(AKAR)}")
        return

    for s in seeds:
        t0 = time.time()
        pred_val, pred_test, d = latih_dan_prediksi(s, final=a.final, ablation=a.ablation, lipat=None)
        durasi = time.time() - t0

        if sumber == "aktual" and berkas_aktual.exists():
            np.save(out / "pred_val.npy", np.asarray(pred_val))
            if not a.tanpa_penilai:
                perintah = [
                    sys.executable, "-m", "src.common.evaluate",
                    "--nim", NIM, "--model", JALUR, "--seed", str(s),
                    "--pred-val", str(out / "pred_val.npy"),
                    "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat,
                ]
                if pred_test is not None:
                    np.save(out / "pred_test.npy", np.asarray(pred_test))
                    perintah += ["--pred-test", str(out / "pred_test.npy")]
                subprocess.run(perintah, check=True, cwd=AKAR, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        else:
            # Data aktual tidak ada di ruang kerja / mode simulasi aktif: tulis artefak sesi simulasi terpisah
            # agar results/<nim>/metrics.json kanonik tetap sesuai MANIFEST.json.
            yva = np.asarray(d["yva"])
            pv = out / f"pred_val_sim_{tag_abl}_seed{s}.npy"
            np.save(pv, np.asarray(pred_val))
            acc = round(metrik.akurasi(yva, pred_val), 6)
            f1 = round(metrik.f1_makro(yva, pred_val, LABEL), 6)
            hasil_sim = {
                "metrik": {"val_acc": acc, "val_macro_f1": f1},
                "seed": int(s),
                "ablation": a.ablation,
                "sumber": sumber,
                "data_hash": sesi.hash_dataset(),
                "perangkat": a.perangkat,
                "model": JALUR,
                "n_val": int(len(yva)),
                "n_test": 0,
                "durasi_detik": round(durasi, 2),
            }
            tujuan_sim = out / f"rnn_sim_{tag_abl}_seed{s}.json"
            tujuan_sim.write_text(json.dumps(hasil_sim, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  {{\"val_acc\": {acc}, \"val_macro_f1\": {f1}}} -> {tujuan_sim.relative_to(AKAR)} (hash={hasil_sim['data_hash']})")


if __name__ == "__main__":
    main()
