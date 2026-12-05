"""Skrip Audit Diagnostik & Ablation Sprint 2 — Jalur RNN (NIM 123450021).

Menjalankan seluruh ablation yang direkomendasikan pembimbing pada data Sprint 1
apa adanya (tanpa pengambilan data ulang dan tanpa menyentuh uji akhir P05):
  1. Audit Deteksi MediaPipe & Kelengkapan Rekaman (versi, rasio gagal, P01-P05).
  2. Ablation 1 (Utama): Uji Geser Label (G0: 0 vs G1: +1, +2, +3 kondisi) memakai
     model sederhana (LogisticRegression & RandomForest, 1 seed = 1).
  3. Ablation 2 (Utama): Piksel RGB Badan Atas (P0) vs Potongan ROI Tangan (P1a) vs
     21 Titik Landmark MediaPipe (P1b).
  4. Ablation 3: Semua Label (Q0) vs Hanya Kondisi dengan Bingkai Lengkap (Q1).
  5. Ablation 4: Split Acak per Contoh (S0) vs Split per Partisipan / GroupKFold (S1).
  6. Ablation 5 (Penyempurnaan RNN): Sprint 1 BiLSTM vs BiGRU (10 fitur tulang,
     Attention Pooling) + Evaluasi 3 Seed pada GroupKFold P01-P04 dan Split Beku P04.

Penggunaan:
    python models/123450021/evaluasi_ablation_sprint2.py
"""
from __future__ import annotations

import torch
import torch.nn as nn

import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

torch.set_num_threads(1)

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.protokol import metrik, sesi  # noqa: E402

NIM = Path(__file__).resolve().parent.name
HASIL_DIR = AKAR / "results" / NIM
LABEL = list(range(8))
CV_PESERTA = ["P01", "P02", "P03", "P04"]  # P05 disisihkan (uji akhir)


def _muat_modul_run():
    spec = importlib.util.spec_from_file_location("run_123450021", Path(__file__).parent / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fitur_jarak_pose(X_pose: np.ndarray) -> np.ndarray:
    iu = np.triu_indices(21, 1)
    d = np.linalg.norm(X_pose[:, :, None, :2] - X_pose[:, None, :, :2], axis=-1)
    return d[:, iu[0], iu[1]].astype(np.float32)


def audit_mediapipe(lm: dict, sesi_meta: dict, lbl: pd.DataFrame) -> dict:
    valid = lm["valid"]
    tangan = lm["tangan"]
    n_tar = int(sesi_meta["jumlah_frame"])
    n_vis = int(len(valid))
    n_det = int(valid.sum())
    per_blok = []
    for b in sesi_meta["blok"]:
        a, z = b["frame"]
        v = valid[a:z]
        tg = tangan[a:z][v]
        lbl_p = lbl[lbl["peserta"] == b["peserta"]]
        per_blok.append({
            "peserta": b["peserta"],
            "frame_range": [a, z - 1],
            "total_frame": int(len(v)),
            "terdeteksi": int(v.sum()),
            "rasio_deteksi_persen": round(float(v.mean() * 100), 2),
            "rasio_gagal_persen": round(float((~v).mean() * 100), 2),
            "right_count": int((tg == "Right").sum()),
            "left_count": int((tg == "Left").sum()),
            "kondisi_lengkap_nframe_ge2": int((lbl_p["n_frame"] >= 2).sum()),
            "kondisi_parsial_nframe_1": int((lbl_p["n_frame"] == 1).sum()),
            "kondisi_kosong_nframe_0": int((lbl_p["n_frame"] == 0).sum()),
            "n_sampel": int(b["n_sampel"]),
        })
    return {
        "mediapipe_version": mp.__version__,
        "model_asset": sesi_meta["deteksi"]["model"],
        "confidence_threshold": sesi_meta["deteksi"]["confidence"],
        "total_tar_frames": n_tar,
        "visible_frames": n_vis,
        "black_hidden_frames": n_tar - n_vis,
        "detected_visible": n_det,
        "failed_visible": n_vis - n_det,
        "detection_rate_visible_pct": round(n_det / n_vis * 100, 2),
        "failure_rate_visible_pct": round((n_vis - n_det) / n_vis * 100, 2),
        "detection_rate_all_tar_pct": round(n_det / n_tar * 100, 2),
        "per_peserta": per_blok,
    }


def ablation_1_geser_label(lm: dict, sesi_meta: dict, lbl: pd.DataFrame) -> list[dict]:
    """Ablation 1 (Utama): G0 (+0) vs G1 (+1/+2/+3 kondisi) dengan model sederhana, 1 seed."""
    t_f = lm["t_host"]
    valid_f = lm["valid"]
    lm_f = lm["landmark"]
    tg_f = lm["tangan"]
    batas_map = {b["peserta"]: b["frame"] for b in sesi_meta["blok"]}

    hasil = []
    for g in (0, 1, 2, 3):
        Xs, ys, ps, ts = [], [], [], []
        for p, grp in lbl.groupby("peserta", sort=False):
            if p == "P05":
                continue
            a, z = batas_map[p]
            grp = grp.reset_index(drop=True)
            for k in range(len(grp) - g):
                row_lbl = grp.iloc[k]
                row_win = grp.iloc[k + g]
                mulai, akhir = float(row_win["slot_mulai"]), float(row_win["slot_selesai"])
                sel = np.flatnonzero(
                    valid_f
                    & (t_f >= mulai + 1.0)
                    & (t_f < akhir)
                    & (np.arange(len(t_f)) >= a)
                    & (np.arange(len(t_f)) < z)
                )
                for idx in sel:
                    Xs.append(lm_f[idx])
                    ys.append(int(row_lbl["gestur"]))
                    ps.append(p)
                    ts.append(str(tg_f[idx]))
        X = np.stack(Xs).astype(np.float32)
        y = np.array(ys, dtype=np.int64)
        p_arr = np.array(ps)
        t_arr = np.array(ts)

        accs_lr, f1s_lr, accs_rf, f1s_rf = [], [], [], []
        for p_uji in CV_PESERTA:
            tr_m, te_m = p_arr != p_uji, p_arr == p_uji
            Xtr = sesi.normalkan_pose(X[tr_m], t_arr[tr_m])
            Xte = sesi.normalkan_pose(X[te_m], t_arr[te_m])
            mu, sd = sesi._fit_normalisasi(Xtr)
            Ftr = sesi._terapkan(Xtr, mu, sd).reshape(len(Xtr), -1)
            Fte = sesi._terapkan(Xte, mu, sd).reshape(len(Xte), -1)

            plr = LogisticRegression(max_iter=1000, random_state=1).fit(Ftr, y[tr_m]).predict(Fte)
            accs_lr.append(metrik.akurasi(y[te_m], plr))
            f1s_lr.append(metrik.f1_makro(y[te_m], plr, LABEL))

            Dtr, Dte = _fitur_jarak_pose(Xtr), _fitur_jarak_pose(Xte)
            prf = RandomForestClassifier(
                n_estimators=200, random_state=1, class_weight="balanced", n_jobs=-1
            ).fit(Dtr, y[tr_m]).predict(Dte)
            accs_rf.append(metrik.akurasi(y[te_m], prf))
            f1s_rf.append(metrik.f1_makro(y[te_m], prf, LABEL))

        # Split beku validasi P04 (P01-P03 latih)
        tr_f = np.isin(p_arr, ["P01", "P02", "P03"])
        va_f = p_arr == "P04"
        Xtr_f = sesi.normalkan_pose(X[tr_f], t_arr[tr_f])
        Xva_f = sesi.normalkan_pose(X[va_f], t_arr[va_f])
        mu_f, sd_f = sesi._fit_normalisasi(Xtr_f)
        p4_lr = metrik.akurasi(
            y[va_f],
            LogisticRegression(max_iter=1000, random_state=1)
            .fit(sesi._terapkan(Xtr_f, mu_f, sd_f).reshape(int(tr_f.sum()), -1), y[tr_f])
            .predict(sesi._terapkan(Xva_f, mu_f, sd_f).reshape(int(va_f.sum()), -1)),
        )
        hasil.append({
            "varian": "G0 (geser +0)" if g == 0 else f"G1 (geser +{g})",
            "geser_kondisi": g,
            "jendela_detik": round(g * 3.5, 1),
            "n_sampel_cv": int(len(y)),
            "logreg_lopo_acc": round(float(np.mean(accs_lr)), 4),
            "logreg_lopo_f1": round(float(np.mean(f1s_lr)), 4),
            "logreg_p04_acc": round(float(p4_lr), 4),
            "rf_lopo_acc": round(float(np.mean(accs_rf)), 4),
            "rf_lopo_f1": round(float(np.mean(f1s_rf)), 4),
        })
    return hasil


def _eval_rgb_modality(X_img: np.ndarray, y: np.ndarray, p_arr: np.ndarray, mode: str, seed: int = 1) -> tuple[float, float, float, float]:
    accs, f1s, p4_acc, p4_f1 = [], [], 0.0, 0.0
    for p_uji in CV_PESERTA:
        tr_m, te_m = p_arr != p_uji, p_arr == p_uji
        Xtr, Xte = X_img[tr_m], X_img[te_m]
        mu = Xtr.mean(axis=0, keepdims=True)
        sd = Xtr.std(axis=0, keepdims=True) + 1e-6
        Xtr_n = (Xtr - mu) / sd
        Xte_n = (Xte - mu) / sd
        ytr, yte = y[tr_m], y[te_m]

        if mode == "rf":
            pred = RandomForestClassifier(
                n_estimators=200, random_state=seed, class_weight="balanced", n_jobs=-1
            ).fit(Xtr_n.reshape(len(Xtr_n), -1), ytr).predict(Xte_n.reshape(len(Xte_n), -1))
        else:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if mode == "rnn_rows":
                Xt = torch.tensor(Xtr_n.reshape(len(Xtr_n), 32, 96), dtype=torch.float32)
                Xe = torch.tensor(Xte_n.reshape(len(Xte_n), 32, 96), dtype=torch.float32)

                class RowBiGRU(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.rnn = nn.GRU(96, 32, batch_first=True, bidirectional=True)
                        self.drop = nn.Dropout(0.3)
                        self.fc = nn.Linear(64, 8)

                    def forward(self, x):
                        o, _ = self.rnn(x)
                        return self.fc(self.drop(o.mean(dim=1)))

                model = RowBiGRU()
            else:
                Xt = torch.tensor(Xtr_n.transpose(0, 3, 1, 2), dtype=torch.float32)
                Xe = torch.tensor(Xte_n.transpose(0, 3, 1, 2), dtype=torch.float32)
                model = nn.Sequential(
                    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                    nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
                    nn.Flatten(), nn.Dropout(0.3), nn.Linear(32, 8),
                )
            yt = torch.tensor(ytr, dtype=torch.long)
            opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
            gen = torch.Generator().manual_seed(seed)
            model.train()
            for _ in range(40):
                perm = torch.randperm(len(Xt), generator=gen)
                for i in range(0, len(Xt), 32):
                    idx = perm[i : i + 32]
                    opt.zero_grad()
                    nn.functional.cross_entropy(model(Xt[idx]), yt[idx]).backward()
                    opt.step()
            model.eval()
            with torch.no_grad():
                pred = model(Xe).argmax(1).numpy()

        acc = metrik.akurasi(yte, pred)
        f1 = metrik.f1_makro(yte, pred, LABEL)
        accs.append(acc)
        f1s.append(f1)
        if p_uji == "P04":
            p4_acc, p4_f1 = acc, f1
    return float(np.mean(accs)), float(np.mean(f1s)), float(p4_acc), float(p4_f1)


def ablation_2_modalitas(lm: dict, ds_raw: dict, run_mod) -> list[dict]:
    """Ablation 2 (Utama): RGB Badan Atas (P0) vs ROI Tangan (P1a) vs 21 Titik MediaPipe (P1b)."""
    mask_cv = np.isin(ds_raw["peserta"], CV_PESERTA)
    y_cv = ds_raw["y"][mask_cv].astype(np.int64)
    p_cv = ds_raw["peserta"][mask_cv]
    t_cv = ds_raw["tangan"][mask_cv]
    X_lm = ds_raw["X"][mask_cv].astype(np.float32)
    k_cv = ds_raw["kondisi"][mask_cv]
    fr_cv = ds_raw["frame"][mask_cv]

    imgs_upper, imgs_roi = [], []
    folder_cam = AKAR / "tim13_web-20261118-123656-9367"
    folder_roi = AKAR / "sprint" / "sprint-1" / "sesi_simulasi" / "roi"
    for pi, ki, fi in zip(p_cv, k_cv, fr_cv):
        nama_cam = str(lm["nama"][fi])
        im_u = cv2.imread(str(folder_cam / nama_cam))
        im_u = cv2.cvtColor(cv2.resize(im_u, (32, 32)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        imgs_upper.append(im_u)

        im_r = cv2.imread(str(folder_roi / str(pi) / f"{ki}.jpg"))
        im_r = cv2.cvtColor(cv2.resize(im_r, (32, 32)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        imgs_roi.append(im_r)

    X_upper = np.stack(imgs_upper)
    X_roi = np.stack(imgs_roi)

    baris = []
    for tag, arr in [("P0: RGB Badan Atas (32x32)", X_upper), ("P1a: RGB ROI Tangan (32x32)", X_roi)]:
        for m in ("rf", "cnn2d", "rnn_rows"):
            a, f, a4, f4 = _eval_rgb_modality(arr, y_cv, p_cv, m, seed=1)
            baris.append({"modalitas": tag, "model": m, "lopo_acc": round(a, 4), "lopo_f1": round(f, 4),
                          "p04_acc": round(a4, 4), "p04_f1": round(f4, 4)})

    # P1b: 21 Titik MediaPipe -> RF & BiGRU Sprint 2
    accs_rf, f1s_rf, p4_rf_a, p4_rf_f = [], [], 0.0, 0.0
    for p_uji in CV_PESERTA:
        tr_m, te_m = p_cv != p_uji, p_cv == p_uji
        Xtr = sesi.normalkan_pose(X_lm[tr_m], t_cv[tr_m])
        Xte = sesi.normalkan_pose(X_lm[te_m], t_cv[te_m])
        prf = RandomForestClassifier(
            n_estimators=200, random_state=1, class_weight="balanced", n_jobs=-1
        ).fit(_fitur_jarak_pose(Xtr), y_cv[tr_m]).predict(_fitur_jarak_pose(Xte))
        acc, f1 = metrik.akurasi(y_cv[te_m], prf), metrik.f1_makro(y_cv[te_m], prf, LABEL)
        accs_rf.append(acc)
        f1s_rf.append(f1)
        if p_uji == "P04":
            p4_rf_a, p4_rf_f = acc, f1
    baris.append({"modalitas": "P1b: 21 Titik MediaPipe (63/210d)", "model": "rf",
                  "lopo_acc": round(float(np.mean(accs_rf)), 4), "lopo_f1": round(float(np.mean(f1s_rf)), 4),
                  "p04_acc": round(float(p4_rf_a), 4), "p04_f1": round(float(p4_rf_f), 4)})

    # BiGRU Sprint 2 (10-fitur tulang)
    accs_gru, f1s_gru, p4_gru_a, p4_gru_f = [], [], 0.0, 0.0
    for p_uji in CV_PESERTA:
        _, pred_test, d = run_mod.latih_dan_prediksi(seed=1, final=False, ablation="akhir", lipat=p_uji)
        acc = metrik.akurasi(d["yte"], pred_test)
        f1 = metrik.f1_makro(d["yte"], pred_test, LABEL)
        accs_gru.append(acc)
        f1s_gru.append(f1)
        if p_uji == "P04":
            p4_gru_a, p4_gru_f = acc, f1
    baris.append({"modalitas": "P1b: 21 Titik MediaPipe (10f tulang)", "model": "bigru_s2",
                  "lopo_acc": round(float(np.mean(accs_gru)), 4), "lopo_f1": round(float(np.mean(f1s_gru)), 4),
                  "p04_acc": round(float(p4_gru_a), 4), "p04_f1": round(float(p4_gru_f), 4)})
    return baris


def _train_eval_rnn(run_mod, Xtr_pose, ytr, Xte_pose, yte, ablation: str = "akhir", seed: int = 1) -> tuple[float, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if ablation in ("sprint1_bilstm", "tanpa_tulang"):
        Xtr_np, Xte_np = run_mod.standarisasi_fitur(Xtr_pose, Xte_pose)
    else:
        Xtr_np, Xte_np = run_mod.standarisasi_fitur(
            run_mod.tambah_fitur_tulang(Xtr_pose), run_mod.tambah_fitur_tulang(Xte_pose)
        )
    Xt = torch.tensor(Xtr_np, dtype=torch.float32)
    yt = torch.tensor(ytr, dtype=torch.long)
    Xe = torch.tensor(Xte_np, dtype=torch.float32)

    m = run_mod.RNNKonfigurasi(in_dim=Xt.shape[-1], ablation=ablation)
    if ablation == "sprint1_bilstm":
        opt = torch.optim.Adam(m.parameters(), lr=3e-3, weight_decay=1e-4)
        crit = nn.CrossEntropyLoss()
        epochs, jitter = 50, 0.0
    else:
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        epochs, jitter = 60, 0.05

    gen = torch.Generator().manual_seed(seed)
    m.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(Xt), 32):
            idx = perm[i : i + 32]
            bx, by = Xt[idx], yt[idx]
            if jitter > 0.0:
                bx = bx + torch.randn_like(bx) * jitter
            opt.zero_grad()
            crit(m(bx), by).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        pred = m(Xe).argmax(1).numpy()
    return metrik.akurasi(yte, pred), metrik.f1_makro(yte, pred, LABEL)


def ablation_3_kelengkapan(ds_raw: dict, lbl: pd.DataFrame, run_mod) -> list[dict]:
    """Ablation 3: Q0 (semua kondisi P01-P04) vs Q1 (kondisi dengan bingkai lengkap n_frame >= 2)."""
    mask_cv = np.isin(ds_raw["peserta"], CV_PESERTA)
    y_cv = ds_raw["y"][mask_cv].astype(np.int64)
    p_cv = ds_raw["peserta"][mask_cv]
    t_cv = ds_raw["tangan"][mask_cv]
    X_lm = ds_raw["X"][mask_cv].astype(np.float32)
    k_cv = ds_raw["kondisi"][mask_cv]
    nf_map = dict(zip(lbl["kondisi"], lbl["n_frame"]))
    nf_arr = np.array([nf_map[str(k)] for k in k_cv])

    hasil = []
    for tag, mq in [
        ("Q0: Semua kondisi P01-P04", np.ones(len(y_cv), dtype=bool)),
        ("Q1: Kondisi bingkai lengkap (n_frame >= 2)", nf_arr >= 2),
    ]:
        accs_rnn, f1s_rnn, accs_rf, f1s_rf = [], [], [], []
        for p_uji in CV_PESERTA:
            tr_m = (p_cv != p_uji) & mq
            te_m = (p_cv == p_uji) & mq
            Xtr_p = sesi.normalkan_pose(X_lm[tr_m], t_cv[tr_m])
            Xte_p = sesi.normalkan_pose(X_lm[te_m], t_cv[te_m])
            acc_r, f1_r = _train_eval_rnn(run_mod, Xtr_p, y_cv[tr_m], Xte_p, y_cv[te_m], ablation="akhir", seed=1)
            accs_rnn.append(acc_r)
            f1s_rnn.append(f1_r)

            prf = RandomForestClassifier(
                n_estimators=200, random_state=1, class_weight="balanced", n_jobs=-1
            ).fit(_fitur_jarak_pose(Xtr_p), y_cv[tr_m]).predict(_fitur_jarak_pose(Xte_p))
            accs_rf.append(metrik.akurasi(y_cv[te_m], prf))
            f1s_rf.append(metrik.f1_makro(y_cv[te_m], prf, LABEL))

        hasil.append({
            "varian": tag,
            "n_sampel": int(mq.sum()),
            "bigru_lopo_acc": round(float(np.mean(accs_rnn)), 4),
            "bigru_lopo_f1": round(float(np.mean(f1s_rnn)), 4),
            "rf_lopo_acc": round(float(np.mean(accs_rf)), 4),
            "rf_lopo_f1": round(float(np.mean(f1s_rf)), 4),
        })
    return hasil


def ablation_4_split(ds_raw: dict, run_mod) -> list[dict]:
    """Ablation 4: S0 (split acak Stratified 4-Fold P01-P04) vs S1 (split per partisipan GroupKFold)."""
    mask_cv = np.isin(ds_raw["peserta"], CV_PESERTA)
    y_cv = ds_raw["y"][mask_cv].astype(np.int64)
    p_cv = ds_raw["peserta"][mask_cv]
    t_cv = ds_raw["tangan"][mask_cv]
    X_lm = ds_raw["X"][mask_cv].astype(np.float32)

    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=2026)
    s0_rnn_a, s0_rnn_f, s0_rf_a, s0_rf_f = [], [], [], []
    for tr_i, te_i in skf.split(X_lm, y_cv):
        Xtr_p = sesi.normalkan_pose(X_lm[tr_i], t_cv[tr_i])
        Xte_p = sesi.normalkan_pose(X_lm[te_i], t_cv[te_i])
        ar, fr = _train_eval_rnn(run_mod, Xtr_p, y_cv[tr_i], Xte_p, y_cv[te_i], ablation="akhir", seed=1)
        s0_rnn_a.append(ar)
        s0_rnn_f.append(fr)

        prf = RandomForestClassifier(
            n_estimators=200, random_state=1, class_weight="balanced", n_jobs=-1
        ).fit(_fitur_jarak_pose(Xtr_p), y_cv[tr_i]).predict(_fitur_jarak_pose(Xte_p))
        s0_rf_a.append(metrik.akurasi(y_cv[te_i], prf))
        s0_rf_f.append(metrik.f1_makro(y_cv[te_i], prf, LABEL))

    s1_rnn_a, s1_rnn_f, s1_rf_a, s1_rf_f = [], [], [], []
    for p_uji in CV_PESERTA:
        tr_m, te_m = p_cv != p_uji, p_cv == p_uji
        Xtr_p = sesi.normalkan_pose(X_lm[tr_m], t_cv[tr_m])
        Xte_p = sesi.normalkan_pose(X_lm[te_m], t_cv[te_m])
        ar, fr = _train_eval_rnn(run_mod, Xtr_p, y_cv[tr_m], Xte_p, y_cv[te_m], ablation="akhir", seed=1)
        s1_rnn_a.append(ar)
        s1_rnn_f.append(fr)

        prf = RandomForestClassifier(
            n_estimators=200, random_state=1, class_weight="balanced", n_jobs=-1
        ).fit(_fitur_jarak_pose(Xtr_p), y_cv[tr_m]).predict(_fitur_jarak_pose(Xte_p))
        s1_rf_a.append(metrik.akurasi(y_cv[te_m], prf))
        s1_rf_f.append(metrik.f1_makro(y_cv[te_m], prf, LABEL))

    return [
        {"skema": "S0: Split Acak per Contoh (4-Fold Stratified, bocor partisipan)", "n_sampel": int(len(y_cv)),
         "bigru_acc": round(float(np.mean(s0_rnn_a)), 4), "bigru_f1": round(float(np.mean(s0_rnn_f)), 4),
         "rf_acc": round(float(np.mean(s0_rf_a)), 4), "rf_f1": round(float(np.mean(s0_rf_f)), 4)},
        {"skema": "S1: Split per Partisipan (GroupKFold LOPO P01-P04, protokol benar)", "n_sampel": int(len(y_cv)),
         "bigru_acc": round(float(np.mean(s1_rnn_a)), 4), "bigru_f1": round(float(np.mean(s1_rnn_f)), 4),
         "rf_acc": round(float(np.mean(s1_rf_a)), 4), "rf_f1": round(float(np.mean(s1_rf_f)), 4)},
    ]


def ablation_5_rnn_dan_3seed(run_mod) -> dict:
    """Ablation arsitektur RNN + evaluasi 3 seed konfigurasi akhir pada LOPO CV dan Split Beku P04."""
    varian_list = ["sprint1_bilstm", "tanpa_tulang", "mean_pool", "akhir"]
    ringkas_varian = []
    for var in varian_list:
        lopo_a, lopo_f = [], []
        for p_uji in CV_PESERTA:
            _, pt, d = run_mod.latih_dan_prediksi(seed=1, final=False, ablation=var, lipat=p_uji)
            lopo_a.append(metrik.akurasi(d["yte"], pt))
            lopo_f.append(metrik.f1_makro(d["yte"], pt, LABEL))
        pv, _, dfix = run_mod.latih_dan_prediksi(seed=1, final=False, ablation=var, lipat=None)
        ringkas_varian.append({
            "varian": var,
            "seed": 1,
            "lopo_acc": round(float(np.mean(lopo_a)), 4),
            "lopo_f1": round(float(np.mean(lopo_f)), 4),
            "p04_beku_acc": round(metrik.akurasi(dfix["yva"], pv), 4),
            "p04_beku_f1": round(metrik.f1_makro(dfix["yva"], pv, LABEL), 4),
        })

    # 3 Seed Konfigurasi Akhir (seed 1, 2, 3)
    per_seed = []
    for s in (1, 2, 3):
        lopo_a, lopo_f = [], []
        per_p = {}
        for p_uji in CV_PESERTA:
            _, pt, d = run_mod.latih_dan_prediksi(seed=s, final=False, ablation="akhir", lipat=p_uji)
            a_p = metrik.akurasi(d["yte"], pt)
            f_p = metrik.f1_makro(d["yte"], pt, LABEL)
            lopo_a.append(a_p)
            lopo_f.append(f_p)
            per_p[p_uji] = {"acc": round(a_p, 4), "f1": round(f_p, 4), "n": int(len(d["yte"]))}
        pv, _, dfix = run_mod.latih_dan_prediksi(seed=s, final=False, ablation="akhir", lipat=None)
        per_seed.append({
            "seed": s,
            "lopo_acc_mean": round(float(np.mean(lopo_a)), 4),
            "lopo_f1_mean": round(float(np.mean(lopo_f)), 4),
            "per_peserta": per_p,
            "p04_beku_acc": round(metrik.akurasi(dfix["yva"], pv), 4),
            "p04_beku_f1": round(metrik.f1_makro(dfix["yva"], pv, LABEL), 4),
        })

    def _mean_std(vals):
        arr = np.array(vals, dtype=np.float64)
        return f"{arr.mean():.4f} ± {arr.std(ddof=1):.4f}"

    return {
        "ablation_arsitektur": ringkas_varian,
        "tiga_seed_akhir": per_seed,
        "ringkasan_3seed": {
            "lopo_acc": _mean_std([r["lopo_acc_mean"] for r in per_seed]),
            "lopo_f1": _mean_std([r["lopo_f1_mean"] for r in per_seed]),
            "p04_beku_acc": _mean_std([r["p04_beku_acc"] for r in per_seed]),
            "p04_beku_f1": _mean_std([r["p04_beku_f1"] for r in per_seed]),
        },
    }


def main() -> None:
    t0 = time.time()
    HASIL_DIR.mkdir(parents=True, exist_ok=True)
    run_mod = _muat_modul_run()

    lm = dict(np.load(AKAR / "sprint" / "sprint-1" / "sesi_simulasi" / "landmark_mentah.npz"))
    sesi_meta = json.loads((AKAR / "sprint" / "sprint-1" / "sesi_simulasi" / "sesi.json").read_text(encoding="utf-8"))
    lbl = pd.read_csv(AKAR / "sprint" / "sprint-1" / "sesi_simulasi" / "label.csv")
    ds_raw, _ = sesi.muat_mentah()

    laporan = {
        "catatan_data": (
            "Sprint 2 memakai data Sprint 1 apa adanya (sprint/sprint-1/sesi_simulasi/, hash=2122804488d5d5e95141e832ebed91ed) "
            "dan bingkai mentah tim13_web-20261118-123656-9367. Data uji P05 tidak disentuh (--final tidak dijalankan)."
        ),
        "audit_mediapipe": audit_mediapipe(lm, sesi_meta, lbl),
        "ablation_1_geser_label": ablation_1_geser_label(lm, sesi_meta, lbl),
        "ablation_2_modalitas_badan_vs_tangan": ablation_2_modalitas(lm, ds_raw, run_mod),
        "ablation_3_kelengkapan_rekaman": ablation_3_kelengkapan(ds_raw, lbl, run_mod),
        "ablation_4_acak_vs_partisipan": ablation_4_split(ds_raw, run_mod),
        "ablation_5_rnn_dan_3seed": ablation_5_rnn_dan_3seed(run_mod),
        "durasi_total_detik": round(time.time() - t0, 2),
    }

    out_json = HASIL_DIR / "audit_ablation_sprint2.json"
    out_json.write_text(json.dumps(laporan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Tulis ringkasan teks mudah dibaca
    lines = ["=== RINGKASAN AUDIT & ABLATION SPRINT 2 (123450021 — RNN) ==="]
    am = laporan["audit_mediapipe"]
    lines.append(f"MediaPipe {am['mediapipe_version']} | Deteksi visible: {am['detected_visible']}/{am['visible_frames']} ({am['detection_rate_visible_pct']}%) | Gagal: {am['failure_rate_visible_pct']}%")
    lines.append("\n[Ablation 1] Uji Geser Label (Model Sederhana, Seed 1):")
    for r in laporan["ablation_1_geser_label"]:
        lines.append(f"  {r['varian']:15s} | N={r['n_sampel_cv']} | LogReg CV acc={r['logreg_lopo_acc']:.4f} F1={r['logreg_lopo_f1']:.4f} P04={r['logreg_p04_acc']:.4f} | RF CV acc={r['rf_lopo_acc']:.4f} F1={r['rf_lopo_f1']:.4f}")
    lines.append("\n[Ablation 2] RGB Badan Atas (P0) vs ROI Tangan (P1a) vs 21 Titik MediaPipe (P1b):")
    for r in laporan["ablation_2_modalitas_badan_vs_tangan"]:
        lines.append(f"  {r['modalitas']:34s} | {r['model']:8s} | CV acc={r['lopo_acc']:.4f} F1={r['lopo_f1']:.4f} | P04 acc={r['p04_acc']:.4f} F1={r['p04_f1']:.4f}")
    lines.append("\n[Ablation 3] Semua Kondisi (Q0) vs Kondisi Lengkap >=2 Frame (Q1):")
    for r in laporan["ablation_3_kelengkapan_rekaman"]:
        lines.append(f"  {r['varian']:42s} | N={r['n_sampel']} | BiGRU acc={r['bigru_lopo_acc']:.4f} F1={r['bigru_lopo_f1']:.4f} | RF acc={r['rf_lopo_acc']:.4f}")
    lines.append("\n[Ablation 4] Split Acak (S0) vs Split per Partisipan LOPO (S1):")
    for r in laporan["ablation_4_acak_vs_partisipan"]:
        lines.append(f"  {r['skema']:65s} | BiGRU acc={r['bigru_acc']:.4f} F1={r['bigru_f1']:.4f} | RF acc={r['rf_acc']:.4f} F1={r['rf_f1']:.4f}")
    lines.append("\n[Ablation 5] Arsitektur RNN & 3 Seed Konfigurasi Akhir:")
    for r in laporan["ablation_5_rnn_dan_3seed"]["ablation_arsitektur"]:
        lines.append(f"  Varian {r['varian']:15s} | LOPO acc={r['lopo_acc']:.4f} F1={r['lopo_f1']:.4f} | P04 acc={r['p04_beku_acc']:.4f} F1={r['p04_beku_f1']:.4f}")
    r3 = laporan["ablation_5_rnn_dan_3seed"]["ringkasan_3seed"]
    lines.append(f"  3 Seed Akhir (Rerata±SB) -> LOPO acc={r3['lopo_acc']}, LOPO F1={r3['lopo_f1']} | P04 acc={r3['p04_beku_acc']}, P04 F1={r3['p04_beku_f1']}")

    out_txt = HASIL_DIR / "tabel_ablation_sprint2.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSelesai dalam {laporan['durasi_total_detik']}s -> {out_json.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
