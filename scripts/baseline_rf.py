"""Model Pembanding Non-DL: Random Forest + Statistik Sudut Sendi & Jarak Pose (Sprint 2).
Tim 13 — Capstone Deep Learning (Ruang Cerdas 5 Volt).
Penanggung Jawab: Khoirul Muttoharoh (123450021 - Analis Utama) / Tiket #8 & #26.

Penyempurnaan Sprint 2:
    1. Memperbaiki indeks rantai sendi jari manis & kelingking yang keliru di Sprint 1
       serta memakai normalisasi pose konsisten (`sesi.normalkan_pose`) sebelum ekstraksi sudut.
    2. Menambahkan opsi `--fitur` (`sudut_jarak_30`, `gabungan_93`, `koordinat_63`,
       `jarak_berpasangan_210`) dan `--class-weight` (`balanced`, `none`, `balanced_subsample`)
       serta `--classifier` (`rf`, `et`, `logreg`) untuk ablation resmi Sprint 2.
    3. Mendukung `--seeds 1 2 3`, `--lipat P01..P04` (GroupKFold, P05 disisihkan), dan `--audit`.

Penggunaan:
    python scripts/baseline_rf.py --seeds 1 2 3
    python scripts/baseline_rf.py --seeds 1 2 3 --lipat P04
    python scripts/baseline_rf.py --audit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))
from src.common import manifest, split  # noqa: E402
from src.protokol import data, metrik, sesi  # noqa: E402

LABEL = list(range(8))
CV_PESERTA = ["P01", "P02", "P03", "P04"]  # P05 tetap disisihkan sebagai uji akhir


def hitung_sudut(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Menghitung sudut (radian) pada titik sendi b dari 3 titik 3D: a -> b -> c."""
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba, axis=-1, keepdims=True) + 1e-7
    norm_bc = np.linalg.norm(bc, axis=-1, keepdims=True) + 1e-7
    cosine = np.sum(ba * bc, axis=-1, keepdims=True) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)
    return np.arccos(cosine).squeeze(-1)


def ekstraksi_fitur_tangan(X: np.ndarray, mode: str = "sudut_jarak_30") -> np.ndarray:
    """Mengekstraksi fitur geometri sendi, jarak, dan sudut dari koordinat pose [N, 21, 3]."""
    X = np.asarray(X, dtype=np.float32)
    N = len(X)
    flat63 = X.reshape(N, -1)
    if mode == "koordinat_63":
        return flat63

    if mode == "jarak_berpasangan_210":
        iu = np.triu_indices(21, 1)
        d = np.linalg.norm(X[:, :, None, :2] - X[:, None, :, :2], axis=-1)
        return d[:, iu[0], iu[1]].astype(np.float32)

    # Rantai 15 sudut sendi anatomis per 5 jari (terkoreksi untuk jari manis & kelingking)
    rantai_jari = [
        (0, 1, 2), (1, 2, 3), (2, 3, 4),         # Jempol
        (0, 5, 6), (5, 6, 7), (6, 7, 8),         # Telunjuk
        (0, 9, 10), (9, 10, 11), (10, 11, 12),   # Tengah
        (0, 13, 14), (13, 14, 15), (14, 15, 16), # Manis
        (0, 17, 18), (17, 18, 19), (18, 19, 20), # Kelingking
    ]
    sudut_jari = np.column_stack([hitung_sudut(X[:, p1], X[:, p2], X[:, p3]) for p1, p2, p3 in rantai_jari])
    jarak_wrist = np.column_stack([np.linalg.norm(X[:, tip] - X[:, 0], axis=-1) for tip in (4, 8, 12, 16, 20)])
    jarak_antar_tip = np.column_stack([
        np.linalg.norm(X[:, 4] - X[:, 8], axis=-1),
        np.linalg.norm(X[:, 8] - X[:, 12], axis=-1),
        np.linalg.norm(X[:, 12] - X[:, 16], axis=-1),
        np.linalg.norm(X[:, 16] - X[:, 20], axis=-1),
    ])
    span_xyz = X.max(axis=1) - X.min(axis=1)
    mean_xyz = X.mean(axis=1)
    geom30 = np.hstack([sudut_jari, jarak_wrist, jarak_antar_tip, span_xyz, mean_xyz]).astype(np.float32)

    if mode == "sudut_jarak_30":
        return geom30
    if mode == "gabungan_93":
        return np.hstack([flat63, geom30]).astype(np.float32)
    raise ValueError(f"Mode fitur tidak dikenal: {mode!r}")


def _buat_klasifier(classifier: str, class_weight: str | None, seed: int, estimators: int):
    cw = None if class_weight in (None, "none") else class_weight
    if classifier == "rf":
        return RandomForestClassifier(
            n_estimators=estimators, max_depth=12, random_state=seed, class_weight=cw, n_jobs=-1
        )
    if classifier == "et":
        return ExtraTreesClassifier(
            n_estimators=estimators, max_depth=12, random_state=seed, class_weight=cw, n_jobs=-1
        )
    if classifier == "logreg":
        return LogisticRegression(max_iter=1000, random_state=seed, class_weight=cw)
    raise ValueError(f"Klasifier tidak dikenal: {classifier!r}")


def _siapkan_pose(sumber: str, lipat: str | None) -> dict:
    if lipat is not None:
        if sumber != "simulasi":
            raise ValueError("--lipat hanya berlaku untuk sumber 'simulasi'.")
        idx_u = CV_PESERTA.index(lipat)
        p_val = CV_PESERTA[(idx_u + 1) % len(CV_PESERTA)]
        p_latih = [p for p in CV_PESERTA if p not in (lipat, p_val)]
        d = sesi.muat_detail(latih=p_latih, validasi=[p_val], uji=[lipat])
        return {
            "Xtr": d["X_pose_latih"], "ytr": d["y_latih"],
            "Xva": d["X_pose_validasi"], "yva": d["y_validasi"],
            "Xte": d["X_pose_uji"], "yte": d["y_uji"],
            "peserta_uji": d["peserta_uji"],
        }
    if sumber == "simulasi":
        d = sesi.muat_detail()
        return {
            "Xtr": d["X_pose_latih"], "ytr": d["y_latih"],
            "Xva": d["X_pose_validasi"], "yva": d["y_validasi"],
            "Xte": None, "yte": None, "peserta_uji": None,
        }
    Xtr, ytr, Xva, yva, _, _ = data.muat()
    return {
        "Xtr": sesi.normalkan_pose(np.asarray(Xtr, np.float32)), "ytr": np.asarray(ytr, np.int64),
        "Xva": sesi.normalkan_pose(np.asarray(Xva, np.float32)), "yva": np.asarray(yva, np.int64),
        "Xte": None, "yte": None, "peserta_uji": None,
    }


def jalankan_satu(
    seed: int,
    fitur: str = "sudut_jarak_30",
    class_weight: str = "balanced",
    classifier: str = "rf",
    estimators: int = 300,
    lipat: str | None = None,
) -> dict:
    sumber = data.sumber_aktif()
    d = _siapkan_pose(sumber, lipat)
    t0 = time.time()
    Ftr = ekstraksi_fitur_tangan(d["Xtr"], fitur)
    Fva = ekstraksi_fitur_tangan(d["Xva"], fitur)
    Fte = None if d["Xte"] is None else ekstraksi_fitur_tangan(d["Xte"], fitur)

    if classifier == "logreg":
        mu = Ftr.mean(0, keepdims=True)
        sd = np.where(Ftr.std(0, keepdims=True) < 1e-6, 1.0, Ftr.std(0, keepdims=True))
        Ftr = (Ftr - mu) / sd
        Fva = (Fva - mu) / sd
        if Fte is not None:
            Fte = (Fte - mu) / sd

    clf = _buat_klasifier(classifier, class_weight, seed, estimators)
    clf.fit(Ftr, d["ytr"])
    p_val = clf.predict(Fva)
    p_test = clf.predict(Fte) if Fte is not None else None
    t_inf0 = time.time()
    _ = clf.predict(Fva[:1])
    latensi_ms = (time.time() - t_inf0) * 1000.0
    durasi = time.time() - t0

    return {
        "sumber": sumber,
        "seed": int(seed),
        "fitur": fitur,
        "class_weight": class_weight,
        "classifier": classifier,
        "n_features": int(Ftr.shape[1]),
        "yva": d["yva"],
        "p_val": p_val,
        "yte": d["yte"],
        "p_test": p_test,
        "peserta_uji": d["peserta_uji"],
        "acc": round(metrik.akurasi(d["yva"], p_val), 6),
        "macro_f1": round(metrik.f1_makro(d["yva"], p_val, LABEL), 6),
        "durasi_detik": round(durasi, 3),
        "latensi_inferensi_ms": round(latensi_ms, 3),
    }


def jalankan_audit(out: Path, estimators: int = 300) -> dict:
    """Menjalankan ablation fitur, bobot kelas, klasifier, serta evaluasi 3 seed LOPO + P04."""
    os.environ["PROTOKOL_SUMBER"] = "simulasi"

    def _eval_lopo_dan_p04(fitur: str, cw: str, cls_name: str, seed: int) -> dict:
        la, lf, pa, pf = [], [], 0.0, 0.0
        t0 = time.time()
        for p_uji in CV_PESERTA:
            h = jalankan_satu(seed, fitur=fitur, class_weight=cw, classifier=cls_name,
                              estimators=estimators, lipat=p_uji)
            la.append(metrik.akurasi(h["yte"], h["p_test"]))
            lf.append(metrik.f1_makro(h["yte"], h["p_test"], LABEL))
        h_fix = jalankan_satu(seed, fitur=fitur, class_weight=cw, classifier=cls_name,
                              estimators=estimators, lipat=None)
        pa, pf = h_fix["acc"], h_fix["macro_f1"]
        return {
            "fitur": fitur, "n_features": h_fix["n_features"],
            "class_weight": cw, "classifier": cls_name, "seed": seed,
            "lopo_acc": round(float(np.mean(la)), 4),
            "lopo_f1": round(float(np.mean(lf)), 4),
            "p04_acc": round(pa, 4), "p04_f1": round(pf, 4),
            "latensi_inferensi_ms": h_fix["latensi_inferensi_ms"],
            "durasi_detik": round(time.time() - t0, 2),
        }

    abl_fitur = [_eval_lopo_dan_p04(f, "balanced", "rf", 1)
                 for f in ("koordinat_63", "sudut_jarak_30", "gabungan_93", "jarak_berpasangan_210")]
    abl_cw = [_eval_lopo_dan_p04(f, cw, "rf", 1)
              for f in ("sudut_jarak_30", "gabungan_93")
              for cw in ("none", "balanced", "balanced_subsample")]
    abl_cls = [_eval_lopo_dan_p04(f, "balanced", m, 1)
               for m in ("rf", "et", "logreg")
               for f in ("sudut_jarak_30", "gabungan_93")]

    seeds_res = {}
    for fitur_nama in ("sudut_jarak_30", "gabungan_93"):
        runs = [_eval_lopo_dan_p04(fitur_nama, "balanced", "rf", s) for s in (1, 2, 3)]
        la = np.array([r["lopo_acc"] for r in runs])
        lf = np.array([r["lopo_f1"] for r in runs])
        pa = np.array([r["p04_acc"] for r in runs])
        pf = np.array([r["p04_f1"] for r in runs])
        seeds_res[fitur_nama] = {
            "runs": runs,
            "ringkasan": {
                "lopo_acc": f"{la.mean():.4f} ± {la.std(ddof=1):.4f}",
                "lopo_f1": f"{lf.mean():.4f} ± {lf.std(ddof=1):.4f}",
                "p04_acc": f"{pa.mean():.4f} ± {pa.std(ddof=1):.4f}",
                "p04_f1": f"{pf.mean():.4f} ± {pf.std(ddof=1):.4f}",
            },
        }

    audit = {
        "data_hash": sesi.hash_dataset(),
        "catatan": "Audit non-DL Sprint 2 pada sesi_simulasi (P01-P04 LOPO & Split Beku P04; P05 disisihkan).",
        "ablation_fitur": abl_fitur,
        "ablation_bobot_kelas": abl_cw,
        "ablation_klasifier": abl_cls,
        "tiga_seed_konfigurasi": seeds_res,
    }
    (out / "rf_ablation_sprint2.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"-> Audit non-DL tersimpan di: {(out / 'rf_ablation_sprint2.json').relative_to(AKAR)}")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser(description="Pembanding Non-DL Sprint 2: Random Forest + Sudut Sendi")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--estimators", type=int, default=300)
    ap.add_argument("--fitur", default="sudut_jarak_30",
                    choices=["sudut_jarak_30", "gabungan_93", "koordinat_63", "jarak_berpasangan_210"])
    ap.add_argument("--class-weight", default="balanced", choices=["balanced", "none", "balanced_subsample"])
    ap.add_argument("--classifier", default="rf", choices=["rf", "et", "logreg"])
    ap.add_argument("--lipat", default=None, choices=CV_PESERTA)
    ap.add_argument("--sumber", default=None, choices=["simulasi", "aktual"])
    ap.add_argument("--audit", action="store_true", help="Jalankan seluruh ablation non-DL & 3 seed.")
    args = ap.parse_args()

    if args.sumber:
        os.environ["PROTOKOL_SUMBER"] = args.sumber
    sumber = data.sumber_aktif()
    out = AKAR / "results" / "baseline_rf"
    out.mkdir(parents=True, exist_ok=True)

    if args.audit:
        jalankan_audit(out, estimators=args.estimators)
        return

    seeds = args.seeds if args.seeds else [args.seed]
    berkas_aktual = AKAR / "data" / "aktual" / "gestur_primer.npz"

    if args.lipat:
        runs = []
        for s in seeds:
            h = jalankan_satu(s, args.fitur, args.class_weight, args.classifier, args.estimators, args.lipat)
            np.save(out / f"pred_test_lipat{args.lipat}_seed{s}_rf.npy", h["p_test"])
            np.save(out / f"pred_val_lipat{args.lipat}_seed{s}_rf.npy", h["p_val"])
            rinci = metrik.per_peserta(h["yte"], h["p_test"], h["peserta_uji"], LABEL)
            runs.append({
                "seed": s,
                "peserta_lipat": args.lipat,
                "fitur": args.fitur,
                "class_weight": args.class_weight,
                "n_uji": int(len(h["yte"])),
                "akurasi": round(metrik.akurasi(h["yte"], h["p_test"]), 6),
                "f1_makro": round(metrik.f1_makro(h["yte"], h["p_test"], LABEL), 6),
                "durasi_detik": h["durasi_detik"],
                "per_peserta": rinci,
            })
        tujuan = out / f"per_partisipan_lipat{args.lipat}_rf.json"
        tujuan.write_text(
            json.dumps({"lipat": args.lipat, "data_hash": sesi.hash_dataset(), "runs": runs},
                       indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"lipat {args.lipat} -> {tujuan.relative_to(AKAR)}")
        return

    for s in seeds:
        h = jalankan_satu(s, args.fitur, args.class_weight, args.classifier, args.estimators, lipat=None)
        if sumber == "aktual" and berkas_aktual.exists():
            np.save(out / "pred_val.npy", h["p_val"])
            hash_aktif = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
            payload = {
                "metrik": {"val_acc": h["acc"], "val_macro_f1": h["macro_f1"]},
                "seed": int(s), "data_hash": hash_aktif, "sumber": "aktual",
                "model": f"{args.classifier}_{args.fitur}", "n_val": int(len(h["yva"])), "n_test": 0,
                "n_estimators": args.estimators, "n_features": h["n_features"],
                "class_weight": args.class_weight, "durasi_detik": h["durasi_detik"],
                "perangkat": "cpu laptop",
            }
            (out / "metrics.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"[aktual|seed={s}] acc={h['acc']} F1={h['macro_f1']} -> results/baseline_rf/metrics.json")
        else:
            np.save(out / f"pred_val_sim_{args.fitur}_seed{s}.npy", h["p_val"])
            payload = {
                "metrik": {"val_acc": h["acc"], "val_macro_f1": h["macro_f1"]},
                "seed": int(s), "data_hash": sesi.hash_dataset(), "sumber": sumber,
                "model": f"{args.classifier}_{args.fitur}", "n_val": int(len(h["yva"])), "n_test": 0,
                "n_estimators": args.estimators, "n_features": h["n_features"],
                "class_weight": args.class_weight, "durasi_detik": h["durasi_detik"],
                "latensi_inferensi_ms": h["latensi_inferensi_ms"], "perangkat": "cpu laptop",
            }
            tujuan = out / f"rf_sim_akhir_seed{s}.json"
            tujuan.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[simulasi|seed={s}|{args.fitur}] acc={h['acc']} F1={h['macro_f1']} "
                  f"-> {tujuan.relative_to(AKAR)} (hash={payload['data_hash']})")


if __name__ == "__main__":
    main()
