"""Purwarupa Inferensi B-min (DoD B — Status L3): 21 titik tangan + Random Forest.

    python inferensi.py                 # latih dari split latih, ekspor results/bmin_rf.joblib, ukur KB & ms, tampilkan 5 contoh val
    python inferensi.py --infer-saja    # muat results/bmin_rf.joblib yang sudah ada lalu uji latensi & 5 contoh val

Catatan Status L3:
    Data Sprint 1 menghasilkan skor setara tebakan acak (12,5% untuk 8 kelas) dan uji geser
    label (G0 vs G1) datar tanpa puncak tajam. Artefak ini disediakan sebagai purwarupa alur
    inferensi end-to-end (bukan model siap produksi) dan HANYA menggunakan split latih/validasi
    (tidak pernah menyentuh data uji / --final).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np

AKAR = Path(__file__).resolve().parent
sys.path.insert(0, str(AKAR))

DAFTAR_GESTUR = [
    "tangan terbuka",
    "kepalan",
    "jempol ke atas",
    "jempol ke bawah",
    "telunjuk ke atas",
    "dua jari (V)",
    "tanda OK",
    "telapak menghadap kamera lalu turun",
]

AKSI_MEJA = [
    "nyalakan lampu",
    "matikan lampu",
    "naikkan tinggi meja",
    "turunkan tinggi meja",
    "buka kunci kontrol",
    "mode fokus",
    "konfirmasi / OK",
    "reset posisi awal",
]

OUT_MODEL = AKAR / "results" / "bmin_rf.joblib"


def muat_ekstraktor():
    path = AKAR / "scripts" / "baseline_rf.py"
    spec = importlib.util.spec_from_file_location("baseline_rf", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.ekstraksi_fitur_tangan


def ukur_latensi_pose_ms(n_frame: int = 5) -> float | None:
    """Ukur latensi ekstraksi 21 titik MediaPipe per bingkai di CPU (jika model & gambar ada)."""
    model_hand = AKAR / "data" / "aktual" / "hand_landmarker.task"
    kamera_dir = AKAR / "data" / "aktual" / "kamera"
    if not model_hand.exists() or not kamera_dir.exists():
        return None
    imgs = sorted(kamera_dir.glob("*.jpg"))[:n_frame]
    if not imgs:
        return None
    try:
        import cv2
        import mediapipe as mp

        vision = mp.tasks.vision
        opts = vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_hand)),
            num_hands=1,
        )
        with vision.HandLandmarker.create_from_options(opts) as detector:
            # warmup 1 frame
            rgb0 = cv2.cvtColor(cv2.imread(str(imgs[0])), cv2.COLOR_BGR2RGB)
            detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb0))

            t0 = time.perf_counter()
            for p in imgs:
                rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            return ((time.perf_counter() - t0) / len(imgs)) * 1000.0
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Purwarupa B-min: 21 titik tangan + Random Forest")
    ap.add_argument("--sumber", choices=["aktual", "simulasi"], default="aktual")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--infer-saja", action="store_true", help="lewati pelatihan, muat joblib yang ada")
    ap.add_argument("--n-ulang", type=int, default=100, help="jumlah ulangan pengukuran latensi CPU")
    a = ap.parse_args()

    os.environ["PROTOKOL_SUMBER"] = a.sumber
    from sklearn.ensemble import RandomForestClassifier
    from src.common import evaluate
    from src.protokol import data

    ekstrak = muat_ekstraktor()
    Xtr, ytr, Xva, yva, _, _ = data.muat()  # hanya latih & validasi (bukan data uji)

    if not a.infer_saja or not OUT_MODEL.exists():
        Ftr = ekstrak(np.asarray(Xtr, dtype=np.float32))
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            random_state=a.seed,
            n_jobs=1,  # 1 thread CPU untuk inferensi ringan & latensi stabil
        )
        rf.fit(Ftr, np.asarray(ytr, dtype=np.int64))
        OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(rf, OUT_MODEL, compress=3)
    else:
        rf = joblib.load(OUT_MODEL)

    ukuran_kb = OUT_MODEL.stat().st_size / 1024.0

    # Evaluasi validasi (bukan uji)
    Xva_arr = np.asarray(Xva, dtype=np.float32)
    yva_arr = np.asarray(yva, dtype=np.int64)
    Fva = ekstrak(Xva_arr)
    pred_va = rf.predict(Fva)
    m = evaluate.metrik_klasifikasi(yva_arr, pred_va)

    # Ukur latensi inferensi 1 contoh di CPU (ekstraksi 93 fitur + RF.predict)
    x_satu = Xva_arr[:1]
    _ = rf.predict(ekstrak(x_satu))  # warmup
    t0 = time.perf_counter()
    for _ in range(a.n_ulang):
        _ = rf.predict(ekstrak(x_satu))
    latensi_rf_ms = ((time.perf_counter() - t0) / a.n_ulang) * 1000.0

    latensi_pose_ms = ukur_latensi_pose_ms(n_frame=5)

    print("=" * 72)
    print("PURWARUPA B-MIN (Status L3): 21 Titik Tangan + Random Forest")
    print("=" * 72)
    print(f"Sumber data      : {a.sumber} (n_train={len(Xtr)}, n_val={len(Xva)})")
    print(f"Artefak model    : {OUT_MODEL.relative_to(AKAR)} ({ukuran_kb:.1f} KB)")
    print(f"Metrik validasi  : val_acc={m['acc']:.4f} | val_macro_f1={m['macro_f1']:.4f}")
    print(f"Latensi CPU (RF) : {latensi_rf_ms:.3f} ms / contoh (rerata {a.n_ulang} run, fitur+RF)")
    if latensi_pose_ms is not None:
        print(f"Latensi Pose (MP): {latensi_pose_ms:.1f} ms / bingkai (MediaPipe CPU)")
        print(f"Total end-to-end : {latensi_pose_ms + latensi_rf_ms:.1f} ms / bingkai")
    print("-" * 72)
    print("Contoh 5 prediksi pada data VALIDASI (bukan data uji):")
    print(f"{'Idx':>3} | {'Label Asli':<34} | {'Prediksi':<34} | {'Cocok':<5} | {'Aksi Meja (opsional)'}")
    print("-" * 110)
    # Pilih 5 indeks terdistribusi merata dari validasi
    idxs = np.linspace(0, len(Xva_arr) - 1, num=min(5, len(Xva_arr)), dtype=int)
    for idx in idxs:
        yt = int(yva_arr[idx])
        yp = int(pred_va[idx])
        cocok = "YA" if yt == yp else "TIDAK"
        print(f"{idx:3d} | {DAFTAR_GESTUR[yt]:<34} | {DAFTAR_GESTUR[yp]:<34} | {cocok:<5} | {AKSI_MEJA[yp]}")
    print("-" * 72)
    print("DISCLAIMER L3: Model ini BELUM layak dipakai produksi karena data Sprint 1")
    print("masih setara tebakan acak (12,5% untuk 8 kelas) dan uji geser label datar.")


if __name__ == "__main__":
    main()
