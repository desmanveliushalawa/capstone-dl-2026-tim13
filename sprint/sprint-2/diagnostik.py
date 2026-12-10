"""Diagnostik mutu data Sprint 2 — mencari di mana sinyal Sprint 1 hilang.

Skrip ini **tidak melatih model baru untuk tuning**. Ia menjalankan pemeriksaan
diagnostik yang diminta pembimbing:

1. uji geser label (label-shift) dan uji acak label (permutation null);
2. sidik blok/pemasangan (identitas partisipan vs gestur, duplikasi data);
3. modalitas yang hilang (landmark vs ROI vs sensor vs metadata);
4. mutu rekaman (laju 1 fps, kondisi tanpa sampel, P08 tidak ada).

Keluaran:
  * ``sprint/sprint-2/hasil/diagnostik.json`` — bukti mesin;
  * ``sprint/sprint-2/hasil/diagnostik.md`` — ringkasan siap kutip.

Jalankan dari akar repo:

    python sprint/sprint-2/diagnostik.py

Data Sprint 1 dipakai apa adanya. Tidak ada pengambilan data ulang dan tidak ada
evaluasi data uji ``--final``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import warnings
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

# Konsol Windows (cp1252) tidak selalu bisa mencetak ±, ≤, dan tanda hubung panjang.
try:  # pragma: no cover - hanya bergantung platform
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from src.common import manifest as manifest_mod  # noqa: E402
from src.common import split as split_mod  # noqa: E402
from src.protokol import sesi  # noqa: E402

SESI_BAWAAN = AKAR / "sprint" / "sprint-1" / "sesi_simulasi"
AKTUAL_BAWAAN = AKAR / "data" / "aktual" / "gestur_primer.npz"
MANIFEST_BAWAAN = AKAR / "data" / "MANIFEST.json"
LABEL_SESI = AKAR / "data" / "label.csv"
SENSOR_SESI = AKAR / "data" / "sensor_meja.csv"
KELUARAN_BAWAAN = AKAR / "sprint" / "sprint-2" / "hasil"

NAMA_GESTUR = [
    "tangan terbuka",
    "kepalan",
    "jempol ke atas",
    "jempol ke bawah",
    "telunjuk ke atas",
    "dua jari (V)",
    "tanda OK",
    "telapak menghadap kamera lalu turun",
]


def _path(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else AKAR / p


def sha256_32(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for potong in iter(lambda: f.read(1 << 20), b""):
            h.update(potong)
    return h.hexdigest()[:32]


def baca_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def baca_csv(path: str | Path) -> list[dict]:
    if not Path(path).exists():
        return []
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def persen(bagian: float, total: float) -> float:
    return round(100.0 * bagian / total, 4) if total else 0.0


def _distribusi(y: np.ndarray) -> dict[str, int]:
    return {str(k): int(v) for k, v in sorted(Counter(np.asarray(y).astype(int).tolist()).items())}


# ---------------------------------------------------------------------------
# 1. Integritas data dan hash
# ---------------------------------------------------------------------------
def cek_integritas(args) -> dict:
    m = baca_json(args.manifest)
    sesi_dir = _path(args.sesi)
    aktual = _path(args.aktual)

    act = np.load(aktual, allow_pickle=False)
    sim = np.load(sesi_dir / "dataset.npz", allow_pickle=False)
    act_x = np.asarray(act["X"])
    sim_x = np.asarray(sim["X"])
    act_y = np.asarray(act["y"])
    sim_y = np.asarray(sim["y"])
    act_p = np.asarray(act["partisipan" if "partisipan" in act.files else "peserta"]).astype(str)
    sim_p = np.asarray(sim["peserta"]).astype(str)

    # Hash kanonik memakai skema starter: nama berkas + isi + parameter split.
    try:
        hash_kanonik_lokal = manifest_mod.data_hash(
            f"split:{split_mod.SEED_SPLIT}".encode()
        )
        galat_kanonik = None
    except Exception as exc:  # pragma: no cover - hanya untuk lingkungan tanpa berkas
        hash_kanonik_lokal = None
        galat_kanonik = f"{type(exc).__name__}: {exc}"

    meta = baca_json(sesi_dir / "sesi.json") if (sesi_dir / "sesi.json").exists() else {}
    manifest_sesi = (m.get("sesi_simulasi") or {}).get("data_hash")

    # Pemasangan baris: apakah berkas aktual lokal hanya salinan sesi simulasi?
    if act_x.shape == sim_x.shape:
        identik_baris = int(sum(np.array_equal(a, b) for a, b in zip(act_x, sim_x)))
    else:
        identik_baris = 0
    sim_set = {np.asarray(row).tobytes() for row in sim_x}
    identik_himpunan = int(sum(np.asarray(row).tobytes() in sim_set for row in act_x))
    try:
        from sklearn.metrics import pairwise_distances

        jarak = pairwise_distances(
            act_x.reshape(len(act_x), -1), sim_x.reshape(len(sim_x), -1)
        ).min(axis=1)
        jarak_nn_maks = float(jarak.max())
        jarak_nn_rerata = float(jarak.mean())
    except Exception:  # pragma: no cover
        jarak_nn_maks = None
        jarak_nn_rerata = None

    # Hash yang dilaporkan anggota di results/<nim>/metrics.json
    anggota = []
    for p in sorted((AKAR / "results").glob("*/metrics.json")):
        try:
            d = baca_json(p)
            anggota.append(
                {
                    "berkas": str(p.relative_to(AKAR)).replace("\\", "/"),
                    "nim": p.parent.name,
                    "data_hash": d.get("data_hash"),
                    "n_test": d.get("n_test", 0),
                    "model": d.get("model"),
                    "seed": d.get("seed"),
                }
            )
        except Exception as exc:  # pragma: no cover
            anggota.append({"berkas": str(p), "galat": str(exc)})
    unik = sorted({a.get("data_hash") for a in anggota if a.get("data_hash")})
    cocok_manifest = unik == [m.get("data_hash")] if unik else False

    # Data uji akhir: metrik dengan n_test > 0 atau pred_test non-lipat.
    pred_test = sorted((AKAR / "results").glob("*/pred_test*.npy"))
    pred_test_final = [p for p in pred_test if "lipat" not in p.name]
    metrics_test = [a for a in anggota if int(a.get("n_test") or 0) > 0]

    return {
        "manifest": {
            "berkas": str(_path(args.manifest).relative_to(AKAR)).replace("\\", "/"),
            "data_hash_tertulis": m.get("data_hash"),
            "data_hash_hit_ulang": hash_kanonik_lokal,
            "galat_hit_ulang": galat_kanonik,
            "cocok": bool(hash_kanonik_lokal == m.get("data_hash")),
            "catatan": m.get("catatan"),
        },
        "aktual": {
            "berkas": str(aktual.relative_to(AKAR)).replace("\\", "/"),
            "sha256_32": sha256_32(aktual),
            "n_sampel": int(len(act_x)),
            "kunci": list(act.files),
            "peserta": sorted(set(act_p.tolist())),
            "distribusi_kelas": _distribusi(act_y),
        },
        "sesi": {
            "folder": str(sesi_dir.relative_to(AKAR)).replace("\\", "/"),
            "dataset_sha256_32": sha256_32(sesi_dir / "dataset.npz"),
            "sesi_json_hash_dataset": meta.get("hash_dataset"),
            "manifest_data_hash": manifest_sesi,
            "hash_dataset_cocok_json": bool(
                sha256_32(sesi_dir / "dataset.npz") == meta.get("hash_dataset")
            ),
            "manifest_hash_cocok_berkas": bool(
                manifest_sesi == sha256_32(sesi_dir / "dataset.npz")
            ),
            "n_sampel": int(len(sim_x)),
            "peserta": sorted(set(sim_p.tolist())),
            "distribusi_kelas": _distribusi(sim_y),
        },
        "pemasangan": {
            "bentuk_X_sama": bool(act_x.shape == sim_x.shape),
            "baris_identik_urut": identik_baris,
            "baris_identik_himpunan": identik_himpunan,
            "n_aktual": int(len(act_x)),
            "n_sesi": int(len(sim_x)),
            "fraksi_identik": round(identik_himpunan / len(act_x), 6) if len(act_x) else 0.0,
            "jarak_tetangga_terdekat_maks": jarak_nn_maks,
            "jarak_tetangga_terdekat_rerata": jarak_nn_rerata,
            "y_identik": bool(np.array_equal(act_y, sim_y)),
            "kesimpulan": (
                "Berkas aktual lokal identik baris-per-baris dengan dataset sesi simulasi; "
                "bukan dataset primer 331 sampel yang dirujuk MANIFEST."
                if identik_himpunan == len(act_x) and len(act_x)
                else "Tidak semua baris aktual ditemukan identik di sesi simulasi."
            ),
        },
        "hash_anggota": {
            "jumlah_metrics": len(anggota),
            "nilai_unik": unik,
            "data_hash_manifest": m.get("data_hash"),
            "cocok_manifest": cocok_manifest,
            "rincian": anggota,
        },
        "data_uji": {
            "metrics_dengan_n_test_positif": len(metrics_test),
            "berkas_pred_test_total": len(pred_test),
            "berkas_pred_test_non_lipat": [
                str(p.relative_to(AKAR)).replace("\\", "/") for p in pred_test_final
            ],
            "final_belum_disentuh": bool(not metrics_test and not pred_test_final),
            "catatan": (
                "pred_test_lipat* adalah prediksi GroupKFold per partisipan, bukan evaluasi "
                "data uji akhir. Tidak ada metrik dengan n_test > 0."
            ),
        },
    }


# ---------------------------------------------------------------------------
# 2. Mutu rekaman
# ---------------------------------------------------------------------------
def cek_rekaman(args) -> dict:
    sesi_dir = _path(args.sesi)
    meta = baca_json(sesi_dir / "sesi.json")
    baris = baca_csv(sesi_dir / "label.csv")
    sim = np.load(sesi_dir / "dataset.npz", allow_pickle=False)
    peserta_data = sorted(set(np.asarray(sim["peserta"]).astype(str).tolist()))

    n_sampel = [int(r.get("n_sampel") or 0) for r in baris]
    hist = Counter(n_sampel)
    per_peserta: dict[str, dict] = {}
    per_gestur: dict[str, dict] = {}
    per_lampu: dict[str, dict] = {}
    for r in baris:
        p = r.get("peserta", "?")
        g = r.get("gestur", "?")
        l = r.get("lampu", "?")
        n = int(r.get("n_sampel") or 0)
        for wadah, kunci in ((per_peserta, p), (per_gestur, g), (per_lampu, l)):
            d = wadah.setdefault(
                kunci, {"kondisi": 0, "terisi": 0, "sampel": 0, "tanpa_sampel": 0}
            )
            d["kondisi"] += 1
            d["sampel"] += n
            if n > 0:
                d["terisi"] += 1
            else:
                d["tanpa_sampel"] += 1

    # Proporsi frame tanpa tangan per taraf lampu, dihitung dari cache landmark mentah.
    tanpa_tangan = {}
    cache = sesi_dir / "landmark_mentah.npz"
    if cache.exists():
        raw = np.load(cache, allow_pickle=False)
        valid = np.asarray(raw["valid"], bool)
        t = np.asarray(raw["t_host"], np.float64)
        idx = np.arange(len(t))
        blok = {b["peserta"]: b["frame"] for b in meta.get("blok", [])}
        agg = defaultdict(lambda: {"frame": 0, "valid": 0, "kondisi_tanpa_frame": 0})
        buang = float(meta.get("buang_awal_detik", 1.0))
        for r in baris:
            if not r.get("slot_mulai") or r.get("peserta") not in blok:
                continue
            a, z = blok[r["peserta"]]
            lo = float(r["slot_mulai"]) + buang
            hi = float(r["slot_selesai"])
            mask = (t >= lo) & (t < hi) & (idx >= a) & (idx < z)
            lamp = str(r.get("lampu", "?"))
            agg[lamp]["frame"] += int(mask.sum())
            agg[lamp]["valid"] += int((mask & valid).sum())
            if int(mask.sum()) == 0:
                agg[lamp]["kondisi_tanpa_frame"] += 1
        for lamp, d in agg.items():
            tanpa_tangan[lamp] = {
                "frame_dalam_slot": d["frame"],
                "frame_bertangan": d["valid"],
                "persen_tanpa_tangan": persen(d["frame"] - d["valid"], d["frame"]),
                "kondisi_tanpa_frame": d["kondisi_tanpa_frame"],
            }

    total_frame = int(meta.get("jumlah_frame") or 0)
    terlihat = int(meta.get("frame_terlihat") or 0)
    return {
        "metadata": {
            "jumlah_frame": total_frame,
            "frame_terlihat": terlihat,
            "fraksi_frame_terlihat": round(terlihat / total_frame, 4) if total_frame else 0.0,
            "frame_tidak_terlihat": total_frame - terlihat,
            "interval_terukur_detik": meta.get("interval_terukur_detik"),
            "durasi_kondisi_detik": meta.get("durasi_detik"),
            "buang_awal_detik": meta.get("buang_awal_detik"),
            "peserta_rencana": meta.get("peserta_rencana"),
            "peserta_terdeteksi": meta.get("peserta_terdeteksi"),
            "peserta_hilang": meta.get("peserta_hilang", []),
            "peserta_data": peserta_data,
        },
        "kondisi": {
            "total": len(baris),
            "terisi": sum(1 for n in n_sampel if n > 0),
            "tanpa_sampel": sum(1 for n in n_sampel if n == 0),
            "maksimal_1_sampel": sum(1 for n in n_sampel if n <= 1),
            "histogram_n_sampel": {str(k): int(v) for k, v in sorted(hist.items())},
            "rata_sampel_per_kondisi_terisi": round(
                sum(n_sampel) / max(1, sum(1 for n in n_sampel if n > 0)), 4
            ),
            "per_peserta": per_peserta,
            "per_gestur": per_gestur,
            "per_lampu": per_lampu,
        },
        "tanpa_tangan_per_lampu": tanpa_tangan,
        "p08": {
            "ada_di_data": "P08" in peserta_data,
            "ada_di_rencana": "P08" not in (meta.get("peserta_hilang") or []),
            "catatan": "P08 tidak muncul di data Sprint 1; lihat peserta_hilang.",
        },
        "catatan": meta.get("catatan", []),
    }


# ---------------------------------------------------------------------------
# 3. Modalitas yang hilang
# ---------------------------------------------------------------------------
def cek_modalitas(args) -> dict:
    sesi_dir = _path(args.sesi)
    aktual = _path(args.aktual)
    act = np.load(aktual, allow_pickle=False)
    sim = np.load(sesi_dir / "dataset.npz", allow_pickle=False)

    label_sesi = baca_csv(LABEL_SESI)
    sensor = baca_csv(SENSOR_SESI)

    def kosong(rows: list[dict], kolom: str) -> int:
        return sum(1 for r in rows if not str(r.get(kolom, "")).strip())

    roi = sesi_dir / "roi"
    roi_files = sorted(roi.glob("**/*.jpg")) if roi.exists() else []

    kunci_aktual = list(act.files)
    kunci_sim = list(sim.files)
    kunci_metadata = ["kondisi", "frame", "t_host", "bbox", "tangan", "lampu", "ulangan", "versi"]
    hilang_aktual = [k for k in kunci_metadata if k not in kunci_aktual]

    return {
        "kunci_aktual": kunci_aktual,
        "kunci_sesi": kunci_sim,
        "kunci_metadata_hilang_di_aktual": hilang_aktual,
        "roi": {
            "folder": str(roi.relative_to(AKAR)).replace("\\", "/") if roi.exists() else None,
            "jumlah_citra": len(roi_files),
            "ada": bool(roi_files),
            "catatan": "ROI hanya ada untuk sesi simulasi; berkas aktual lokal tidak punya ROI.",
        },
        "sensor": {
            "berkas_label": str(LABEL_SESI.relative_to(AKAR)).replace("\\", "/"),
            "jumlah_baris_label": len(label_sesi),
            "pintu_awal_kosong": kosong(label_sesi, "pintu_awal"),
            "pintu_akhir_kosong": kosong(label_sesi, "pintu_akhir"),
            "suhu_kosong": kosong(label_sesi, "suhu_C"),
            "lux_kosong": kosong(label_sesi, "lux"),
            "berkas_sensor": str(SENSOR_SESI.relative_to(AKAR)).replace("\\", "/"),
            "jumlah_baris_sensor": len(sensor),
            "terhubung_ke_sampel": False,
            "catatan": (
                "Suhu/lux tersedia di label tingkat kondisi, tetapi tidak ada di dataset.npz "
                "maupun gestur_primer.npz; pintu_awal/pintu_akhir kosong di semua baris."
            ),
        },
        "tangan": {
            "kunci_ada_di_aktual": "tangan" in kunci_aktual,
            "kunci_ada_di_sesi": "tangan" in kunci_sim,
            "distribusi_sesi": {
                str(k): int(v)
                for k, v in Counter(np.asarray(sim["tangan"]).astype(str).tolist()).items()
            }
            if "tangan" in kunci_sim
            else {},
        },
        "raw": {
            "tar": str((AKAR / "data" / "tim13_web-20261118-123656-9367.tar").relative_to(AKAR)).replace("\\", "/")
            if (AKAR / "data" / "tim13_web-20261118-123656-9367.tar").exists()
            else None,
            "landmark_mentah": str((sesi_dir / "landmark_mentah.npz").relative_to(AKAR)).replace("\\", "/")
            if (sesi_dir / "landmark_mentah.npz").exists()
            else None,
        },
        "privasi": {
            "wajah_disamarkan": "manual; tidak diverifikasi otomatis",
            "berkas_contoh": "sprint/sprint-1/hasil/contoh_landmark.jpg",
            "tindakan": (
                "Citra contoh sudah diblur manual pada wajah; README/reports tidak merujuk "
                "gambar. Periksa visual ulang sebelum publikasi portofolio."
            ),
        },
    }


# ---------------------------------------------------------------------------
# 4. Uji geser label dan uji acak (probe sinyal)
# ---------------------------------------------------------------------------
def _muat_fitur(args):
    d = sesi.muat_detail(folder=_path(args.sesi))
    X = np.concatenate([d["X_pose_latih"], d["X_pose_validasi"], d["X_pose_uji"]])
    y = np.concatenate([d["y_latih"], d["y_validasi"], d["y_uji"]]).astype(int)
    p = np.concatenate([d["peserta_latih"], d["peserta_validasi"], d["peserta_uji"]]).astype(str)
    frame = np.concatenate([d["frame_latih"], d["frame_validasi"], d["frame_uji"]]).astype(int)
    return X.reshape(len(X), -1), y, p, frame, d


def _splits_grup(y: np.ndarray, p: np.ndarray):
    from sklearn.model_selection import GroupKFold

    return list(GroupKFold(n_splits=len(set(p.tolist()))).split(y.reshape(-1, 1), y, p))


def _probe(X: np.ndarray, y: np.ndarray, splits) -> dict:
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.neighbors import NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pred = np.empty(len(y), dtype=int)
    for tr, te in splits:
        clf = make_pipeline(StandardScaler(), NearestCentroid())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    return {
        "f1_makro": round(
            float(f1_score(y, pred, average="macro", labels=list(range(8)), zero_division=0)), 6
        ),
        "akurasi": round(float(accuracy_score(y, pred)), 6),
    }


def _geser_label(y: np.ndarray, p: np.ndarray, frame: np.ndarray, offset: int) -> np.ndarray:
    hasil = y.copy()
    for nama in np.unique(p):
        idx = np.flatnonzero(p == nama)
        idx = idx[np.argsort(frame[idx], kind="stable")]
        hasil[idx] = np.roll(y[idx], offset)
    return hasil


def uji_geser(X: np.ndarray, y: np.ndarray, p: np.ndarray, frame: np.ndarray, lebar: int) -> dict:
    splits = _splits_grup(y, p)
    offset = list(range(-lebar, lebar + 1))
    f1, acc = [], []
    for k in offset:
        m = _probe(X, _geser_label(y, p, frame, k), splits)
        f1.append(m["f1_makro"])
        acc.append(m["akurasi"])
    f1a = np.asarray(f1)
    i_puncak = int(np.argmax(f1a))
    i_nol = offset.index(0)
    rerata = float(f1a.mean())
    simpangan = float(f1a.std(ddof=1)) if len(f1a) > 1 else 0.0
    korelasi = (
        float(np.corrcoef(np.abs(offset), f1a)[0, 1])
        if len(set(f1a.tolist())) > 1
        else 0.0
    )
    return {
        "lebar_offset": lebar,
        "offset": offset,
        "f1_makro": f1,
        "akurasi": acc,
        "f1_pada_offset_0": f1[i_nol],
        "offset_puncak": offset[i_puncak],
        "f1_puncak": f1[i_puncak],
        "rerata": round(rerata, 6),
        "simpangan_baku": round(simpangan, 6),
        "puncak_di_offset_0": bool(offset[i_puncak] == 0),
        "f1_0_dalam_satu_simpangan": bool(abs(f1[i_nol] - rerata) <= simpangan),
        "korelasi_abs_offset_vs_f1": round(korelasi, 6),
        "kesimpulan": (
            "Tidak ada puncak di offset 0; kurva geser label datar seperti acak."
            if offset[i_puncak] != 0
            else "Ada puncak di offset 0, tetapi periksa besar dan stabilitasnya."
        ),
    }


def uji_acak(
    X: np.ndarray, y: np.ndarray, p: np.ndarray, permutasi: int, seed: int
) -> dict:
    splits = _splits_grup(y, p)
    rng = np.random.default_rng(seed)
    rujukan = _probe(X, y, splits)
    null = []
    for _ in range(permutasi):
        yp = y.copy()
        for nama in np.unique(p):
            idx = np.flatnonzero(p == nama)
            yp[idx] = rng.permutation(yp[idx])
        null.append(_probe(X, yp, splits)["f1_makro"])
    null_a = np.asarray(null)
    observasi = rujukan["f1_makro"]
    p_value = float((1 + int((null_a >= observasi).sum())) / (1 + len(null_a)))
    return {
        "jumlah_permutasi": int(permutasi),
        "seed": int(seed),
        "f1_observasi": observasi,
        "akurasi_observasi": rujukan["akurasi"],
        "null_rerata": round(float(null_a.mean()), 6),
        "null_simpangan_baku": round(float(null_a.std(ddof=1)), 6) if len(null_a) > 1 else 0.0,
        "null_min": round(float(null_a.min()), 6),
        "null_max": round(float(null_a.max()), 6),
        "null_kuantil_95": round(float(np.quantile(null_a, 0.95)), 6),
        "p_value": round(p_value, 6),
        "berbeda_dari_acak_alpha_0_05": bool(p_value < 0.05),
        "kesimpulan": (
            "F1 label asli tidak berbeda dari sebaran label acak (p >= 0,05)."
            if p_value >= 0.05
            else "F1 label asli berada di ekor sebaran acak (p < 0,05); periksa lebih lanjut."
        ),
    }


# ---------------------------------------------------------------------------
# 5. Sidik blok: identitas partisipan vs identitas gestur
# ---------------------------------------------------------------------------
def sidik_blok(X: np.ndarray, y: np.ndarray, p: np.ndarray, seed: int) -> dict:
    from sklearn.feature_selection import f_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, silhouette_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Z = StandardScaler().fit_transform(X)
    # Identitas partisipan: jika mudah diprediksi, fitur membawa sidik blok.
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced"),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pred_p = cross_val_predict(clf, X, p, cv=skf)
    acc_p = float(accuracy_score(p, pred_p))
    peluang = 1.0 / len(set(p.tolist()))

    sil_p = float(silhouette_score(Z, p)) if len(set(p.tolist())) > 1 else 0.0
    sil_y = float(silhouette_score(Z, y)) if len(set(y.tolist())) > 1 else 0.0

    try:
        # Buang kolom konstan (mis. koordinat x pergelangan setelah normalisasi pose)
        # agar f_classif tidak memunculkan warning pembagian nol.
        tetap = np.std(X, axis=0) > 1e-12
        Xf = X[:, tetap] if tetap.any() else X
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f_p = np.nanmean(f_classif(Xf, p)[0])
            f_y = np.nanmean(f_classif(Xf, y)[0])
    except Exception:  # pragma: no cover
        f_p = f_y = float("nan")

    return {
        "klasifikasi_partisipan": {
            "akurasi": round(acc_p, 6),
            "peluang_acak": round(peluang, 6),
            "rasio_terhadap_acak": round(acc_p / peluang, 4) if peluang else None,
            "jumlah_peserta": len(set(p.tolist())),
            "kesimpulan": (
                "Identitas partisipan jauh lebih mudah diprediksi daripada peluang acak; "
                "fitur membawa sidik blok/orang."
                if acc_p > 2 * peluang
                else "Identitas partisipan tidak jauh di atas peluang acak."
            ),
        },
        "silhouette": {
            "menurut_partisipan": round(sil_p, 6),
            "menurut_gestur": round(sil_y, 6),
            "selisih_partisipan_minus_gestur": round(sil_p - sil_y, 6),
            "kesimpulan": (
                "Struktur partisipan lebih jelas daripada struktur gestur."
                if sil_p > sil_y
                else "Struktur gestur tidak lebih lemah dari struktur partisipan."
            ),
        },
        "f_classif": {
            "rerata_F_partisipan": round(float(f_p), 4) if np.isfinite(f_p) else None,
            "rerata_F_gestur": round(float(f_y), 4) if np.isfinite(f_y) else None,
            "rasio_partisipan_per_gestur": round(float(f_p / f_y), 4)
            if np.isfinite(f_p) and np.isfinite(f_y) and f_y
            else None,
        },
    }


# ---------------------------------------------------------------------------
# 6. Ringkasan dan keluaran
# ---------------------------------------------------------------------------
def susun_kesimpulan(h: dict) -> list[str]:
    out = []
    integ = h["integritas"]
    rek = h["rekaman"]
    mod = h["modalitas"]
    geser = h["uji_geser"]
    acak = h["uji_acak"]
    blok = h["sidik_blok"]

    out.append(
        f"Uji geser label: F1(offset 0)={geser['f1_pada_offset_0']:.4f}; "
        f"puncak di offset {geser['offset_puncak']} ({geser['f1_puncak']:.4f}); "
        f"rerata {geser['rerata']:.4f} ± {geser['simpangan_baku']:.4f}. "
        f"{geser['kesimpulan']}"
    )
    out.append(
        f"Uji acak label: F1 observasi {acak['f1_observasi']:.4f} vs null "
        f"{acak['null_rerata']:.4f} ± {acak['null_simpangan_baku']:.4f}; "
        f"p={acak['p_value']:.4f}. {acak['kesimpulan']}"
    )
    out.append(
        f"Sidik blok: akurasi identitas partisipan {blok['klasifikasi_partisipan']['akurasi']:.4f} "
        f"vs peluang {blok['klasifikasi_partisipan']['peluang_acak']:.4f}; "
        f"silhouette partisipan {blok['silhouette']['menurut_partisipan']:.4f} vs "
        f"gestur {blok['silhouette']['menurut_gestur']:.4f}. "
        f"{blok['klasifikasi_partisipan']['kesimpulan']}"
    )
    out.append(
        f"Rekaman: {rek['metadata']['jumlah_frame']} frame, "
        f"{rek['metadata']['frame_terlihat']} terlihat "
        f"({100 * rek['metadata']['fraksi_frame_terlihat']:.2f}%), "
        f"interval {rek['metadata']['interval_terukur_detik']} s; "
        f"{rek['kondisi']['tanpa_sampel']}/{rek['kondisi']['total']} kondisi tanpa sampel, "
        f"{rek['kondisi']['maksimal_1_sampel']}/{rek['kondisi']['total']} kondisi ≤ 1 sampel. "
        f"P08 ada di data: {rek['p08']['ada_di_data']}."
    )
    if mod["kunci_metadata_hilang_di_aktual"]:
        out.append(
            "Modalitas hilang di berkas aktual lokal: "
            + ", ".join(mod["kunci_metadata_hilang_di_aktual"])
            + "; ROI citra: "
            + ("ada" if mod["roi"]["ada"] else "tidak ada")
            + f" ({mod['roi']['jumlah_citra']} citra di sesi simulasi)."
        )
    out.append(
        f"Hash: semua {integ['hash_anggota']['jumlah_metrics']} metrics.json memakai "
        f"{integ['hash_anggota']['data_hash_manifest']} (cocok={integ['hash_anggota']['cocok_manifest']}); "
        f"tetapi hash kanonik berkas lokal = {integ['manifest']['data_hash_hit_ulang']} "
        f"(cocok manifest={integ['manifest']['cocok']}). "
        f"Dataset sesi = {integ['sesi']['dataset_sha256_32']}, "
        f"manifest sesi = {integ['sesi']['manifest_data_hash']} "
        f"(cocok={integ['sesi']['manifest_hash_cocok_berkas']})."
    )
    out.append(
        f"Pemasangan: {integ['pemasangan']['baris_identik_himpunan']}/"
        f"{integ['pemasangan']['n_aktual']} baris aktual identik dengan sesi simulasi; "
        f"{integ['pemasangan']['kesimpulan']}"
    )
    return out


def tulis_markdown(h: dict, path: Path) -> None:
    integ = h["integritas"]
    rek = h["rekaman"]
    mod = h["modalitas"]
    geser = h["uji_geser"]
    acak = h["uji_acak"]
    blok = h["sidik_blok"]

    L = []
    L.append("# Diagnostik Mutu Data Sprint 2 — Tim 13")
    L.append("")
    L.append(f"**Dibuat:** {h['dibuat']}  ")
    L.append("**Data:** Sprint 1 apa adanya (tanpa pengambilan data ulang)  ")
    L.append("**Status tim:** L3 — data Sprint 1 belum menjawab pertanyaan kasus")
    L.append("")
    L.append("## Kesimpulan")
    L.append("")
    for s in h["kesimpulan"]:
        L.append(f"- {s}")
    L.append("")
    L.append("## 1. Integritas data dan hash")
    L.append("")
    L.append("| Butir | Nilai |")
    L.append("|---|---|")
    L.append(f"| `data_hash` tertulis di MANIFEST | `{integ['manifest']['data_hash_tertulis']}` |")
    L.append(f"| `data_hash` hitung ulang dari berkas lokal | `{integ['manifest']['data_hash_hit_ulang']}` |")
    L.append(f"| Cocok? | **{integ['manifest']['cocok']}** |")
    L.append(f"| SHA-256 mentah `gestur_primer.npz` | `{integ['aktual']['sha256_32']}` |")
    L.append(f"| SHA-256 mentah `dataset.npz` sesi | `{integ['sesi']['dataset_sha256_32']}` |")
    L.append(f"| `hash_dataset` di `sesi.json` | `{integ['sesi']['sesi_json_hash_dataset']}` |")
    L.append(f"| `data_hash` sesi di MANIFEST | `{integ['sesi']['manifest_data_hash']}` |")
    L.append(f"| Cocok dengan berkas sesi? | **{integ['sesi']['manifest_hash_cocok_berkas']}** |")
    L.append(f"| Metrics anggota | {integ['hash_anggota']['jumlah_metrics']} berkas; nilai unik {integ['hash_anggota']['nilai_unik']} |")
    L.append(f"| Semua metrics cocok MANIFEST? | **{integ['hash_anggota']['cocok_manifest']}** |")
    L.append(f"| Data uji `--final` belum disentuh? | **{integ['data_uji']['final_belum_disentuh']}** |")
    L.append("")
    L.append("Pemasangan data:")
    L.append("")
    L.append("| Butir | Nilai |")
    L.append("|---|---|")
    L.append(f"| Baris aktual identik dengan sesi | {integ['pemasangan']['baris_identik_himpunan']}/{integ['pemasangan']['n_aktual']} |")
    L.append(f"| Jarak tetangga terdekat maks | {integ['pemasangan']['jarak_tetangga_terdekat_maks']} |")
    L.append(f"| `y` identik | {integ['pemasangan']['y_identik']} |")
    L.append("")
    L.append("## 2. Mutu rekaman")
    L.append("")
    m = rek["metadata"]
    L.append("| Butir | Nilai |")
    L.append("|---|---|")
    L.append(f"| Frame total / terlihat | {m['jumlah_frame']} / {m['frame_terlihat']} |")
    L.append(f"| Fraksi terlihat | {100 * m['fraksi_frame_terlihat']:.2f}% |")
    L.append(f"| Interval terukur | {m['interval_terukur_detik']} s |")
    L.append(f"| Durasi kondisi / buang awal | {m['durasi_kondisi_detik']} s / {m['buang_awal_detik']} s |")
    L.append(f"| Peserta rencana / terdeteksi | {m['peserta_rencana']} / {m['peserta_terdeteksi']} |")
    L.append(f"| Peserta hilang | {', '.join(m['peserta_hilang']) or '-'} |")
    L.append(f"| Kondisi terisi | {rek['kondisi']['terisi']}/{rek['kondisi']['total']} |")
    L.append(f"| Kondisi tanpa sampel | {rek['kondisi']['tanpa_sampel']} |")
    L.append(f"| Kondisi ≤ 1 sampel | {rek['kondisi']['maksimal_1_sampel']} |")
    L.append(f"| Histogram sampel/kondisi | {rek['kondisi']['histogram_n_sampel']} |")
    L.append("")
    L.append("Frame tanpa tangan per taraf lampu:")
    L.append("")
    L.append("| Lampu | Frame slot | Frame bertangan | Tanpa tangan | Kondisi tanpa frame |")
    L.append("|---|---:|---:|---:|---:|")
    for lamp, d in sorted(rek["tanpa_tangan_per_lampu"].items()):
        L.append(
            f"| {lamp} | {d['frame_dalam_slot']} | {d['frame_bertangan']} | "
            f"{d['persen_tanpa_tangan']:.2f}% | {d['kondisi_tanpa_frame']} |"
        )
    L.append("")
    L.append("## 3. Modalitas yang hilang")
    L.append("")
    L.append(f"- Kunci aktual: `{', '.join(mod['kunci_aktual'])}`")
    L.append(f"- Kunci sesi: `{', '.join(mod['kunci_sesi'])}`")
    L.append(f"- Metadata hilang di aktual: `{', '.join(mod['kunci_metadata_hilang_di_aktual']) or '-'}`")
    L.append(f"- ROI: {mod['roi']['jumlah_citra']} citra; ada = {mod['roi']['ada']}")
    L.append(f"- Sensor: suhu kosong {mod['sensor']['suhu_kosong']}, lux kosong {mod['sensor']['lux_kosong']}, pintu kosong {mod['sensor']['pintu_awal_kosong']}/{mod['sensor']['pintu_akhir_kosong']}")
    L.append(f"- Sensor terhubung ke sampel: {mod['sensor']['terhubung_ke_sampel']}")
    L.append("")
    L.append("## 4. Uji geser label")
    L.append("")
    L.append(f"Probe: StandardScaler + NearestCentroid, GroupKFold per partisipan. Lebar offset ±{geser['lebar_offset']}.")
    L.append("")
    L.append("| Offset | F1-makro | Akurasi |")
    L.append("|---:|---:|---:|")
    for k, f, a in zip(geser["offset"], geser["f1_makro"], geser["akurasi"]):
        tanda = " **<— 0**" if k == 0 else ""
        L.append(f"| {k} | {f:.4f} | {a:.4f}{tanda} |")
    L.append("")
    L.append(f"- F1 pada offset 0: **{geser['f1_pada_offset_0']:.4f}**")
    L.append(f"- Puncak: offset {geser['offset_puncak']} = {geser['f1_puncak']:.4f}")
    L.append(f"- Rerata ± simpangan: {geser['rerata']:.4f} ± {geser['simpangan_baku']:.4f}")
    L.append(f"- Puncak di offset 0: **{geser['puncak_di_offset_0']}**")
    L.append(f"- Korelasi |offset| vs F1: {geser['korelasi_abs_offset_vs_f1']:.4f}")
    L.append("")
    L.append("## 5. Uji acak label")
    L.append("")
    L.append("| Butir | Nilai |")
    L.append("|---|---|")
    L.append(f"| Permutasi | {acak['jumlah_permutasi']} |")
    L.append(f"| F1 observasi | {acak['f1_observasi']:.4f} |")
    L.append(f"| Null rerata ± sb | {acak['null_rerata']:.4f} ± {acak['null_simpangan_baku']:.4f} |")
    L.append(f"| Null min / maks | {acak['null_min']:.4f} / {acak['null_max']:.4f} |")
    L.append(f"| p-value | {acak['p_value']:.4f} |")
    L.append(f"| Berbeda dari acak (α=0,05) | **{acak['berbeda_dari_acak_alpha_0_05']}** |")
    L.append("")
    L.append("## 6. Sidik blok / pemasangan")
    L.append("")
    L.append("| Butir | Nilai |")
    L.append("|---|---|")
    L.append(f"| Akurasi klasifikasi partisipan | {blok['klasifikasi_partisipan']['akurasi']:.4f} |")
    L.append(f"| Peluang acak | {blok['klasifikasi_partisipan']['peluang_acak']:.4f} |")
    L.append(f"| Rasio terhadap acak | {blok['klasifikasi_partisipan']['rasio_terhadap_acak']} |")
    L.append(f"| Silhouette partisipan | {blok['silhouette']['menurut_partisipan']:.4f} |")
    L.append(f"| Silhouette gestur | {blok['silhouette']['menurut_gestur']:.4f} |")
    L.append(f"| Rerata F partisipan / gestur | {blok['f_classif']['rerata_F_partisipan']} / {blok['f_classif']['rerata_F_gestur']} |")
    L.append("")
    L.append("## 7. Batas dan tindakan")
    L.append("")
    L.append("- Data Sprint 1 dipakai apa adanya; tidak ada pengambilan data ulang.")
    L.append("- Tidak ada `--final`; data uji belum disentuh.")
    L.append("- Sprint 2 tidak menjalankan tuning/seed baru; bila tiga seed dipakai, hanya pada satu jalur (CNN).")
    L.append("- Wajah pada citra repo sudah disamarkan manual (satu citra contoh); README/reports tidak merujuk gambar. Skrip tidak memverifikasi blur secara otomatis.")
    L.append("- Bila berkas resmi 331 sampel tersedia, ulangi diagnostik dan perbarui hash.")
    L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sesi", default=str(SESI_BAWAAN), help="folder sesi Sprint 1")
    ap.add_argument("--aktual", default=str(AKTUAL_BAWAAN), help="berkas dataset aktual lokal")
    ap.add_argument("--manifest", default=str(MANIFEST_BAWAAN))
    ap.add_argument("--keluaran", default=str(KELUARAN_BAWAAN))
    ap.add_argument("--permutasi", type=int, default=100)
    ap.add_argument("--geser", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    args.sesi = _path(args.sesi)
    args.aktual = _path(args.aktual)
    args.manifest = _path(args.manifest)
    keluaran = _path(args.keluaran)
    keluaran.mkdir(parents=True, exist_ok=True)

    print("[1/5] integritas data dan hash ...", flush=True)
    integritas = cek_integritas(args)
    print("[2/5] mutu rekaman ...", flush=True)
    rekaman = cek_rekaman(args)
    print("[3/5] modalitas ...", flush=True)
    modalitas = cek_modalitas(args)
    print("[4/5] uji geser + uji acak label ...", flush=True)
    X, y, p, frame, _ = _muat_fitur(args)
    geser = uji_geser(X, y, p, frame, args.geser)
    acak = uji_acak(X, y, p, args.permutasi, args.seed)
    print("[5/5] sidik blok ...", flush=True)
    blok = sidik_blok(X, y, p, args.seed)

    hasil = {
        "versi": 1,
        "dibuat": str(date.today()),
        "data": {
            "sesi": str(args.sesi.relative_to(AKAR)).replace("\\", "/"),
            "aktual": str(args.aktual.relative_to(AKAR)).replace("\\", "/"),
            "manifest": str(args.manifest.relative_to(AKAR)).replace("\\", "/"),
            "n_sampel": int(len(y)),
            "peserta": sorted(set(p.tolist())),
        },
        "integritas": integritas,
        "rekaman": rekaman,
        "modalitas": modalitas,
        "uji_geser": geser,
        "uji_acak": acak,
        "sidik_blok": blok,
    }
    hasil["kesimpulan"] = susun_kesimpulan(hasil)

    json_path = keluaran / "diagnostik.json"
    md_path = keluaran / "diagnostik.md"
    json_path.write_text(json.dumps(hasil, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tulis_markdown(hasil, md_path)

    print("\nRingkasan diagnostik")
    for s in hasil["kesimpulan"]:
        print(f"- {s}")
    print(f"\nJSON -> {json_path.relative_to(AKAR)}")
    print(f"MD   -> {md_path.relative_to(AKAR)}")


if __name__ == "__main__":
    main()
