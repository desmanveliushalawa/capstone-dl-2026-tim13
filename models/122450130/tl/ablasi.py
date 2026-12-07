"""Ablation Transfer Learning Sprint 2 — data Sprint 1 apa adanya.

Skrip ini menjawab dua ablation utama untuk jalur TL:

* **G0–G3 (geser label):** fitur ROI tangan dipasangkan dengan label kondisi
  yang sama (G0) atau label 1/2/3 sampel sebelumnya (G1–G3). Satu sampel
  setara ``interval_terukur_detik`` ≈ 0,998 detik pada rekaman Sprint 1.
* **P0 vs P1 (modalitas):** RGB badan atas (P0) dibandingkan dengan potongan
  ROI tangan (P1), memakai backbone dan kepala klasifikasi yang sama.

Tambahan **S0 vs S1** membandingkan split acak per contoh (S0, bocor identitas
partisipan) dengan split per partisipan (S1).

Aturan protokol:
  * hanya P01–P04 yang dipakai; P05 (data uji beku) tidak disentuh;
  * satu seed untuk ablation (seed 1);
  * tidak ada ``--final`` dan tidak ada pengambilan data ulang;
  * backbone MobileNetV3-Small pralatih ImageNet dibekukan; hanya kepala MLP
    yang dilatih, sama seperti ``run.py``.

Keluaran:
  * ``models/122450130/tl/hasil/ablasi.json`` — angka mentah;
  * ``models/122450130/tl/hasil/ablasi.md`` — tabel siap kutip.

Jalankan dari akar repo:

    python models/122450130/tl/ablasi.py
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
from datetime import date
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(AKAR / "models" / "122450130"))

try:  # konsol Windows cp1252 tidak selalu bisa mencetak tanda ± dan ≤
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # pragma: no cover - hanya bergantung platform
    pass

from src.protokol import sesi  # noqa: E402
from pemotong import deteksi  # noqa: E402  (definisi ROI yang sama dengan Sprint 1)

SESI_DIR = AKAR / "sprint" / "sprint-1" / "sesi_simulasi"
ROI_DIR = SESI_DIR / "roi"
CACHE_LANDMARK = SESI_DIR / "landmark_mentah.npz"
TAR = AKAR / "data" / "tim13_web-20261118-123656-9367.tar"
KELUARAN = AKAR / "models" / "122450130" / "tl" / "hasil"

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

MEAN_IMAGENET = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD_IMAGENET = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


# ---------------------------------------------------------------------------
# Data dan citra
# ---------------------------------------------------------------------------
def muat_data():
    d, meta = sesi.muat_mentah(SESI_DIR)
    z = np.load(CACHE_LANDMARK, allow_pickle=False)
    return d, meta, {k: z[k] for k in z.files}


def muat_tensor(citra: list[np.ndarray]):
    """Ubah daftar citra RGB menjadi tensor ImageNet [N, 3, 224, 224]."""
    import torch

    out = np.empty((len(citra), 3, 224, 224), dtype=np.float32)
    for i, img in enumerate(citra):
        if img.shape[:2] != (224, 224):
            import cv2

            img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = (a.transpose(2, 0, 1) - MEAN_IMAGENET) / STD_IMAGENET
        out[i] = a
    return torch.from_numpy(out)


def potong_badan_atas(img: np.ndarray, fraksi: float = 0.90) -> np.ndarray:
    """Ambil bagian atas bingkai (kepala–torso–tangan), buang sisa meja bawah."""
    h = img.shape[0]
    return img[: int(round(h * fraksi)), :, :]


def bangun_citra(sumber: str, data: dict, z: dict, indeks: np.ndarray) -> list[np.ndarray]:
    from PIL import Image

    citra = []
    with tarfile.open(TAR) as tf:
        for i in indeks:
            if sumber == "roi_resmi":
                path = ROI_DIR / str(data["peserta"][i]) / f"{data['kondisi'][i]}.jpg"
                citra.append(np.asarray(Image.open(path).convert("RGB")))
                continue
            fi = int(data["frame"][i])
            nama = str(z["nama"][fi])
            img = np.asarray(Image.open(io.BytesIO(tf.extractfile(nama).read())).convert("RGB"))
            if sumber == "badan_atas":
                citra.append(potong_badan_atas(img))
            elif sumber == "roi_bingkai":
                crop, _ = deteksi.potong_roi(img, z["landmark"][fi], ukuran=224)
                citra.append(crop)
            else:  # pragma: no cover - dijaga argparse
                raise ValueError(f"sumber citra tidak dikenal: {sumber}")
    return citra


def muat_backbone():
    from torchvision import models

    m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def ekstrak_fitur(backbone, x, batch_size: int = 32) -> np.ndarray:
    import torch

    keluar = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            f = backbone.avgpool(backbone.features(x[i:i + batch_size])).flatten(1)
            keluar.append(f)
    return torch.cat(keluar, dim=0).numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Kepala TL (sama dengan run.py)
# ---------------------------------------------------------------------------
def latih_head(
    seed: int,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_eval: np.ndarray,
    epochs: int = 50,
    batch_size: int = 32,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
) -> np.ndarray:
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)

    class TLHead(nn.Module):
        def __init__(self, in_dim: int):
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
                nn.Linear(64, 8),
            )

        def forward(self, x):
            return self.net(x)

    model = TLHead(X_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(np.asarray(X_tr, dtype=np.float32))
    yt = torch.from_numpy(np.asarray(y_tr, dtype=np.int64))

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:  # BatchNorm1d butuh >1 nilai per kanal
                continue
            opt.zero_grad()
            loss = criterion(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(np.asarray(X_eval, dtype=np.float32)))
    return logits.argmax(dim=1).numpy()


# ---------------------------------------------------------------------------
# Metrik dan skema validasi
# ---------------------------------------------------------------------------
def metrik(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import accuracy_score, f1_score

    return {
        "acc": round(float(accuracy_score(y, pred)), 6),
        "macro_f1": round(
            float(f1_score(y, pred, average="macro", labels=list(range(8)), zero_division=0)), 6
        ),
    }


def lipat_grup(X: np.ndarray, y: np.ndarray, p: np.ndarray):
    from sklearn.model_selection import GroupKFold

    return list(GroupKFold(n_splits=len(set(p.tolist()))).split(X, y, p))


def oof_head(X, y, p, seed: int, lipat) -> tuple[np.ndarray, list[dict]]:
    pred = np.empty(len(y), dtype=int)
    rincian = []
    for k, (tr, te) in enumerate(lipat, start=1):
        pred[te] = latih_head(seed, X[tr], y[tr], X[te])
        m = metrik(y[te], pred[te])
        m.update({"lipat": k, "peserta_uji": sorted(set(p[te].tolist())), "n_uji": int(len(te))})
        rincian.append(m)
    return pred, rincian


def oof_centroid(X, y, p, lipat) -> tuple[np.ndarray, list[dict]]:
    from sklearn.neighbors import NearestCentroid
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    pred = np.empty(len(y), dtype=int)
    rincian = []
    for k, (tr, te) in enumerate(lipat, start=1):
        clf = make_pipeline(StandardScaler(), NearestCentroid())
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
        m = metrik(y[te], pred[te])
        m.update({"lipat": k, "peserta_uji": sorted(set(p[te].tolist())), "n_uji": int(len(te))})
        rincian.append(m)
    return pred, rincian


def geser_label(y: np.ndarray, p: np.ndarray, frame: np.ndarray, offset: int) -> np.ndarray:
    """G+j: fitur bingkai ke-i dipasangkan dengan label bingkai ke-(i-j).

    Ekuivalen dengan memajukan fitur j langkah. Offset 0 = label apa adanya.
    """
    hasil = y.copy()
    for nama in np.unique(p):
        idx = np.flatnonzero(p == nama)
        idx = idx[np.argsort(frame[idx], kind="stable")]
        hasil[idx] = np.roll(y[idx], offset)
    return hasil


# ---------------------------------------------------------------------------
# Deteksi tangan
# ---------------------------------------------------------------------------
def nomor_frame(nama: str) -> int:
    return int(Path(str(nama)).stem.lstrip("f"))


def statistik_deteksi(meta: dict, z: dict) -> dict:
    valid = np.asarray(z["valid"], bool)
    nama = np.asarray(z["nama"]).astype(str)
    total = int(meta.get("jumlah_frame") or len(valid))
    terlihat = int(len(valid))
    bertangan = int(valid.sum())

    per_peserta = {}
    for blok in meta.get("blok", []):
        a, zf = blok["frame"]
        peserta = blok["peserta"]
        mask = np.array([(nomor_frame(n) > a and nomor_frame(n) <= zf) for n in nama], bool)
        n_lihat = int(mask.sum())
        n_tangan = int((mask & valid).sum())
        per_peserta[peserta] = {
            "frame_terlihat": n_lihat,
            "frame_bertangan": n_tangan,
            "persen_terdeteksi": round(100.0 * n_tangan / n_lihat, 4) if n_lihat else 0.0,
        }

    return {
        "jumlah_frame_total": total,
        "frame_terlihat": terlihat,
        "frame_bertangan": bertangan,
        "persen_terlihat_dari_total": round(100.0 * terlihat / total, 4) if total else 0.0,
        "persen_tangan_dari_terlihat": round(100.0 * bertangan / terlihat, 4) if terlihat else 0.0,
        "persen_tangan_dari_total": round(100.0 * bertangan / total, 4) if total else 0.0,
        "per_peserta": per_peserta,
    }


# ---------------------------------------------------------------------------
# Ringkasan dan keluaran
# ---------------------------------------------------------------------------
def tulis_markdown(h: dict, path: Path) -> None:
    g, p, s = h["geser"], h["modalitas"], h["split"]
    d = h["deteksi_tangan"]
    L = []
    L.append("# Ablation Transfer Learning Sprint 2 — 122450125")
    L.append("")
    L.append(f"**Dibuat:** {h['dibuat']}  ")
    L.append("**Data:** Sprint 1 apa adanya, 333 sampel / 5 partisipan; ablation hanya P01–P04.  ")
    L.append("**Backbone:** MobileNetV3-Small pralatih ImageNet (dibekukan), kepala MLP 576→128→64→8.  ")
    L.append(f"**Seed ablation:** {h['seed']} (satu seed); P05 tidak disentuh.")
    L.append("")
    L.append("## Ringkasan")
    L.append("")
    for kalimat in h["kesimpulan"]:
        L.append(f"- {kalimat}")
    L.append("")
    L.append("## Deteksi tangan MediaPipe")
    L.append("")
    L.append(f"- MediaPipe: `{h['mediapipe']['versi']}`; model `{h['mediapipe']['model']}`.")
    L.append(f"- Frame total / terlihat: {d['jumlah_frame_total']} / {d['frame_terlihat']} "
             f"({d['persen_terlihat_dari_total']:.2f}%).")
    L.append(f"- Frame dengan tangan terdeteksi: {d['frame_bertangan']} "
             f"({d['persen_tangan_dari_terlihat']:.2f}% dari yang terlihat, "
             f"{d['persen_tangan_dari_total']:.2f}% dari total).")
    L.append("")
    L.append("| Peserta | Frame terlihat | Tangan terdeteksi | Persen |")
    L.append("|---|---:|---:|---:|")
    for nama, x in sorted(d["per_peserta"].items()):
        L.append(f"| {nama} | {x['frame_terlihat']} | {x['frame_bertangan']} | {x['persen_terdeteksi']:.2f}% |")
    L.append("")
    L.append("## G — Geser label (fitur ROI tangan per bingkai)")
    L.append("")
    L.append(f"Probe: StandardScaler + NearestCentroid, GroupKFold {len(set(h['partisipan']))} lipat "
             f"(P01–P04). Peluang acak 8 kelas = 0,1250.")
    L.append("")
    L.append("| Varian | Offset | Akurasi | Macro-F1 |")
    L.append("|---|---:|---:|---:|")
    for baris in g["tabel"]:
        L.append(f"| {baris['varian']} | {baris['offset']:+d} | {baris['acc']:.4f} | {baris['macro_f1']:.4f} |")
    L.append("")
    L.append(f"- {g['kesimpulan']}")
    L.append("")
    L.append("## P — Badan atas vs ROI tangan (kepala TL, seed 1)")
    L.append("")
    L.append("| Varian | Input | Akurasi | Macro-F1 |")
    L.append("|---|---|---:|---:|")
    for nama, x in p["varian"].items():
        L.append(f"| {nama} | {x['keterangan']} | {x['gabungan']['acc']:.4f} | {x['gabungan']['macro_f1']:.4f} |")
    L.append("")
    L.append(f"- {p['kesimpulan']}")
    L.append("")
    L.append("## S — Split acak vs split per partisipan (kepala TL, seed 1)")
    L.append("")
    L.append("| Varian | Akurasi | Macro-F1 |")
    L.append("|---|---:|---:|")
    for nama, x in s.items():
        if nama == "kesimpulan":
            continue
        L.append(f"| {nama} | {x['gabungan']['acc']:.4f} | {x['gabungan']['macro_f1']:.4f} |")
    L.append("")
    L.append(f"- {s['kesimpulan']}")
    L.append("")
    L.append("## Batas")
    L.append("")
    for baris in h["batas"]:
        L.append(f"- {baris}")
    L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=1, help="seed ablation (satu seed)")
    ap.add_argument("--keluaran", default=str(KELUARAN))
    args = ap.parse_args()

    mulai = time.time()
    data, meta, z = muat_data()
    y = np.asarray(data["y"], dtype=int)
    p = np.asarray(data["peserta"]).astype(str)
    frame = np.asarray(data["frame"], dtype=int)

    # Hanya P01–P04; P05 tetap menjadi data uji beku.
    pakai = np.flatnonzero(np.isin(p, ["P01", "P02", "P03", "P04"]))
    y, p, frame = y[pakai], p[pakai], frame[pakai]
    indeks = pakai

    print(f"[1/5] menyiapkan citra {len(indeks)} sampel (P01–P04) ...", flush=True)
    citra = {
        "badan_atas": bangun_citra("badan_atas", data, z, indeks),
        "roi_resmi": bangun_citra("roi_resmi", data, z, indeks),
        "roi_bingkai": bangun_citra("roi_bingkai", data, z, indeks),
    }

    print("[2/5] mengekstrak fitur MobileNetV3-Small ...", flush=True)
    backbone = muat_backbone()
    fitur = {nama: ekstrak_fitur(backbone, muat_tensor(daftar)) for nama, daftar in citra.items()}

    lipat = lipat_grup(fitur["roi_bingkai"], y, p)

    print("[3/5] ablation G (geser label) ...", flush=True)
    tabel_g = []
    for offset in range(0, 4):
        y_geser = geser_label(y, p, frame, offset)
        pred, _ = oof_centroid(fitur["roi_bingkai"], y_geser, p, lipat)
        m = metrik(y_geser, pred)
        tabel_g.append({"varian": f"G{offset}", "offset": offset, **m})
    f1_g = np.array([b["macro_f1"] for b in tabel_g])
    acc_g = np.array([b["acc"] for b in tabel_g])
    kesimpulan_g = (
        "Tidak ada puncak di G0: F1(G0)={:.4f} dan rentang G1–G3 {:.4f}–{:.4f}; "
        "geser label tidak menurunkan skor secara berarti, jadi fitur ROI tidak membawa sinyal gestur "
        "yang selaras dengan label.".format(f1_g[0], f1_g[1:].min(), f1_g[1:].max())
        if f1_g[0] <= max(f1_g[1:]) + 0.02
        else "Ada puncak di G0: F1(G0)={:.4f} lebih tinggi dari G1–G3 ({:.4f}–{:.4f}); "
        "penyelarasan label–bingkai masih terbaca.".format(f1_g[0], f1_g[1:].min(), f1_g[1:].max())
    )

    print("[4/5] ablation P (badan atas vs ROI) dan S (split) ...", flush=True)
    varian_p = {}
    for nama, kunci, keterangan in (
        ("P0_badan_atas", "badan_atas", "RGB badan atas (atas 90% bingkai)"),
        ("P1_roi_resmi", "roi_resmi", "ROI tangan resmi Sprint 1 (satu per kondisi)"),
        ("P1_roi_bingkai", "roi_bingkai", "ROI tangan per bingkai (crop ulang, 21 landmark)"),
    ):
        pred, rincian = oof_head(fitur[kunci], y, p, args.seed, lipat)
        varian_p[nama] = {
            "keterangan": keterangan,
            "gabungan": metrik(y, pred),
            "per_lipat": rincian,
            "pred": pred.tolist(),
        }
    urut_p = sorted(varian_p.items(), key=lambda kv: kv[1]["gabungan"]["macro_f1"], reverse=True)
    kesimpulan_p = (
        f"{urut_p[0][0]} tertinggi (macro-F1 {urut_p[0][1]['gabungan']['macro_f1']:.4f}) "
        f"dibanding {urut_p[-1][0]} ({urut_p[-1][1]['gabungan']['macro_f1']:.4f}); "
        "selisih sekecil ini belum cukup untuk mengunggulkan satu modalitas."
        if abs(urut_p[0][1]["gabungan"]["macro_f1"] - urut_p[-1][1]["gabungan"]["macro_f1"]) < 0.05
        else f"{urut_p[0][0]} terbaik (macro-F1 {urut_p[0][1]['gabungan']['macro_f1']:.4f}); "
             "modalitas ini dipakai untuk konfigurasi akhir."
    )

    # S0: split acak per contoh (bocor identitas); S1: split per partisipan.
    from sklearn.model_selection import StratifiedKFold

    lipat_s0 = list(StratifiedKFold(n_splits=4, shuffle=True, random_state=args.seed).split(
        fitur["roi_resmi"], y
    ))
    pred_s0, rincian_s0 = oof_head(fitur["roi_resmi"], y, p, args.seed, lipat_s0)
    pred_s1, rincian_s1 = oof_head(fitur["roi_resmi"], y, p, args.seed, lipat)
    split_s = {
        "S0_acak_per_contoh": {"gabungan": metrik(y, pred_s0), "per_lipat": rincian_s0},
        "S1_per_partisipan": {"gabungan": metrik(y, pred_s1), "per_lipat": rincian_s1},
    }
    selisih_s = split_s["S0_acak_per_contoh"]["gabungan"]["macro_f1"] - split_s["S1_per_partisipan"]["gabungan"]["macro_f1"]
    split_s["kesimpulan"] = (
        f"S0 (acak per contoh) macro-F1 {split_s['S0_acak_per_contoh']['gabungan']['macro_f1']:.4f} "
        f"vs S1 (per partisipan) {split_s['S1_per_partisipan']['gabungan']['macro_f1']:.4f}; "
        + ("selisih {:.4f} menunjukkan split acak membesarkan skor lewat identitas partisipan.".format(selisih_s)
           if selisih_s > 0.02 else "tidak ada bukti kebocoran partisipan yang besar pada split acak.")
    )

    import mediapipe as mp

    h = {
        "versi": 1,
        "dibuat": str(date.today()),
        "seed": args.seed,
        "backbone": "MobileNetV3-Small (ImageNet, frozen)",
        "mediapipe": {"versi": mp.__version__, "model": "hand_landmarker.task float16 v1"},
        "data": {
            "sesi": str(SESI_DIR.relative_to(AKAR)).replace("\\", "/"),
            "n_sampel": int(len(y)),
            "partisipan": sorted(set(p.tolist())),
            "partisipan_disishkan": ["P05"],
            "split_beku": meta.get("split_beku"),
        },
        "partisipan": sorted(set(p.tolist())),
        "deteksi_tangan": statistik_deteksi(meta, z),
        "geser": {"tabel": tabel_g, "kesimpulan": kesimpulan_g},
        "modalitas": {"varian": varian_p, "kesimpulan": kesimpulan_p},
        "split": split_s,
        "batas": [
            "Data Sprint 1 dipakai apa adanya; tidak ada pengambilan data ulang.",
            "Ablation hanya memakai P01–P04; P05 (uji beku) tidak dievaluasi dan --final tidak dijalankan.",
            "Satu seed untuk ablation; tiga seed hanya untuk konfigurasi akhir.",
            "ROI resmi hanya satu per kondisi (193 citra), sehingga beberapa sampel berbagi citra yang sama; "
            "ROI per bingkai dipakai untuk uji geser label.",
            "Interval antar bingkai ≈0,998 detik; satu langkah geser ≈1 detik, bukan satu bingkai video 30 fps.",
            "Semua skor berada di dekat peluang acak 0,125; konfigurasi akhir tetap dijalankan tiga seed "
            "sebagai dokumentasi, bukan klaim peningkatan.",
        ],
    }
    h["kesimpulan"] = [kesimpulan_g, kesimpulan_p, split_s["kesimpulan"]]

    keluaran = Path(args.keluaran)
    keluaran.mkdir(parents=True, exist_ok=True)
    (keluaran / "ablasi.json").write_text(
        json.dumps(h, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tulis_markdown(h, keluaran / "ablasi.md")

    print("[5/5] selesai dalam {:.1f} detik".format(time.time() - mulai), flush=True)
    print("Ringkasan:")
    for kalimat in h["kesimpulan"]:
        print(f"- {kalimat}")
    print(f"JSON -> {(keluaran / 'ablasi.json').relative_to(AKAR)}")
    print(f"MD   -> {(keluaran / 'ablasi.md').relative_to(AKAR)}")


if __name__ == "__main__":
    main()
