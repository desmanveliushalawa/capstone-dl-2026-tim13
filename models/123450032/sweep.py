"""Ablation, penyetelan, dan tiga seed untuk jalur Transformer (Sprint 2, tiket #24).

    python models/123450032/sweep.py --cepat                 # uji cepat (5 epoch, 1 seed) ~1 menit
    python models/123450032/sweep.py --mode ablasi           # ablation + pembanding RF  (~10 menit)
    python models/123450032/sweep.py --mode tuning           # penyetelan satu-faktor    (~15 menit)
    python models/123450032/sweep.py                         # semuanya

Protokol percobaan (data aktual ``data/aktual/gestur_primer.npz``):
  * S1 (utama): leave-one-participant-out. Tiap partisipan bergantian menjadi data uji, sisanya
    latih; normalisasi dan standarisasi dihitung dari data latih lipat itu saja. Skor satu seed =
    rerata macro-F1 antar-partisipan (metrik utama protokol). Skor akhir = rerata +- simpangan baku
    (ddof=1) dari seed.
  * S0 (hanya untuk ablation split): split acak 10 % seed 2026, sama dengan ``data.muat_aktual()``.
Tidak menyentuh results/<nim>/metrics.json (itu hanya dari run.py / run_all.py).
Hasil: results/<nim>/ablasi/hasil.json dan ringkasan.md (hasil lama digabung, bukan ditimpa).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.common import evaluate, manifest, split  # noqa: E402
from src.protokol import data  # noqa: E402

_spec = importlib.util.spec_from_file_location("trf_run", Path(__file__).with_name("run.py"))
trf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(trf)
NIM = trf.NIM
ACAK = 1 / 8  # tebakan acak untuk 8 kelas

# nama: (keterangan, perubahan HP, mode split)
ABLASI = {
    "dasar": ("Konfigurasi resmi: CLS, dengan embedding posisi, 2 lapis, d_model 32", {}, "S1"),
    "A1_mean": ("Ablation 1: mean pooling (tanpa token CLS)", {"pooling": "mean"}, "S1"),
    "A2_tanpa_pos": ("Ablation 2: tanpa embedding posisi", {"pos": False}, "S1"),
    "A3_norm_pose": ("Ablation 3 (opsional): normalisasi pose (cermin, pergelangan, skala)", {"norm_pose": True}, "S1"),
    "A4_split_acak": ("Ablation 4: split acak 10 % (S0), bukan per partisipan", {}, "S0"),
    "RF": ("Pembanding non-DL: Random Forest + sudut sendi (seed 2026)", None, "S1"),
}
TUNING = {
    "T_d16": ("d_model 16", {"d_model": 16}, "S1"),
    "T_d64": ("d_model 64", {"d_model": 64}, "S1"),
    "T_L1": ("1 lapis encoder", {"layers": 1}, "S1"),
    "T_L3": ("3 lapis encoder", {"layers": 3}, "S1"),
    "T_do02": ("dropout 0,2", {"dropout": 0.2}, "S1"),
    "T_do03": ("dropout 0,3", {"dropout": 0.3}, "S1"),
    "T_lr1e-3": ("learning rate 1e-3", {"lr": 1e-3}, "S1"),
    "T_lr5e-3": ("learning rate 5e-3", {"lr": 5e-3}, "S1"),
}


def periksa_hash() -> None:
    """Bandingkan data_hash data lokal dengan data/MANIFEST.json (harus sama agar hasil sah)."""
    try:
        resmi = manifest.baca().get("data_hash")
        lokal = manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())
    except Exception as e:  # noqa: BLE001
        print(f"! data_hash tidak bisa diperiksa: {e!r}")
        return
    if resmi and lokal != resmi:
        print(f"!! PERINGATAN: data_hash lokal {lokal} BEDA dari MANIFEST {resmi}. "
              "Data di laptop ini bukan versi resmi tim; hasil sweep tidak sah untuk dilaporkan.")
    else:
        print(f"data_hash {lokal} (cocok dengan MANIFEST)" if resmi else f"data_hash {lokal} (MANIFEST tanpa data_hash)")


def muat_aktual():
    if not data.BERKAS_AKTUAL.exists():
        raise SystemExit(f"{data.BERKAS_AKTUAL} tidak ada; sweep memakai data aktual.")
    d = np.load(data.BERKAS_AKTUAL)
    return np.asarray(d["X"], np.float32), np.asarray(d["y"]).astype(np.int64), np.asarray(d["partisipan"]).astype(str)


def lipatan(X, y, part, mode: str):
    """Hasilkan (nama_lipat, idx_latih, idx_uji)."""
    if mode == "S0":
        tr, va = split.indeks(len(X), porsi_val=0.1, seed=split.SEED_SPLIT)
        yield "acak10", tr, va
        return
    for p in sorted(set(part.tolist())):
        uji = np.where(part == p)[0]
        yield p, np.where(part != p)[0], uji


def fitur_rf():
    """Fitur RF tim (scripts/baseline_rf.py) bila ada; jika tidak, koordinat mentah."""
    path = AKAR / "scripts" / "baseline_rf.py"
    try:
        spec = importlib.util.spec_from_file_location("baseline_rf", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.ekstraksi_fitur_tangan, "fitur sudut sendi tim (93 fitur)"
    except Exception as e:  # noqa: BLE001
        print(f"  ! scripts/baseline_rf.py tidak bisa dipakai ({e!r}); RF memakai 63 koordinat mentah")
        return (lambda X: np.asarray(X).reshape(len(X), -1)), "koordinat mentah (fitur tim tidak termuat)"


def jalankan_rf(X, y, part):
    from sklearn.ensemble import RandomForestClassifier

    ekstrak, ket = fitur_rf()
    folds = []
    t0 = time.time()
    for nama, tr, te in lipatan(X, y, part, "S1"):
        rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=split.SEED_SPLIT, n_jobs=-1)
        rf.fit(ekstrak(X[tr]), y[tr])
        m = evaluate.metrik_klasifikasi(y[te], rf.predict(ekstrak(X[te])))
        folds.append({"lipat": nama, "n": int(len(te)), "acc": m["acc"], "macro_f1": m["macro_f1"]})
    durasi = time.time() - t0
    run = {"seed": split.SEED_SPLIT, "folds": folds, "f1": float(np.mean([f["macro_f1"] for f in folds])),
           "acc": float(np.mean([f["acc"] for f in folds])), "durasi": durasi}
    return {"keterangan": ABLASI["RF"][0] + f" [{ket}]", "split": "S1", "perubahan": {}, "parameter": None, "runs": [run]}


def jalankan_dl(nama, ket, ubah, mode, X, y, part, seeds, epoch):
    hp = dict(trf.HP)
    hp.update(ubah)
    if epoch is not None:
        hp["epoch"] = epoch
    runs, n_param = [], None
    for seed in seeds:
        folds, t0 = [], time.time()
        for lip, tr, te in lipatan(X, y, part, mode):
            Xtr, Xte = trf.siapkan(hp, X[tr], X[te])
            (pred,), _, n_param = trf.latih_prediksi(hp, Xtr, y[tr], [Xte], seed)
            m = evaluate.metrik_klasifikasi(y[te], pred)
            folds.append({"lipat": lip, "n": int(len(te)), "acc": m["acc"], "macro_f1": m["macro_f1"]})
        run = {"seed": seed, "folds": folds, "f1": float(np.mean([f["macro_f1"] for f in folds])),
               "acc": float(np.mean([f["acc"] for f in folds])), "durasi": time.time() - t0}
        runs.append(run)
        print(f"  {nama} seed {seed}: F1 {run['f1']:.4f}  acc {run['acc']:.4f}  ({run['durasi']:.0f} s)", flush=True)
    return {"keterangan": ket, "split": mode, "perubahan": ubah, "parameter": n_param, "runs": runs}


def ringkas(hasil: dict) -> dict:
    f1 = np.array([r["f1"] for r in hasil["runs"]])
    acc = np.array([r["acc"] for r in hasil["runs"]])
    sd = lambda a: float(a.std(ddof=1)) if len(a) > 1 else 0.0  # noqa: E731
    return {"f1_mean": float(f1.mean()), "f1_std": sd(f1), "acc_mean": float(acc.mean()), "acc_std": sd(acc),
            "durasi": float(np.mean([r["durasi"] for r in hasil["runs"]])), "n_seed": len(f1)}


def per_partisipan(hasil: dict) -> dict:
    kumpul: dict[str, list[float]] = {}
    for r in hasil["runs"]:
        for f in r["folds"]:
            kumpul.setdefault(f["lipat"], []).append(f["macro_f1"])
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0) for k, v in sorted(kumpul.items())}


def tulis_ringkasan(semua: dict, out: Path, meta: dict) -> str:
    dasar = ringkas(semua["dasar|S1"]) if "dasar|S1" in semua else None

    def baris(kunci):
        h = semua[kunci]
        r = ringkas(h)
        selisih = "—"
        if dasar and kunci != "dasar|S1" and h["split"] == "S1":
            d = r["f1_mean"] - dasar["f1_mean"]
            besar = r["n_seed"] > 1 and abs(d) > max(r["f1_std"], dasar["f1_std"])
            selisih = f"{d:+.4f}" + (" *" if besar else "")
        par = h["parameter"] if h["parameter"] is not None else "—"
        nama = kunci.split("|")[0]
        return (f"| {nama} | {h['keterangan']} | {r['f1_mean']:.4f} ± {r['f1_std']:.4f} | "
                f"{r['acc_mean']:.4f} ± {r['acc_std']:.4f} | {selisih} | {r['n_seed']} | {par} | {r['durasi']:.0f} |")

    kop = ("| Kode | Konfigurasi | macro-F1 antar-partisipan | acc | Δ F1 vs dasar | seed | parameter | durasi/seed (s) |\n"
           "|---|---|---|---|---|---|---|---|")
    bag = [f"# Ringkasan sweep Transformer {NIM} ({meta['waktu']})", "",
           f"Data: `data/aktual/gestur_primer.npz`, {meta['n']} sampel, partisipan {meta['partisipan']}. "
           f"Tebakan acak 8 kelas = {ACAK:.3f}. Rerata ± simpangan baku (ddof=1) antar seed; `*` = |Δ| lebih besar "
           "dari simpangan baku kedua konfigurasi (indikasi kasar, bukan uji signifikansi).", ""]
    abl = [k for k in semua if k.split("|")[0] in ABLASI]
    tun = [k for k in semua if k.split("|")[0] in TUNING or k == "dasar|S1"]
    if abl:
        bag += ["## Ablation", "", kop] + [baris(k) for k in ABLASI_URUT if k in abl] + [""]
    if any(k.split("|")[0] in TUNING for k in semua):
        bag += ["## Pencarian hyperparameter (satu faktor per percobaan, S1)", "", kop]
        bag += [baris(k) for k in TUNING_URUT if k in tun] + [""]
    # F1 per partisipan
    kunci_pp = [k for k in ["dasar|S1", "RF|S1"] if k in semua]
    if kunci_pp:
        pp = {k: per_partisipan(semua[k]) for k in kunci_pp}
        parts = sorted({p for v in pp.values() for p in v})
        bag += ["## F1 per partisipan (S1, rerata ± simpangan baku antar seed)", "",
                "| Model | " + " | ".join(parts) + " | rerata ± std antar-partisipan |", "|---|" + "---|" * (len(parts) + 1)]
        for k in kunci_pp:
            sel = [pp[k][p] for p in parts]
            rata = np.array([m for m, _ in sel])
            bag.append(f"| {k.split('|')[0]} | " + " | ".join(f"{m:.3f} ± {s:.3f}" for m, s in sel)
                       + f" | {rata.mean():.3f} ± {rata.std(ddof=1):.3f} |")
        n_per = {f["lipat"]: f["n"] for f in semua[kunci_pp[0]]["runs"][0]["folds"]}
        bag += ["", "Jumlah sampel uji per partisipan: " + ", ".join(f"{p} = {n_per[p]}" for p in parts), ""]
    # rekomendasi
    kand = [k for k in semua if k.split("|")[0] == "dasar" or k.split("|")[0] in TUNING]
    if dasar and len(kand) > 1:
        terbaik = max(kand, key=lambda k: ringkas(semua[k])["f1_mean"])
        r = ringkas(semua[terbaik])
        if terbaik == "dasar|S1" or r["n_seed"] < 2 or r["f1_mean"] - dasar["f1_mean"] <= max(r["f1_std"], dasar["f1_std"]):
            kal = ("Tidak ada konfigurasi penyetelan yang unggul di luar derau antar seed; "
                   "pertahankan konfigurasi dasar (resmi).")
            if r["n_seed"] < 2:
                kal += " (Dengan 1 seed, tidak ada rekomendasi.)"
            bag += ["## Rekomendasi", "", kal]
        else:
            bag += ["## Rekomendasi", "", f"Terbaik: `{terbaik.split('|')[0]}` ({semua[terbaik]['keterangan']}), "
                    f"F1 {r['f1_mean']:.4f} vs dasar {dasar['f1_mean']:.4f}. Ubah `HP` di run.py sesuai konfigurasi itu, "
                    "lalu `python run_all.py --seeds 1 2 3 --hanya 123450032`."]
        bag.append("")
    bag += ["Catatan: pemilihan konfigurasi dan pelaporan memakai lipatan yang sama, jadi angka terbaik cenderung optimistis; "
            "data sangat kecil, sehingga selisih kecil tidak bermakna."]
    teks = "\n".join(bag) + "\n"
    (out / "ringkasan.md").write_text(teks, encoding="utf-8")
    return teks


ABLASI_URUT = [f"{k}|{v[2]}" for k, v in ABLASI.items()]
TUNING_URUT = ["dasar|S1"] + [f"{k}|{v[2]}" for k, v in TUNING.items()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["ablasi", "tuning", "semua"], default="semua")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--konfig", nargs="*", default=None, help="hanya kode ini, mis. dasar A1_mean")
    ap.add_argument("--cepat", action="store_true", help="uji alur: 5 epoch, 1 seed, hasil ke ablasi_cepat/")
    a = ap.parse_args()

    periksa_hash()
    X, y, part = muat_aktual()
    ids = sorted(set(part.tolist()))
    print(f"data aktual: {len(X)} sampel, partisipan {ids}, jumlah per partisipan "
          f"{ {p: int((part == p).sum()) for p in ids} }")
    print(f"landmark 0 (pergelangan): rerata |nilai| = {np.abs(X[:, 0, :]).mean():.4f} "
          f"({'tampaknya sudah dinormalisasi' if np.abs(X[:, 0, :]).mean() < 1e-6 else 'koordinat mentah, belum berpusat di pergelangan'})")
    seeds, epoch = ([1], 5) if a.cepat else (a.seeds, None)
    out = AKAR / "results" / NIM / ("ablasi_cepat" if a.cepat else "ablasi")
    out.mkdir(parents=True, exist_ok=True)
    berkas = out / "hasil.json"
    semua = json.loads(berkas.read_text("utf-8")) if berkas.exists() else {}

    rencana = {}
    if a.mode in ("ablasi", "semua"):
        rencana.update(ABLASI)
    if a.mode in ("tuning", "semua"):
        rencana.update(TUNING)
    if a.mode == "tuning":
        rencana = {"dasar": ABLASI["dasar"], **rencana}
    if a.konfig:
        rencana = {k: v for k, v in {**ABLASI, **TUNING}.items() if k in a.konfig}
    total = len(rencana)
    t0 = time.time()
    for i, (nama, (ket, ubah, mode)) in enumerate(rencana.items(), 1):
        print(f"[{i}/{total}] {nama}: {ket}", flush=True)
        hasil = jalankan_rf(X, y, part) if nama == "RF" else jalankan_dl(nama, ket, ubah, mode, X, y, part, seeds, epoch)
        semua[f"{nama}|{mode}"] = hasil
        berkas.write_text(json.dumps(semua, indent=1, ensure_ascii=False), encoding="utf-8")   # simpan tiap konfigurasi
    meta = {"waktu": datetime.now().strftime("%Y-%m-%d %H:%M"), "n": len(X), "partisipan": ", ".join(ids)}
    print()
    print(tulis_ringkasan(semua, out, meta))
    print(f"selesai dalam {(time.time() - t0) / 60:.1f} menit -> {berkas.relative_to(AKAR)} dan ringkasan.md")


if __name__ == "__main__":
    main()