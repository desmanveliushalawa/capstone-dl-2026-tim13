"""Pemeriksaan sesi meja uji Tim 13 (panduan metode bagian 8 + pemeriksaan khusus tim).

Menjalankan dua kelompok pemeriksaan:

1. **Umum** — berkas data lengkap, `data_hash` konsisten dengan `data/MANIFEST.json`,
   `data/manifest_sesi.json` konsisten, bentuk dataset, label 0..7, tidak ada baris/
   kondisi ganda, dan tidak ada NaN.
2. **Khusus tim** — setiap partisipan memiliki 48 kondisi (8 gestur x 2 taraf lampu
   x 3 ulangan), total 384 kondisi atau selisihnya tercatat, serta persentase frame
   tanpa deteksi tangan per taraf lampu.

Dua skema label didukung:

* **penyerahan** — `data/label.csv` dari paket sesi: `partisipan`, `gestur` (nama),
  `lampu`, `ulangan`, `t_mulai_host`, `t_selesai_host`, `lux`, `suhu_C`.
* **sesi_simulasi** — `sprint/sprint-1/sesi_simulasi/label.csv`: `peserta`,
  `gestur` (0..7), `slot_mulai`, `slot_selesai`, `n_frame`, `n_sampel`.

Label penyerahan 384 kondisi tidak memuat `n_frame` per kondisi, sehingga persentase
frame tanpa tangan dihitung dari **proxy** sesi 18 November (label + `kamera_index/`
di dalam tar) dan sumbernya dilaporkan eksplisit, tidak dicampur dengan angka sesi
yang sedang diperiksa.

Keluaran mesin ditulis ke `data/hasil_periksa_sesi.json`; ringkasan manusia ada di
`data/CATATAN-SESI.md`.

Contoh:

    python scripts/periksa_sesi.py
    python scripts/periksa_sesi.py --label data/label.csv
    python scripts/periksa_sesi.py --label data/label.csv --tar data/tim13_web-20261118-123656-9367.tar
"""
from __future__ import annotations

import argparse
import bisect
import csv
import glob
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

AKAR = Path(__file__).resolve().parents[1]

MANIFEST_BAWAAN = AKAR / "data" / "MANIFEST.json"
MANIFEST_SESI_BAWAAN = AKAR / "data" / "manifest_sesi.json"
NPZ_BAWAAN = AKAR / "data" / "aktual" / "gestur_primer.npz"
LABEL_PROXY_BAWAAN = AKAR / "sprint" / "sprint-1" / "sesi_simulasi" / "label.csv"
TAR_PROXY_BAWAAN = AKAR / "data" / "tim13_web-20261118-123656-9367.tar"
KELUARAN_BAWAAN = AKAR / "data" / "hasil_periksa_sesi.json"

# Rencana dari sprint/rencana/t13-gestur-kamera.yaml
RENCANA = {
    "partisipan": [f"P{i:02d}" for i in range(1, 9)],
    "gestur": list(range(8)),
    "lampu": [128, 255],
    "ulangan": [1, 2, 3],
    "kondisi_per_blok": 48,
    "total_kondisi": 384,
}

# Nama gestur sesuai urutan rencana (0..7).
GESTUR_NAMA = [
    "Tangan terbuka",
    "Kepalan",
    "Jempol ke atas",
    "Jempol ke bawah",
    "Telunjuk ke atas",
    "Dua jari (V)",
    "Tanda OK",
    "Telapak menghadap kamera lalu turun",
]
GESTUR_INDEX = {nama: i for i, nama in enumerate(GESTUR_NAMA)}
GESTUR_INDEX_KECIL = {nama.lower(): i for i, nama in enumerate(GESTUR_NAMA)}

# Protokol: buang 1 detik pertama tiap kondisi.
BUANG_DETIK = 1.0

# Ambang "berbeda jauh" antar taraf lampu (persentase poin).
AMBANG_LAMPU_PP = 10.0

# Parameter split resmi (src/common/split.py).
SEED_SPLIT = 2026

# Salt khusus untuk sidik paket sesi (bukan dataset primer).
SALT_SESI = b"sesi:meja"

# Kolom logis yang wajib ada, dengan alias skema lama/baru.
WAJIB_LOGIS = {
    "peserta": ("peserta", "partisipan"),
    "gestur": ("gestur",),
    "lampu": ("lampu",),
    "ulangan": ("ulangan",),
    "slot_mulai": ("slot_mulai", "t_mulai_host", "mulai_iso"),
    "slot_selesai": ("slot_selesai", "t_selesai_host"),
}


def sha256_32(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for potongan in iter(lambda: f.read(1 << 20), b""):
            h.update(potongan)
    return h.hexdigest()[:32]


def data_hash_resmi(berkas: list[str]) -> str:
    """data_hash resmi dataset primer: nama + isi (urut nama) + ``split:<SEED>``."""
    h = hashlib.sha256()
    for nama in sorted(berkas):
        h.update(nama.encode("utf-8"))
        h.update((AKAR / nama).read_bytes())
    h.update(f"split:{SEED_SPLIT}".encode("utf-8"))
    return h.hexdigest()[:32]


def data_hash_sesi(entri: list[tuple[str, Path]]) -> str:
    """data_hash paket sesi: nama + isi (urut nama) + ``sesi:meja``."""
    h = hashlib.sha256()
    for nama, jalur in sorted(entri, key=lambda x: x[0]):
        h.update(nama.encode("utf-8"))
        h.update(jalur.read_bytes())
    h.update(SALT_SESI)
    return h.hexdigest()[:32]


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(AKAR)).replace("\\", "/")
    except ValueError:
        return str(path)


def _teks(nilai: Any) -> str:
    return "" if nilai is None else str(nilai).strip()


def _angka(nilai: Any) -> float | None:
    teks = _teks(nilai)
    if not teks:
        return None
    try:
        return float(teks)
    except ValueError:
        return None


def _iso_ke_epoch(nilai: Any) -> float | None:
    teks = _teks(nilai)
    if not teks:
        return None
    try:
        return datetime.fromisoformat(teks).timestamp()
    except ValueError:
        return None


def normalisasi_baris(r: dict[str, str]) -> dict[str, Any]:
    """Samakan skema label penyerahan dan skema sesi simulasi."""
    peserta = _teks(r.get("partisipan")) or _teks(r.get("peserta"))
    gestur_mentah = _teks(r.get("gestur"))
    nama = _teks(r.get("nama_gestur"))

    gi: int | None = None
    if gestur_mentah:
        if gestur_mentah.lstrip("+-").isdigit():
            nilai = int(gestur_mentah)
            gi = nilai if 0 <= nilai < len(GESTUR_NAMA) else None
        else:
            gi = GESTUR_INDEX.get(gestur_mentah)
            if gi is None:
                gi = GESTUR_INDEX_KECIL.get(gestur_mentah.lower())
    if gi is None and nama:
        gi = GESTUR_INDEX_KECIL.get(nama.lower())
    if not nama and gi is not None:
        nama = GESTUR_NAMA[gi]

    lampu = _angka(r.get("lampu"))
    ulangan = _angka(r.get("ulangan"))

    mulai = _angka(r.get("slot_mulai"))
    if mulai is None:
        mulai = _angka(r.get("t_mulai_host"))
    if mulai is None:
        mulai = _iso_ke_epoch(r.get("mulai_iso"))

    selesai = _angka(r.get("slot_selesai"))
    if selesai is None:
        selesai = _angka(r.get("t_selesai_host"))
    if selesai is None:
        selesai = _iso_ke_epoch(r.get("selesai_iso"))

    n_frame = _angka(r.get("n_frame"))
    n_sampel = _angka(r.get("n_sampel"))

    kondisi = _teks(r.get("kondisi"))
    if not kondisi and peserta and lampu is not None and gi is not None and ulangan is not None:
        kondisi = f"{peserta}-L{int(lampu)}-G{gi:02d}-U{int(ulangan):02d}"

    return {
        "peserta": peserta,
        "kondisi": kondisi,
        "gestur": gi,
        "nama_gestur": nama,
        "lampu": int(lampu) if lampu is not None else None,
        "ulangan": int(ulangan) if ulangan is not None else None,
        "slot_mulai": mulai,
        "slot_selesai": selesai,
        "n_frame": int(n_frame) if n_frame is not None else None,
        "n_sampel": int(n_sampel) if n_sampel is not None else None,
        "roi": _teks(r.get("roi")),
        "lux": _angka(r.get("lux")),
        "suhu_C": _angka(r.get("suhu_C")),
        "pintu_awal": _teks(r.get("pintu_awal")),
        "pintu_akhir": _teks(r.get("pintu_akhir")),
        "mentah": r,
    }


def baca_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def baca_label(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    mentah = baca_csv(path)
    kolom = list(mentah[0].keys()) if mentah else []
    return kolom, [normalisasi_baris(r) for r in mentah]


def index_dari_tar(path: Path) -> list[float]:
    """Ambil semua t_host dari ``kamera_index/bagian-*.csv`` di dalam tar."""
    waktu: list[float] = []
    with tarfile.open(path) as tf:
        for anggota in tf.getmembers():
            nama = anggota.name.replace("\\", "/")
            if not (nama.startswith("kamera_index/") and nama.endswith(".csv")):
                continue
            f = tf.extractfile(anggota)
            if f is None:
                continue
            teks = f.read().decode("utf-8-sig")
            for baris in csv.DictReader(teks.splitlines()):
                if baris.get("t_host"):
                    waktu.append(float(baris["t_host"]))
    return sorted(waktu)


def index_dari_folder(folder: Path) -> list[float]:
    waktu: list[float] = []
    for jalur in sorted(glob.glob(str(folder / "*.csv"))):
        with open(jalur, newline="", encoding="utf-8-sig") as f:
            for baris in csv.DictReader(f):
                if baris.get("t_host"):
                    waktu.append(float(baris["t_host"]))
    return sorted(waktu)


def cari_label(eksplisit: str | None) -> tuple[Path | None, str]:
    if eksplisit:
        p = Path(eksplisit)
        return (p if p.exists() else None), ("argumen --label" if p.exists() else "tidak ada")
    kandidat = [
        AKAR / "data" / "label.csv",
        AKAR / "data" / "aktual" / "label.csv",
        AKAR / "sprint" / "sprint-1" / "sesi_simulasi" / "label.csv",
    ]
    for p in kandidat:
        if p.exists():
            return p, rel(p)
    return None, "tidak ada"


def cari_index(eksplisit: str | None) -> tuple[list[float], str]:
    if eksplisit:
        p = Path(eksplisit)
        if p.is_dir():
            return index_dari_folder(p), rel(p)
        if p.suffix.lower() in (".tar", ".tgz", ".gz"):
            return index_dari_tar(p), rel(p)
        return [], f"tidak dikenal: {p}"
    for p in (AKAR / "data" / "kamera_index", AKAR / "data" / "aktual" / "kamera_index"):
        if p.is_dir():
            return index_dari_folder(p), rel(p)
    for p in sorted((AKAR / "data").glob("*.tar")):
        return index_dari_tar(p), rel(p)
    return [], "tidak ada"


class Pemeriksa:
    def __init__(self) -> None:
        self.butir: list[dict[str, Any]] = []

    def cek(self, bagian: str, nama: str, lulus: bool | None, detail: Any = "") -> None:
        status = "tidak_terperiksa" if lulus is None else ("lulus" if lulus else "gagal")
        self.butir.append({"bagian": bagian, "nama": nama, "status": status, "detail": detail})

    def hitung(self, bagian: str) -> tuple[int, int, int]:
        b = [x for x in self.butir if x["bagian"] == bagian]
        return (
            sum(1 for x in b if x["status"] == "lulus"),
            sum(1 for x in b if x["status"] == "gagal"),
            sum(1 for x in b if x["status"] == "tidak_terperiksa"),
        )


def periksa_umum(p: Pemeriksa, manifest_path: Path) -> dict[str, Any]:
    """Pemeriksaan umum (panduan metode bagian 8) pada manifest + berkas data."""
    hasil: dict[str, Any] = {"manifest": rel(manifest_path)}

    ada = manifest_path.exists()
    p.cek("umum", "manifest_ada", ada, rel(manifest_path))
    if not ada:
        return hasil

    try:
        m = json.loads(manifest_path.read_text("utf-8"))
    except Exception as exc:  # noqa: BLE001 - ingin dilaporkan, bukan crash
        p.cek("umum", "manifest_valid_json", False, repr(exc))
        return hasil

    p.cek("umum", "manifest_valid_json", True, "ok")
    berkas = m.get("berkas") if isinstance(m.get("berkas"), list) else []
    p.cek("umum", "manifest_daftar_berkas", bool(berkas), berkas)

    deklarasi = str(m.get("data_hash", ""))
    p.cek(
        "umum", "data_hash_32_hex",
        len(deklarasi) == 32 and all(c in "0123456789abcdef" for c in deklarasi),
        deklarasi,
    )

    hash_berkas: dict[str, str] = {}
    lengkap = True
    for nama in berkas:
        jalur = AKAR / nama
        p.cek("umum", f"berkas_ada:{nama}", jalur.exists(), str(jalur))
        if not jalur.exists():
            lengkap = False
            continue
        hash_berkas[nama] = sha256_32(jalur)

    resmi = None
    if lengkap and berkas:
        try:
            resmi = data_hash_resmi([str(n) for n in berkas])
        except Exception as exc:  # noqa: BLE001
            p.cek("umum", "data_hash_resmi_terhitung", False, repr(exc))

    if resmi is not None:
        p.cek(
            "umum", "hash_cocok", resmi == deklarasi,
            f"hitung={resmi} manifest={deklarasi}" if resmi != deklarasi else f"cocok={resmi}",
        )

    hasil.update({
        "data_hash_manifest": deklarasi,
        "data_hash_resmi_lokal": resmi,
        "hash_berkas": hash_berkas,
    })
    return hasil


def periksa_manifest_sesi(
    p: Pemeriksa, path: Path, manifest_utama: dict[str, Any]
) -> dict[str, Any]:
    """Verifikasi ``data/manifest_sesi.json`` dan blok ``sesi_meja`` di MANIFEST."""
    hasil: dict[str, Any] = {"berkas": rel(path)}

    ada = path.exists()
    p.cek("umum", "manifest_sesi_ada", ada, rel(path))
    if not ada:
        return hasil

    try:
        m = json.loads(path.read_text("utf-8"))
    except Exception as exc:  # noqa: BLE001
        p.cek("umum", "manifest_sesi_valid_json", False, repr(exc))
        return hasil
    p.cek("umum", "manifest_sesi_valid_json", True, "ok")

    daftar = m.get("berkas")
    if not isinstance(daftar, list) or not daftar:
        p.cek("umum", "manifest_sesi_daftar_berkas", False, "kosong/tidak ada")
        return hasil
    p.cek("umum", "manifest_sesi_daftar_berkas", True, f"{len(daftar)} berkas")

    entri: list[tuple[str, Path]] = []
    per_berkas: dict[str, str] = {}
    for item in daftar:
        if isinstance(item, str):
            nama, deklarasi_berkas = item, None
        else:
            nama = _teks(item.get("nama"))
            deklarasi_berkas = item.get("sha256_32")
        jalur = AKAR / nama
        p.cek("umum", f"sesi_berkas_ada:{nama}", jalur.exists(), str(jalur))
        if not jalur.exists():
            continue
        mentah = sha256_32(jalur)
        per_berkas[nama] = mentah
        if deklarasi_berkas is not None:
            p.cek(
                "umum", f"sesi_hash_cocok:{nama}", mentah == deklarasi_berkas,
                f"berkas={mentah} manifest={deklarasi_berkas}",
            )
        entri.append((nama, jalur))

    if not entri:
        return hasil

    resmi = data_hash_sesi(entri)
    deklarasi = str(m.get("data_hash", ""))
    hasil.update({
        "data_hash_manifest_sesi": deklarasi,
        "data_hash_resmi_sesi": resmi,
        "hash_berkas": per_berkas,
    })
    p.cek(
        "umum", "manifest_sesi_hash_32_hex",
        len(deklarasi) == 32 and all(c in "0123456789abcdef" for c in deklarasi),
        deklarasi,
    )
    p.cek(
        "umum", "manifest_sesi_hash_cocok", resmi == deklarasi,
        f"hitung={resmi} manifest={deklarasi}" if resmi != deklarasi else f"cocok={resmi}",
    )

    blok = manifest_utama.get("sesi_meja") if isinstance(manifest_utama.get("sesi_meja"), dict) else {}
    if blok:
        p.cek(
            "umum", "sesi_meja_sama_dengan_manifest_sesi",
            blok.get("data_hash") == deklarasi,
            f"MANIFEST={blok.get('data_hash')} manifest_sesi={deklarasi}",
        )
        daftar_utama = set(blok.get("berkas") or [])
        daftar_sesi = {nama for nama, _ in entri}
        p.cek(
            "umum", "sesi_meja_daftar_berkas_sama",
            daftar_utama == daftar_sesi,
            f"MANIFEST={sorted(daftar_utama)} manifest_sesi={sorted(daftar_sesi)}",
        )
    else:
        p.cek("umum", "sesi_meja_ada_di_manifest", False, "blok sesi_meja tidak ada")

    return hasil


def periksa_hash_anggota(p: Pemeriksa, manifest: dict[str, Any]) -> dict[str, Any]:
    """Cek apakah semua anggota memakai ``data_hash`` yang sama."""
    jalur = sorted((AKAR / "results").glob("*/metrics.json"))
    hasil: dict[str, Any] = {"berkas": [rel(x) for x in jalur]}
    p.cek("umum", "metrics_anggota_ada", bool(jalur), f"{len(jalur)} berkas")
    if not jalur:
        return hasil

    nilai: dict[str, dict[str, Any]] = {}
    for x in jalur:
        try:
            m = json.loads(x.read_text("utf-8"))
        except Exception as exc:  # noqa: BLE001
            p.cek("umum", f"metrics_valid:{rel(x)}", False, repr(exc))
            continue
        nilai[rel(x)] = {
            "data_hash": m.get("data_hash"),
            "model": m.get("model"),
            "seed": m.get("seed"),
        }

    unik = Counter(v["data_hash"] for v in nilai.values())
    hasil["nilai"] = nilai
    hasil["unik"] = dict(unik)
    p.cek(
        "umum", "semua_anggota_satu_data_hash", len(unik) == 1,
        "; ".join(f"{k}={v}" for k, v in sorted(unik.items(), key=lambda x: str(x[0]))),
    )
    kanonik = manifest.get("data_hash")
    p.cek(
        "umum", "metrics_sama_dengan_manifest", set(unik) == {kanonik},
        f"metrics={dict(unik)} manifest={kanonik}",
    )
    return hasil


def periksa_npz(p: Pemeriksa, npz_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    hasil: dict[str, Any] = {"berkas": rel(npz_path)}
    if not npz_path.exists():
        p.cek("umum", "npz_ada", False, rel(npz_path))
        return hasil
    p.cek("umum", "npz_ada", True, rel(npz_path))
    try:
        import numpy as np
    except Exception as exc:  # noqa: BLE001
        p.cek("umum", "numpy_tersedia", False, repr(exc))
        return hasil

    d = np.load(npz_path, allow_pickle=True)
    kunci = sorted(d.keys())
    hasil["kunci"] = kunci
    p.cek("umum", "npz_kunci_X_y", {"X", "y"} <= set(kunci), kunci)
    if "X" not in d or "y" not in d:
        return hasil

    X, y = d["X"], d["y"]
    hasil.update({"bentuk_X": list(X.shape), "bentuk_y": list(y.shape)})
    p.cek("umum", "npz_bentuk_21_3", X.ndim == 3 and X.shape[1:] == (21, 3), list(X.shape))
    p.cek("umum", "npz_panjang_sama", len(X) == len(y), f"X={len(X)} y={len(y)}")
    p.cek(
        "umum", "npz_label_0_7",
        bool(y.size and y.min() >= 0 and y.max() <= 7),
        f"min={int(y.min())} max={int(y.max())}",
    )
    p.cek("umum", "npz_tanpa_nan", bool(np.isfinite(X).all()), "semua nilai hingga")
    hasil["n_sampel"] = int(len(X))
    hasil["distribusi_kelas"] = {str(k): int(v) for k, v in sorted(Counter(int(v) for v in y).items())}

    if "partisipan" in d:
        peserta = [str(x) for x in d["partisipan"]]
        hasil["peserta"] = sorted(set(peserta))
        hasil["sampel_per_peserta"] = dict(sorted(Counter(peserta).items()))
        p.cek("umum", "npz_peserta_tercatat", True, hasil["sampel_per_peserta"])

    n_manifest = manifest.get("n_sampel")
    if n_manifest is not None:
        p.cek(
            "umum", "npz_jumlah_sampel_sesuai_manifest", int(len(X)) == int(n_manifest),
            f"berkas={len(X)} manifest={n_manifest}",
        )
    return hasil


def periksa_label(
    p: Pemeriksa, label_path: Path | None, sumber: str
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    hasil: dict[str, Any] = {"berkas": sumber}
    if label_path is None or not label_path.exists():
        p.cek("khusus", "label_ada", False, sumber)
        return hasil, []

    kolom, baris = baca_label(label_path)
    hasil["kolom"] = kolom
    hasil["n_baris"] = len(baris)
    if "partisipan" in kolom:
        hasil["skema"] = "penyerahan"
    elif "peserta" in kolom:
        hasil["skema"] = "sesi_simulasi"
    else:
        hasil["skema"] = "tidak_dikenal"

    p.cek("khusus", "label_ada", True, sumber)
    p.cek("khusus", "label_tidak_kosong", bool(baris), f"{len(baris)} baris")
    if not baris:
        return hasil, baris

    kurang = [k for k, alias in WAJIB_LOGIS.items() if not any(a in kolom for a in alias)]
    p.cek(
        "khusus", "label_kolom_lengkap", not kurang,
        f"kurang={kurang}" if kurang else f"lengkap ({hasil['skema']})",
    )

    per_peserta = Counter(r["peserta"] for r in baris if r["peserta"])
    hasil["peserta"] = sorted(per_peserta)
    hasil["kondisi_per_peserta"] = dict(sorted(per_peserta.items()))
    hasil["peserta_hilang"] = [x for x in RENCANA["partisipan"] if x not in per_peserta]
    hasil["peserta_tak_direncanakan"] = sorted(set(per_peserta) - set(RENCANA["partisipan"]))

    p.cek(
        "khusus", "peserta_unik", len(per_peserta) > 0,
        f"{len(per_peserta)} peserta: {', '.join(hasil['peserta'])}",
    )
    p.cek(
        "khusus", "setiap_peserta_48_kondisi",
        bool(per_peserta) and all(v == RENCANA["kondisi_per_blok"] for v in per_peserta.values()),
        f"{hasil['kondisi_per_peserta']} (rencana 48 per peserta)",
    )
    p.cek(
        "khusus", "jumlah_peserta_8", len(per_peserta) == 8,
        f"{len(per_peserta)} peserta; hilang {hasil['peserta_hilang']}",
    )

    total = len(baris)
    hasil["total_kondisi"] = total
    hasil["rencana_total_kondisi"] = RENCANA["total_kondisi"]
    hasil["selisih_kondisi"] = RENCANA["total_kondisi"] - total
    p.cek("khusus", "total_kondisi_384", total == RENCANA["total_kondisi"], f"{total} kondisi")
    p.cek(
        "khusus", "selisih_kondisi_tercatat", True,
        f"rencana {RENCANA['total_kondisi']} - tersedia {total} = {hasil['selisih_kondisi']}",
    )

    tak_dikenal = [r for r in baris if r["gestur"] is None]
    gestur = Counter(r["gestur"] for r in baris if r["gestur"] is not None)
    hasil["per_gestur"] = {str(k): v for k, v in sorted(gestur.items())}
    hasil["per_nama_gestur"] = dict(sorted(Counter(r["nama_gestur"] for r in baris if r["nama_gestur"]).items()))
    p.cek(
        "khusus", "gestur_dikenali", not tak_dikenal,
        f"{len(tak_dikenal)} baris tidak dikenal" if tak_dikenal else f"{len(GESTUR_NAMA)} nama",
    )
    p.cek(
        "khusus", "gestur_lengkap_0_sampai_7", set(gestur) == set(RENCANA["gestur"]),
        hasil["per_gestur"],
    )

    lampu = Counter(r["lampu"] for r in baris if r["lampu"] is not None)
    hasil["per_lampu"] = {str(k): v for k, v in sorted(lampu.items())}
    p.cek("khusus", "taraf_lampu_128_dan_255", set(lampu) == set(RENCANA["lampu"]), hasil["per_lampu"])

    ulangan = Counter(r["ulangan"] for r in baris if r["ulangan"] is not None)
    hasil["per_ulangan"] = {str(k): v for k, v in sorted(ulangan.items())}
    p.cek("khusus", "ulangan_1_sampai_3", set(ulangan) == set(RENCANA["ulangan"]), hasil["per_ulangan"])

    kombinasi = Counter((r["peserta"], r["gestur"], r["lampu"], r["ulangan"]) for r in baris)
    ganda = [k for k, v in kombinasi.items() if v > 1]
    hasil["kombinasi_unik"] = len(kombinasi)
    p.cek(
        "khusus", "tidak_ada_kondisi_ganda", not ganda,
        f"{len(ganda)} ganda" if ganda else f"{len(kombinasi)} unik",
    )

    id_kondisi = Counter(r["kondisi"] for r in baris)
    id_kosong = sum(1 for k in id_kondisi if not k)
    id_ganda = [k for k, v in id_kondisi.items() if v > 1 and k]
    p.cek(
        "khusus", "id_kondisi_unik", not id_ganda and id_kosong == 0,
        f"kosong={id_kosong} ganda={len(id_ganda)}",
    )

    slot_ok, urut_ok, tanpa_slot = True, True, 0
    for pes in sorted(per_peserta):
        rentang = []
        for r in baris:
            if r["peserta"] != pes:
                continue
            if r["slot_mulai"] is None or r["slot_selesai"] is None:
                tanpa_slot += 1
                continue
            a, z = r["slot_mulai"], r["slot_selesai"]
            if z <= a:
                slot_ok = False
            rentang.append((a, z, r["kondisi"]))
        rentang.sort()
        for (a1, z1, _k1), (a2, _z2, _k2) in zip(rentang, rentang[1:]):
            if a2 < z1:
                urut_ok = False
    p.cek("khusus", "slot_mulai_sebelum_selesai", slot_ok, "semua slot > 0 detik" if slot_ok else "ada slot <= 0")
    p.cek("khusus", "slot_tidak_tumpang_tindih", urut_ok, "tidak ada irisan" if urut_ok else "ada irisan")
    p.cek("khusus", "slot_lengkap", tanpa_slot == 0, f"{tanpa_slot} baris tanpa slot")
    hasil["kondisi_tanpa_slot"] = tanpa_slot

    # Kondisi yang dikeluarkan: tidak ada satu pun frame/sampel.
    ada_sampel = [r for r in baris if r["n_sampel"] is not None]
    hasil["label_memuat_n_sampel"] = len(ada_sampel) == len(baris)
    if ada_sampel:
        kosong = [r for r in ada_sampel if int(r["n_sampel"] or 0) == 0]
        hasil["kondisi_kosong_total"] = len(kosong)
        hasil["kondisi_kosong_per_peserta"] = dict(sorted(Counter(r["peserta"] for r in kosong).items()))
        hasil["kondisi_kosong_per_lampu"] = dict(sorted(Counter(str(r["lampu"]) for r in kosong).items()))
        hasil["contoh_kondisi_kosong"] = [r["kondisi"] for r in kosong[:10]]
        hasil["jumlah_sampel_total"] = sum(int(r["n_sampel"] or 0) for r in ada_sampel)
        p.cek(
            "khusus", "kondisi_kosong_tercatat", True,
            f"{len(kosong)} kondisi tanpa sampel: {hasil['kondisi_kosong_per_peserta']}",
        )
    else:
        hasil["kondisi_kosong_total"] = None
        hasil["contoh_kondisi_kosong"] = []
        p.cek(
            "khusus", "kondisi_kosong_tercatat", None,
            "label tidak memuat n_sampel; tidak ada kondisi yang dapat dikeluarkan berdasarkan frame",
        )

    lux = [r["lux"] for r in baris if r["lux"] is not None]
    suhu = [r["suhu_C"] for r in baris if r["suhu_C"] is not None]
    hasil["lux_min_max"] = [min(lux), max(lux)] if lux else None
    hasil["suhu_min_max"] = [min(suhu), max(suhu)] if suhu else None
    p.cek("khusus", "lux_terisi", len(lux) == len(baris), f"{len(lux)}/{len(baris)}")
    p.cek("khusus", "suhu_terisi", len(suhu) == len(baris), f"{len(suhu)}/{len(baris)}")

    pintu = [1 if (r["pintu_awal"] and r["pintu_akhir"]) else 0 for r in baris]
    hasil["pintu_terisi"] = sum(pintu)
    p.cek(
        "khusus", "pintu_terisi",
        None if not any(pintu) else all(pintu),
        f"{sum(pintu)}/{len(pintu)} baris berisi pintu_awal & pintu_akhir",
    )

    return hasil, baris


def hitung_lampu(
    baris: list[dict[str, Any]], index: list[float], sumber_index: str, sumber_label: str
) -> dict[str, Any]:
    """Persentase frame tanpa deteksi tangan per taraf lampu untuk satu sumber label."""
    hasil: dict[str, Any] = {
        "sumber_label": sumber_label,
        "sumber_index": sumber_index,
        "n_frame_index": len(index),
        "tersedia": False,
    }
    if not baris:
        hasil["alasan"] = "label kosong"
        return hasil
    if not index:
        hasil["alasan"] = "index frame tidak tersedia"
        return hasil

    stat: dict[str, dict[str, int]] = defaultdict(lambda: {"kandidat": 0, "terdeteksi": 0, "kondisi": 0})
    dipakai = 0
    for r in baris:
        if r["slot_mulai"] is None or r["slot_selesai"] is None:
            continue
        if r["n_frame"] is None:
            continue
        mulai = r["slot_mulai"] + BUANG_DETIK
        akhir = r["slot_selesai"]
        if akhir <= mulai:
            continue
        kandidat = bisect.bisect_left(index, akhir) - bisect.bisect_left(index, mulai)
        terdeteksi = min(int(r["n_frame"]), kandidat)
        d = stat[str(r["lampu"])]
        d["kandidat"] += kandidat
        d["terdeteksi"] += terdeteksi
        d["kondisi"] += 1
        dipakai += 1

    if not stat:
        hasil["alasan"] = "label tidak memuat n_frame per kondisi"
        return hasil

    per_lampu: dict[str, dict[str, Any]] = {}
    for lam in sorted(stat, key=int):
        d = stat[lam]
        hilang = d["kandidat"] - d["terdeteksi"]
        per_lampu[lam] = {
            "kondisi": d["kondisi"],
            "frame_kandidat": d["kandidat"],
            "frame_terdeteksi": d["terdeteksi"],
            "frame_tanpa_tangan": hilang,
            "persen_tanpa_tangan": round(100.0 * hilang / d["kandidat"], 2) if d["kandidat"] else None,
        }

    nilai = [v["persen_tanpa_tangan"] for v in per_lampu.values() if v["persen_tanpa_tangan"] is not None]
    beda = round(max(nilai) - min(nilai), 2) if len(nilai) >= 2 else None
    hasil.update({
        "kondisi_dipakai": dipakai,
        "per_lampu": per_lampu,
        "selisih_persen_pp": beda,
        "ambang_pp": AMBANG_LAMPU_PP,
        "berbeda_jauh": (beda > AMBANG_LAMPU_PP) if beda is not None else None,
        "tersedia": True,
    })
    return hasil


def _ringkas_lampu(d: dict[str, Any]) -> str:
    return "; ".join(
        f"PWM {k}: {v['persen_tanpa_tangan']}% ({v['frame_tanpa_tangan']}/{v['frame_kandidat']})"
        for k, v in d.get("per_lampu", {}).items()
    )


def periksa_lampu(
    p: Pemeriksa,
    baris_utama: list[dict[str, Any]],
    index_utama: list[float],
    sumber_index_utama: str,
    sumber_label_utama: str,
    baris_proxy: list[dict[str, Any]],
    index_proxy: list[float],
    sumber_index_proxy: str,
    sumber_label_proxy: str,
) -> dict[str, Any]:
    """Hitung frame tanpa tangan; utamakan label sesi, jika tidak memuat n_frame pakai proxy."""
    utama = hitung_lampu(baris_utama, index_utama, sumber_index_utama, sumber_label_utama)
    proxy = hitung_lampu(baris_proxy, index_proxy, sumber_index_proxy, sumber_label_proxy)
    hasil: dict[str, Any] = {"utama": utama, "proxy_18nov": proxy, "dipakai": None}

    if utama["tersedia"]:
        hasil["dipakai"] = "utama"
        p.cek("khusus", "persen_tanpa_tangan_per_lampu", True, _ringkas_lampu(utama))
    else:
        p.cek(
            "khusus", "persen_tanpa_tangan_per_lampu", None,
            f"label sesi tidak memuat n_frame per kondisi ({utama.get('alasan', '-')}); lihat proxy",
        )

    if proxy["tersedia"]:
        p.cek(
            "khusus", "proxy_frame_tanpa_tangan_per_lampu", True,
            f"sumber={sumber_label_proxy} | {_ringkas_lampu(proxy)}",
        )
        if hasil["dipakai"] is None:
            hasil["dipakai"] = "proxy_18nov"
    else:
        p.cek(
            "khusus", "proxy_frame_tanpa_tangan_per_lampu", None,
            proxy.get("alasan", "proxy tidak tersedia"),
        )

    if hasil["dipakai"]:
        d = hasil[hasil["dipakai"]]
        beda = d["selisih_persen_pp"]
        if beda is None:
            p.cek("khusus", "selisih_antar_taraf_lampu", None, "butuh dua taraf lampu")
        else:
            jauh = d["berbeda_jauh"]
            p.cek(
                "khusus", "selisih_antar_taraf_lampu", not jauh,
                f"selisih {beda} pp (ambang {AMBANG_LAMPU_PP} pp) -> "
                + ("BERBEDA JAUH, laporkan" if jauh else "tidak berbeda jauh")
                + f"; sumber={hasil['dipakai']}",
            )
    else:
        p.cek("khusus", "selisih_antar_taraf_lampu", None, "tidak ada data frame per lampu")

    return hasil


def periksa_sensor(p: Pemeriksa, n_baris_label: int | None = None) -> dict[str, Any]:
    """CSV sensor meja (bila diserahkan pengelola)."""
    kandidat = sorted(
        set(glob.glob(str(AKAR / "data" / "sensor*.csv")))
        | set(glob.glob(str(AKAR / "data" / "aktual" / "sensor*.csv")))
    )
    if not kandidat:
        p.cek("umum", "csv_sensor_ada", False, "tidak ada data/sensor*.csv")
        return {"berkas": []}

    ringkas = []
    for jalur in kandidat:
        path = Path(jalur)
        try:
            baris = baca_csv(path)
        except Exception as exc:  # noqa: BLE001
            p.cek("umum", f"sensor_terbaca:{path.name}", False, repr(exc))
            continue
        kolom = list(baris[0].keys()) if baris else []
        lux = [_angka(r.get("lux")) for r in baris]
        suhu = [_angka(r.get("suhu_C")) for r in baris]
        pintu = [1 if (_teks(r.get("pintu_awal")) and _teks(r.get("pintu_akhir"))) else 0 for r in baris]
        ringkas.append({
            "berkas": path.name,
            "n_baris": len(baris),
            "kolom": kolom,
            "lux_min_max": [min(x for x in lux if x is not None), max(x for x in lux if x is not None)] if any(x is not None for x in lux) else None,
            "suhu_min_max": [min(x for x in suhu if x is not None), max(x for x in suhu if x is not None)] if any(x is not None for x in suhu) else None,
            "pintu_terisi": sum(pintu),
        })
        p.cek("umum", f"sensor_terbaca:{path.name}", True, f"{len(baris)} baris")
        p.cek(
            "umum", f"sensor_kolom:{path.name}", {"lux", "suhu_C"} <= set(kolom),
            f"kolom={kolom}",
        )
        p.cek(
            "umum", f"sensor_lux_terisi:{path.name}",
            bool(lux) and all(x is not None for x in lux), f"{sum(1 for x in lux if x is not None)}/{len(lux)}",
        )
        p.cek(
            "umum", f"sensor_suhu_terisi:{path.name}",
            bool(suhu) and all(x is not None for x in suhu), f"{sum(1 for x in suhu if x is not None)}/{len(suhu)}",
        )
        if n_baris_label is not None:
            p.cek(
                "umum", f"sensor_baris_sama_label:{path.name}", len(baris) == n_baris_label,
                f"sensor={len(baris)} label={n_baris_label}",
            )
        p.cek(
            "umum", f"sensor_pintu_terisi:{path.name}",
            None if not any(pintu) else all(pintu),
            f"{sum(pintu)}/{len(pintu)} terisi",
        )

    p.cek("umum", "csv_sensor_ada", True, f"{len(ringkas)} berkas")
    return {"berkas": ringkas}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(MANIFEST_BAWAAN))
    ap.add_argument("--manifest-sesi", default=str(MANIFEST_SESI_BAWAAN))
    ap.add_argument("--npz", default=str(NPZ_BAWAAN))
    ap.add_argument("--label", default=None, help="CSV label sesi (bawaan: cari otomatis)")
    ap.add_argument("--label-proxy", default=str(LABEL_PROXY_BAWAAN), help="label proxy untuk frame/lampu")
    ap.add_argument("--index", default=None, help="folder kamera_index/ atau tar rekaman")
    ap.add_argument("--tar", default=None, help="tar rekaman web (untuk hitung frame per lampu)")
    ap.add_argument("--keluaran", default=str(KELUARAN_BAWAAN))
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text("utf-8"))
        except Exception:  # noqa: BLE001
            manifest = {}

    p = Pemeriksa()
    hasil_umum = periksa_umum(p, manifest_path)
    hasil_manifest_sesi = periksa_manifest_sesi(p, Path(args.manifest_sesi), manifest)
    hasil_hash = periksa_hash_anggota(p, manifest)
    hasil_npz = periksa_npz(p, Path(args.npz), manifest)

    label_path, sumber_label = cari_label(args.label)
    hasil_label, baris = periksa_label(p, label_path, sumber_label)
    hasil_sensor = periksa_sensor(p, hasil_label.get("n_baris"))

    index_utama, sumber_index_utama = cari_index(args.index or args.tar)

    label_proxy = Path(args.label_proxy)
    if label_proxy.exists():
        _, baris_proxy = baca_label(label_proxy)
        sumber_label_proxy = rel(label_proxy)
    else:
        baris_proxy, sumber_label_proxy = [], "tidak ada"

    if args.index or args.tar:
        index_proxy, sumber_index_proxy = index_utama, sumber_index_utama
    elif TAR_PROXY_BAWAAN.exists():
        index_proxy, sumber_index_proxy = index_dari_tar(TAR_PROXY_BAWAAN), rel(TAR_PROXY_BAWAAN)
    else:
        index_proxy, sumber_index_proxy = cari_index(None)

    hasil_lampu = periksa_lampu(
        p, baris, index_utama, sumber_index_utama, sumber_label,
        baris_proxy, index_proxy, sumber_index_proxy, sumber_label_proxy,
    )

    lulus_u, gagal_u, na_u = p.hitung("umum")
    lulus_k, gagal_k, na_k = p.hitung("khusus")
    gagal = [x for x in p.butir if x["status"] == "gagal"]

    laporan = {
        "versi": 2,
        "dibuat": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sumber_label": sumber_label,
        "sumber_label_proxy": sumber_label_proxy,
        "sumber_index": sumber_index_utama,
        "sumber_index_proxy": sumber_index_proxy,
        "rencana": RENCANA,
        "umum": hasil_umum,
        "manifest_sesi": hasil_manifest_sesi,
        "hash_anggota": hasil_hash,
        "npz": hasil_npz,
        "sensor": hasil_sensor,
        "label": hasil_label,
        "lampu": hasil_lampu,
        "ringkasan": {
            "umum": {"lulus": lulus_u, "gagal": gagal_u, "tidak_terperiksa": na_u},
            "khusus": {"lulus": lulus_k, "gagal": gagal_k, "tidak_terperiksa": na_k},
            "total_butir": len(p.butir),
            "gagal": [x["nama"] for x in gagal],
        },
        "pemeriksaan": p.butir,
    }

    keluaran = Path(args.keluaran)
    keluaran.parent.mkdir(parents=True, exist_ok=True)
    keluaran.write_text(json.dumps(laporan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"label    : {sumber_label} ({len(baris)} baris)")
    print(f"proxy    : {sumber_label_proxy} ({len(baris_proxy)} baris)")
    print(f"index    : {sumber_index_utama} ({len(index_utama)} frame)")
    print(f"peserta  : {hasil_label.get('peserta', [])}")
    print(
        f"kondisi  : {hasil_label.get('total_kondisi', 0)} / rencana {RENCANA['total_kondisi']} "
        f"(selisih {hasil_label.get('selisih_kondisi', '-')})"
    )
    dipakai = hasil_lampu.get("dipakai")
    if dipakai:
        d = hasil_lampu[dipakai]
        print(f"lampu    : sumber {dipakai} ({d.get('sumber_label')})")
        for lam, v in d.get("per_lampu", {}).items():
            print(
                f"  PWM {lam}: tanpa tangan {v['persen_tanpa_tangan']}% "
                f"({v['frame_tanpa_tangan']}/{v['frame_kandidat']} frame)"
            )
        print(f"  selisih {d.get('selisih_persen_pp')} pp (ambang {AMBANG_LAMPU_PP} pp)")
    else:
        print("lampu    : tidak terhitung")

    sesi = hasil_manifest_sesi
    if sesi.get("data_hash_manifest_sesi"):
        print(
            f"hash sesi: {sesi.get('data_hash_manifest_sesi')} "
            f"(hitung {sesi.get('data_hash_resmi_sesi')})"
        )
    print(f"umum     : {lulus_u} lulus, {gagal_u} gagal, {na_u} tidak terperiksa")
    print(f"khusus   : {lulus_k} lulus, {gagal_k} gagal, {na_k} tidak terperiksa")
    if gagal:
        print("GAGAL    :", ", ".join(x["nama"] for x in gagal))
    print(f"laporan  -> {keluaran}")


if __name__ == "__main__":
    main()
