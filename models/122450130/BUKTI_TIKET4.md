# Bukti Tiket #4 — Pemotong Jendela Sesi Simulasi & Finalisasi PROTOKOL.md

**Pemilik:** Bastian Heskia Silaban (`122450130`) — Penjaga Data & Evaluasi
**Tanggal:** 30 November 2026
**Lokasi hasil:** `models/122450130/`
**Status:** Selesai — **82 butir pemeriksaan, 0 gagal (LULUS)**

---

## 1. Deskripsi tugas

> Menyusun pemotong jendela sesi simulasi (`meja.py`, modul pemotong) dan
> memfinalisasi aturan `PROTOKOL.md` + pemeriksaan kebocoran 82 butir (0 gagal)
> pada `sesi_simulasi` (`hash 2122804488d5d5e95141e832ebed91ed`).

## 2. Yang dikerjakan

1. **Pemotong jendela sesi simulasi**
   - `models/122450130/meja.py` — CLI `jalankan` / `periksa` / `ringkas`.
   - `models/122450130/pemotong/` — modul `rencana`, `rekaman`, `deteksi`,
     `potong`, `periksa`.
   - Logika pemotongan & pemeriksaan **identik** dengan sumber kanonik
     `sprint/sprint-1/pemotong/` (SHA-256 keenam berkas sama). Yang diubah pada
     `meja.py` hanya lokasi keluaran/fallback rencana, tampilan folder relatif,
     dan penambahan laporan Markdown pada `periksa`.

2. **Finalisasi aturan PROTOKOL.md**
   - `models/122450130/PROTOKOL.md` — salinan final Sprint 1, memuat seluruh
     aturan pemotongan, split per partisipan, normalisasi dari data latih,
     metrik F1-makro per partisipan, dan bagian **§8 Finalisasi & bukti verifikasi**.
   - Dokumen kanonik `src/protokol/PROTOKOL.md` tidak diubah.

3. **Pemeriksaan kebocoran pada `sesi_simulasi`**
   - Dijalankan ulang dari folder anggota pada salinan sesi.
   - Hasil: **82 butir, 0 gagal, LULUS**, `hash_dataset` sama
     (`2122804488d5d5e95141e832ebed91ed`).

## 3. Struktur hasil

```text
models/122450130/
├── meja.py                          # CLI pemotong (salinan kerja)
├── pemotong/                        # modul pemotong (identik dengan sprint/sprint-1)
│   ├── __init__.py
│   ├── rencana.py                   # baca YAML + susun 48 kondisi/peserta
│   ├── rekaman.py                   # baca tar, indeks waktu, profil gerak, batas blok
│   ├── deteksi.py                   # MediaPipe HandLandmarker + ROI 224x224
│   ├── potong.py                    # potong kondisi, buang 1 detik pertama, tulis dataset
│   └── periksa.py                   # 82 pemeriksaan kebocoran + normalisasi
├── PROTOKOL.md                      # aturan final Sprint 1
├── BUKTI_TIKET4.md                  # laporan ini
├── models_mediapipe/
│   └── hand_landmarker.task         # model MediaPipe untuk `jalankan` (offline)
└── hasil_pemotong/
    ├── sesi_simulasi/               # snapshot sesi (dataset, label, sesi.json, 193 ROI)
    ├── periksa_kebocoran.json       # bukti mesin: 82 butir, 0 gagal
    ├── periksa_kebocoran.md         # bukti manusia: tabel 82 butir
    ├── ringkasan_verifikasi.json    # ringkasan hash, split, jumlah sampel
    ├── MANIFEST_BERKAS.json         # SHA-256 setiap berkas sesi
    ├── verifikasi.log               # keluaran terminal `periksa`
    ├── verifikasi_akhir.log         # 51 cek akhir (berkas, hash, manifest, CLI)
    ├── uji_jalankan.log             # keluaran uji regenerasi penuh dari tar
    ├── uji_jalankan_ringkas.json    # hash hasil regenerasi vs sesi simpanan
    ├── bukti_muat.log               # keluaran `data.muat()`
    └── ringkas.log                  # keluaran `ringkas`
```

## 4. Cara memverifikasi

```bash
# Dari akar repo, tanpa push/pull/PR
python models/122450130/meja.py --simulasi periksa
# -> hash_dataset: 2122804488d5d5e95141e832ebed91ed
# -> Pemeriksaan : 82 butir, 0 gagal
# -> LULUS

python models/122450130/meja.py --simulasi ringkas
python -c "from src.protokol import data; Xtr,ytr,Xva,yva,Xte,yte=data.muat(); print(Xtr.shape, Xva.shape, Xte.shape)"
```

Bila ingin menjalankan ulang pemotongan dari tar (langkah opsional), sediakan
`data/tim13_web-20261118-123656-9367.tar`. Model MediaPipe sudah disalin ke
`models/122450130/models_mediapipe/hand_landmarker.task`, sehingga tidak perlu
mengunduh ulang:

```bash
python models/122450130/meja.py --simulasi jalankan sprint/rencana/t13-gestur-kamera.yaml
```

## 5. Hasil verifikasi

| Butir | Nilai |
|---|---|
| Folder sesi | `models/122450130/hasil_pemotong/sesi_simulasi` |
| `hash_dataset` (SHA-256 32 hex) | `2122804488d5d5e95141e832ebed91ed` |
| SHA-256 penuh `dataset.npz` | `2122804488d5d5e95141e832ebed91ed9c03451915c47e89bd6c9a56dabb94cb` |
| Jumlah sampel | 333 |
| Peserta | P01, P02, P03, P04, P05 |
| Sampel per peserta | P01=45, P02=39, P03=82, P04=83, P05=84 |
| Kondisi terisi | 193 / 240 |
| Frame rekaman | 1.670 frame; 1.049 terlihat; interval terukur 0,9981 s |
| ROI 224×224 | 193 berkas |
| Split beku | latih P01–P03 (166) / validasi P04 (83) / uji P05 (84) |
| Butir pemeriksaan | **82** |
| Butir gagal | **0** |
| Status | **LULUS** |
| Uji regenerasi penuh dari tar | hash **sama** (`2122804488d5d5e95141e832ebed91ed`), 333 sampel, 82/0 |

Uji `jalankan` penuh juga dilakukan ke folder sementara (bukan menimpa sesi
simpanan), **tanpa cache landmark** agar ekstraksi MediaPipe benar-benar diulang.
Pemotong membaca 1.670 frame, mendeteksi 5 blok (batas `0, 240, 440, 633, 847, 1049`),
mengekstraksi 1.049 frame terlihat, dan menghasilkan `dataset.npz` yang
**byte-identik** dengan sesi simpanan. Ringkasan:
`hasil_pemotong/uji_jalankan_ringkas.json`; log: `hasil_pemotong/uji_jalankan.log`.

### Bukti `data.muat()` (`PROTOKOL_SUMBER=simulasi`)

```text
sumber simulasi
X_train (166, 21, 3) float32 y_train (166,) kelas [0, 1, 2, 3, 4, 5, 6, 7]
X_val   (83, 21, 3)  y_val   (83,)
X_test  (84, 21, 3)  y_test  (84,)
split: latih ['P01','P02','P03'] / validasi ['P04'] / uji ['P05']
```

## 6. Rincian 82 butir pemeriksaan

| Kelompok | Jumlah | Isi |
|---|---:|---|
| Global | 4 | minimal 3 peserta; label 0–7; tidak ada frame ganda; satu kondisi satu peserta |
| Split beku + 5 lipat (P01–P05) | 6 × 13 = 78 | 3 irisan peserta + 3 irisan kondisi + 3 irisan frame + `mean_dari_latih` + `std_dari_latih` + normalisasi validasi + normalisasi uji |
| **Total** | **82** | **0 gagal** |

Ringkasan split yang diperiksa:

| Mode | Latih | Validasi | Uji |
|---|---|---|---|
| beku | P01, P02, P03 (166) | P04 (83) | P05 (84) |
| lipat-P01 | P03, P04, P05 (249) | P02 (39) | P01 (45) |
| lipat-P02 | P01, P04, P05 (212) | P03 (82) | P02 (39) |
| lipat-P03 | P01, P02, P05 (168) | P04 (83) | P03 (82) |
| lipat-P04 | P01, P02, P03 (166) | P05 (84) | P04 (83) |
| lipat-P05 | P02, P03, P04 (204) | P01 (45) | P05 (84) |

## 7. Catatan penting

- Penghitungan `hash_dataset` adalah `sha256(dataset.npz)[:32]`, sehingga
  `2122804488d5d5e95141e832ebed91ed` dapat diverifikasi ulang lewat
  `MANIFEST_BERKAS.json`.
- Salinan `pemotong/` **byte-identik** dengan `sprint/sprint-1/pemotong/`.
  Perbedaan hanya pada `meja.py`: lokasi keluaran bawaan diarahkan ke
  `models/122450130/hasil_pemotong/`, tampilan folder dibuat relatif, dan
  `periksa` juga menulis `periksa_kebocoran.md`.
- Model MediaPipe disalin ke `models/122450130/models_mediapipe/hand_landmarker.task`
  (7,8 MB) agar `jalankan` bisa dipakai offline tanpa unduh ulang.
- Sesi simulasi berisi 5 blok dari 8 peserta yang direncanakan; P06–P08 tidak
  terekam pada tar web. Kode P01–P05 adalah urutan blok, bukan identitas
  partisipan terverifikasi (lihat `PROTOKOL.md` §7).
- P05 tetap disisihkan sebagai uji akhir dan belum dievaluasi pada Sprint 1.
- Cek akhir otomatis (`hasil_pemotong/verifikasi_akhir.log`) memeriksa 51 hal:
  keberadaan berkas, hash dataset, kecocokan `MANIFEST_BERKAS.json`, isi laporan
  82/0, reproduksibilitas `jalankan`, kesamaan modul pemotong dengan sumber
  kanonik, frasa wajib di `PROTOKOL.md`, dan keluaran CLI. Hasil: **SEMUA LULUS**.
- **Tidak ada** operasi `git push`, `git pull`, atau pembuatan pull request.
  Seluruh hasil baru berada di `models/122450130/`; berkas kanonik di
  `sprint/sprint-1/` dan `src/protokol/` dibiarkan apa adanya untuk diperiksa.
