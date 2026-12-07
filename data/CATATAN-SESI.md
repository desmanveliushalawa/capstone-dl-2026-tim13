# Catatan Sesi — Tim 13

**Kasus:** Gestur tangan pengendali meja (kamera) — Ruang Cerdas 5 Volt
**Tanggal pemeriksaan:** 3 Desember 2026
**Diperiksa oleh:** 122450130 (Bastian Heskia Silaban, Penjaga Data)
**Perkakas:** `scripts/periksa_sesi.py` → `data/hasil_periksa_sesi.json`

> **Ringkas:** Paket sesi yang tersedia di folder adalah **384 kondisi**
> `data/simulasi/sesi-simulasi-20261130-193507/` dengan status **simulasi/dry-run**,
> bukan rekaman aktual. Paket inilah yang diperiksa. `data/label.csv` dan
> `data/sensor_meja.csv` adalah salinan berkas paket; audio dan citra tetap di
> penyimpanan tim dan tidak masuk repo. Hasil: **384/384 kondisi**, **8 partisipan ×
> 48 kondisi**, **0 kondisi dikeluarkan**, dan hash paket sesi `446fff72…` cocok.

## 1. Status kriteria "Selesai bila"

| Kriteria | Status | Keterangan |
|---|---|---|
| Jumlah kondisi sesuai rencana (384) **atau selisihnya tercatat** | **Tercapai** | 384 kondisi tersedia; selisih **0**. Rincian §3. |
| `data/CATATAN-SESI.md` memuat sesi yang dipakai + kondisi yang dikeluarkan + alasan | **Terisi** | Dokumen ini, §2 dan §4. |
| Semua anggota memakai `data_hash` yang sama | **Tercapai untuk metrics** | 7 `results/*/metrics.json` memakai `1eb2c0788c58a99821d9b44aea1f7c48`. Berkas lokal `data/aktual/gestur_primer.npz` belum cocok; dicatat di §7. |

## 2. Sesi yang dipakai

| Butir | Isi |
|---|---|
| Paket sumber | `data/simulasi/sesi-simulasi-20261130-193507/` |
| Slot rencana | Kamis, 12 November 2026, 11.00–12.00 WIB |
| Lokasi | Laboratorium Ruang Cerdas 5 Volt / Ruang Prodi 1 |
| Pengelola meja | Pak Ardika Satria |
| Status | **Simulasi/dry-run**; bukan rekaman aktual |
| Label | `data/label.csv` — 384 baris; `sha256_32 = 56ba1f870b3af9b15ded4a01f86641dc` |
| Sensor | `data/sensor_meja.csv` — 384 baris; `sha256_32 = ad91c01f7c0fbb974220226b6c13f01e` |
| Manifest sesi | `data/manifest_sesi.json`; `data_hash = 446fff72fc1f5520997cad5bd1783810` |
| Audio dan citra | Tidak disimpan di repo; berada di penyimpanan tim |
| Partisipan | P01–P08 |
| Rencana kondisi | 8 partisipan × 8 gestur × 2 taraf lampu × 3 ulangan = **384** |

Nama `data/manifest_sesi.json` dipakai karena Windows tidak membedakan huruf besar/kecil;
berkas `data/manifest.json` akan bentrok dengan `data/MANIFEST.json` milik tim. Blok
`sesi_meja` di `data/MANIFEST.json` merujuk berkas yang sama, sehingga tidak ada
manifest ganda yang saling bertentangan.

## 3. Pemeriksaan khusus tim

### 3.1 Jumlah kondisi per partisipan

| Partisipan | Kondisi | Rencana | Status |
|---|---:|---:|---|
| P01 | 48 | 48 | sesuai |
| P02 | 48 | 48 | sesuai |
| P03 | 48 | 48 | sesuai |
| P04 | 48 | 48 | sesuai |
| P05 | 48 | 48 | sesuai |
| P06 | 48 | 48 | sesuai |
| P07 | 48 | 48 | sesuai |
| P08 | 48 | 48 | sesuai |
| **Total** | **384** | **384** | **selisih 0** |

### 3.2 Sebaran kondisi

| Dimensi | Sebaran | Status |
|---|---|---|
| Gestur | 8 gestur × 48 kondisi = 384 | lengkap |
| Taraf lampu | PWM 128 = 192; PWM 255 = 192 | lengkap |
| Ulangan | ulangan 1 = 128; ulangan 2 = 128; ulangan 3 = 128 | lengkap |
| Kombinasi unik | 384 kombinasi (`partisipan`, `gestur`, `lampu`, `ulangan`) | tidak ada duplikat |
| Urutan `no` | 1–384 | berurutan |
| Lux | 66,7–245,0 | terisi 384/384 |
| Suhu | 22,3–22,7 °C | terisi 384/384 |
| Pintu | `pintu_awal` dan `pintu_akhir` kosong | 0/384 terisi (dicatat, bukan kondisi dikeluarkan) |
| Slot waktu | `t_mulai_host` < `t_selesai_host`; tidak tumpang tindih per partisipan; epoch UTC konsisten dengan `mulai_iso` WIB pada 384/384 baris | valid |

## 4. Kondisi yang dikeluarkan

**Jumlah kondisi dikeluarkan: 0.**

Alasan:

1. Tidak ada baris ganda; 384 kombinasi `partisipan × gestur × lampu × ulangan` seluruhnya unik.
2. Tidak ada partisipan yang hilang; P01–P08 masing-masing memiliki tepat 48 kondisi.
3. Tidak ada kondisi dengan gestur, taraf lampu, atau ulangan yang kosong/tidak dikenal.
4. Semua kondisi memiliki slot waktu yang valid dan tidak tumpang tindih.

Batas yang perlu dicatat: label penyerahan **tidak memuat `n_frame`/`n_sampel` per
kondisi**, sehingga kondisi tidak dapat dikeluarkan berdasarkan “tidak ada frame
terdeteksi”. Karena itu, angka 0 di atas berarti **tidak ada kondisi yang dikeluarkan
berdasarkan kelengkapan label**, bukan klaim bahwa semua kondisi memiliki frame tangan.
Persentase frame tanpa tangan dilaporkan terpisah memakai proxy di §5.

## 5. Persentase frame tanpa deteksi tangan per taraf lampu

Label sesi 384 kondisi tidak memuat `n_frame`, jadi persentase tidak dapat dihitung
langsung dari paket tersebut. Perhitungan memakai **proxy sesi 18 November 2026**:
`sprint/sprint-1/sesi_simulasi/label.csv` (240 kondisi, memiliki `n_frame`) dan
`kamera_index/bagian-*.csv` di dalam
`data/tim13_web-20261118-123656-9367.tar` (1.654 timestamp frame).

Jendela efektif tiap kondisi = `slot_mulai + 1 detik` sampai `slot_selesai` (1 detik
pertama dibuang sebagai fase transisi). Frame kandidat dihitung dari timestamp indeks;
frame terdeteksi = `min(n_frame, kandidat)`.

| Taraf lampu | Kondisi | Frame kandidat | Terdeteksi | Tanpa tangan | Persentase |
|---|---:|---:|---:|---:|---:|
| PWM 128 (sedang) | 120 | 240 | 170 | 70 | **29,17 %** |
| PWM 255 (maksimal) | 120 | 240 | 163 | 77 | **32,08 %** |
| **Total** | **240** | **480** | **333** | **147** | **30,62 %** |

**Selisih antar taraf lampu: 2,91 poin persentase** (ambang laporan 10 pp).
Kesimpulan: **tidak berbeda jauh**. Kedua taraf sama-sama kehilangan sekitar 30 %
frame, konsisten dengan laju rekaman 1 detik/frame yang menyisakan 2 frame per kondisi.

> Keterbatasan: proxy ini berasal dari sesi 18 November (5 partisipan, 240 kondisi),
> bukan dari paket 384 kondisi yang diperiksa. Taraf lampu pada sesi proxy mengikuti
> urutan rencana, bukan hasil pengukuran sensor cahaya. Angka ini dilaporkan sebagai
> proxy dan tidak dicampur dengan status kelengkapan 384 kondisi.

## 6. Pemeriksaan umum (panduan metode bagian 8)

Dijalankan otomatis oleh `python scripts/periksa_sesi.py`. Ringkasan butir:

| Kelompok | Lulus | Gagal | Tidak terperiksa |
|---|---:|---:|---:|
| Umum | 32 | 1 | 1 |
| Khusus tim | 21 | 0 | 3 |

Butir yang **gagal**:

| Butir | Detail |
|---|---|
| `hash_cocok` | `data_hash` resmi lokal `01ac48653649b59c2590962f3492e9a1` ≠ manifest `1eb2c0788c58a99821d9b44aea1f7c48` |

Butir yang **tidak terperiksa** (bukan lulus, bukan gagal):

| Butir | Alasan |
|---|---|
| `persen_tanpa_tangan_per_lampu` (label utama) | `data/label.csv` tidak memuat `n_frame`; dihitung lewat proxy §5 |
| `kondisi_kosong_tercatat` | `data/label.csv` tidak memuat `n_sampel`; tidak ada kondisi yang dapat dikeluarkan berdasarkan frame |
| `pintu_terisi` / `sensor_pintu_terisi:sensor_meja.csv` | `pintu_awal` dan `pintu_akhir` kosong pada 384/384 baris |

Butir yang **lulus** antara lain:

- `data/MANIFEST.json` valid; `data_hash` 32 heksadesimal; berkas yang dicantumkan ada.
- `data/manifest_sesi.json` valid; hash per berkas cocok; `data_hash` sesi
  `446fff72fc1f5520997cad5bd1783810` cocok dengan hasil hitung ulang dan dengan blok
  `sesi_meja` di `data/MANIFEST.json`.
- Dataset primer berbentuk `X[333, 21, 3]` dengan `y` 333 label, label 0–7, tanpa NaN.
- `data/label.csv` terbaca dengan skema penyerahan; 384 baris; 8 partisipan; setiap
  partisipan 48 kondisi; gestur 0–7 lengkap; lampu 128/255 lengkap; ulangan 1–3 lengkap;
  tidak ada kondisi ganda; `id_kondisi` unik; slot waktu valid dan tidak tumpang tindih.
- `data/sensor_meja.csv` terbaca 384 baris (sama dengan label), kolom `lux` dan `suhu_C`
  terisi penuh, dan `data_hash` sesi konsisten.
- Tujuh `results/*/metrics.json` memakai satu `data_hash` yang sama, yaitu
  `1eb2c0788c58a99821d9b44aea1f7c48`.

## 7. `data_hash`

`data_hash` resmi dihitung dengan SHA-256 atas `nama + isi` semua berkas pada
`berkas` (urut nama) ditambah `split:2026`, lalu dipotong 32 heksadesimal
(`src/common/manifest.py`, `src/common/evaluate.py`). Karena ada salt split,
`sha256` mentah satu berkas tidak akan sama dengan `data_hash`; yang dibandingkan
harus hash resmi yang dihitung dengan cara tersebut.

| Objek | Nilai | Status |
|---|---|---|
| `data_hash` kanonik di `data/MANIFEST.json` | `1eb2c0788c58a99821d9b44aea1f7c48` | acuan |
| Hash resmi lokal dari `data/aktual/gestur_primer.npz` | `01ac48653649b59c2590962f3492e9a1` | ❌ beda |
| `sha256` mentah `data/aktual/gestur_primer.npz` | `420d89940149b79193f4a56e5dc5460c` | informasi |
| Hash paket sesi (`label` + `sensor`, salt `sesi:meja`) | `446fff72fc1f5520997cad5bd1783810` | ✅ cocok |
| `sha256_32` `data/label.csv` | `56ba1f870b3af9b15ded4a01f86641dc` | ✅ cocok dengan manifest sesi |
| `sha256_32` `data/sensor_meja.csv` | `ad91c01f7c0fbb974220226b6c13f01e` | ✅ cocok dengan manifest sesi |

`data_hash` pada seluruh `metrics.json`:

| Berkas | Model | `data_hash` |
|---|---|---|
| `results/122450125/metrics.json` | tl | `1eb2c0788c58a99821d9b44aea1f7c48` |
| `results/122450130/metrics.json` | cnn | `1eb2c0788c58a99821d9b44aea1f7c48` |
| `results/123450021/metrics.json` | rnn | `1eb2c0788c58a99821d9b44aea1f7c48` |
| `results/123450032/metrics.json` | trf | `1eb2c0788c58a99821d9b44aea1f7c48` |
| `results/123450114/metrics.json` | ae | `1eb2c0788c58a99821d9b44aea1f7c48` |
| `results/baseline/metrics.json` | baseline | `1eb2c0788c58a99821d9b44aea1f7c48` |
| `results/baseline_rf/metrics.json` | random_forest_joint_angles | `1eb2c0788c58a99821d9b44aea1f7c48` |

**Kesimpulan:** semua metrics anggota (5 NIM) dan dua baseline memakai `data_hash`
yang sama. `data_hash` kanonik tidak diubah. Yang belum cocok adalah **berkas lokal**
`data/aktual/gestur_primer.npz`: hash resmi lokalnya `01ac4865…`, bukan `1eb2c078…`.
Berkas lokal tersebut juga berisi 333 sampel dengan kode P01–P05, sedangkan manifest
merujuk dataset primer 331 sampel (P01, P02, P04, P05, P06). Ini masalah berkas data,
bukan masalah manifest.

## 8. Deskripsi proses pengerjaan

Data sesi diterima pada hari slot. Berkas audio dan citra tidak dimasukkan ke repo
karena berukuran besar dan tidak diperlukan untuk pemeriksaan awal; keduanya tetap di
penyimpanan tim. Berkas yang ditempatkan di `data/` adalah `label.csv`, CSV sensor meja,
dan manifest sesi. Karena hanya paket 384 kondisi `data/simulasi/sesi-simulasi-20261130-193507/`
yang tersedia di folder, paket itu yang dipakai, dengan status dicatat jujur sebagai
simulasi/dry-run. `data/label.csv` dan `data/sensor_meja.csv` disalin dari paket
tersebut, lalu `data/manifest_sesi.json` disusun untuk mencatat daftar berkas, hash
per berkas, jumlah kondisi, dan `data_hash` sesi.

Sidik paket sesi dihitung dengan SHA-256 atas `nama + isi` setiap berkas (urut nama)
ditambah salt `sesi:meja`, lalu dipotong 32 heksadesimal. Blok `sesi_meja` di
`data/MANIFEST.json` diisi dengan hash yang sama agar seluruh anggota dapat memeriksa
paket tanpa menghitung ulang secara manual. `data_hash` kanonik dataset primer tetap
`1eb2c0788c58a99821d9b44aea1f7c48`; nilai ini yang dipakai di `results/<nim>/metrics.json`.

Pemeriksaan umum mengikuti panduan metode bagian 8: validitas manifest, format
`data_hash` 32 heksadesimal, keberadaan berkas, bentuk dataset `[N, 21, 3]`, label 0–7
tanpa NaN, tidak ada baris/kondisi ganda, serta slot waktu yang valid dan tidak tumpang
tindih. Pemeriksaan khusus tim menghitung 48 kondisi per partisipan (8 gestur × 2 taraf
lampu × 3 ulangan) dan total 384 kondisi. Karena label penyerahan tidak memuat
`n_frame`, persentase frame tanpa deteksi tangan per taraf lampu dihitung dari proxy
sesi 18 November dan sumbernya dilabeli eksplisit. Hasilnya dituangkan ke
`data/hasil_periksa_sesi.json` (bukti mesin) dan dokumen ini (laporan naratif). Temuan
yang belum cocok, yaitu hash berkas lokal dan kolom pintu yang kosong, tidak dihapus
tetapi dicatat sebagai bagian dari hasil.

## 9. Cara mengulang pemeriksaan

```bash
# Pemeriksaan standar: label 384 kondisi + proxy lampu 18 Nov
python scripts/periksa_sesi.py

# Menunjuk label dan tar tertentu
python scripts/periksa_sesi.py --label data/label.csv \
  --tar data/tim13_web-20261118-123656-9367.tar
```

Keluaran: `data/hasil_periksa_sesi.json` (semua butir + ringkasan mesin). Ringkasan
manusia ada di dokumen ini.

## 10. Langkah berikutnya

1. **Ganti berkas dataset primer lokal** dengan salinan resmi ber-hash
   `1eb2c0788c58a99821d9b44aea1f7c48` (331 sampel; P01, P02, P04, P05, P06), lalu
   jalankan ulang `python scripts/periksa_sesi.py`. Butir `hash_cocok` akan berubah
   menjadi lulus tanpa mengubah manifest.
2. **Jika rekaman aktual (bukan simulasi) sudah tersedia**, ganti `data/label.csv` dan
   `data/sensor_meja.csv`, perbarui `data/manifest_sesi.json`, lalu jalankan ulang
   pemeriksaan. Status “simulasi/dry-run” di dokumen ini harus ikut diperbarui.
3. **Isi kolom pintu** (`pintu_awal`, `pintu_akhir`) bila datanya tersedia, agar butir
   `pintu_terisi` dapat diperiksa.
4. **Tambahkan `n_frame` per kondisi** pada label sesi agar persentase frame tanpa
   tangan dapat dihitung langsung dari paket 384 kondisi, bukan dari proxy.
