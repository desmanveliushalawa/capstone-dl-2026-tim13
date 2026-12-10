# Protokol evaluasi tim — Ruang Cerdas 5V (Tim 13)

Dokumen ini adalah **sumber aturan** untuk `src/protokol/data.py`. Setiap aturan di sini
dijalankan oleh kode, bukan hanya ditulis.

Riwayat: disusun Sprint 0, direvisi Sprint 1 (26 November 2026) untuk dataset sesi
18 November dan pemisahan per partisipan, lalu direvisi Sprint 2 (7 Desember 2026)
untuk diagnostik mutu data. Revisi Sprint 2 **menunggu persetujuan pembimbing lewat
pull request**; setelah disetujui, protokol dibekukan kembali.

| Butir | Isi |
|---|---|
| Kasus | Gestur tangan pengendali meja (kamera) — Ruang Cerdas 5 Volt |
| Jenis tugas (`TUGAS`) | klasifikasi 8 kelas gestur statis |
| Target / label | 8 gestur: terbuka, kepalan, jempol atas, jempol bawah, telunjuk, V, OK, telapak turun |
| Sumber data utama | Sesi meja 18 Nov 2026: `data/aktual/gestur_primer.npz` (331 sampel; partisipan P01, P02, P04, P05, P06) |
| Sumber data Sprint 1 (simulasi) | Rekaman web `data/tim13_web-20261118-123656-9367.tar` → `sprint/sprint-1/sesi_simulasi/` (333 sampel) |
| Satuan pemisahan | **partisipan** — satu partisipan hanya boleh ada di satu sisi split |
| Metrik utama | **F1-makro per partisipan** (rerata ± simpangan baku antar-partisipan) |
| Metrik pendukung | akurasi per partisipan, matriks konfusi agregat, ukuran ONNX KB, latensi CPU ms |
| Praproses sama untuk semua model | Buang 1 detik pertama tiap kondisi; 21 landmark MediaPipe (x, y, z); cerminkan x bila tangan kiri; normalisasi pose; standardisasi dengan statistik data latih |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop meja |
| Evaluasi data uji | sekali, oleh Penjaga Data, pada sprint terakhir |
| `data_hash` data aktual | `1eb2c0788c58a99821d9b44aea1f7c48` |
| `data_hash` sesi simulasi | `e5f6a5b0c2789053b1a2f645a5bf3859` |

## 1. Sumber dan bentuk data

1. Pemotong `sprint/sprint-1/meja.py --simulasi jalankan ../rencana/t13-gestur-kamera.yaml`
   membaca tar rekaman **langsung tanpa mengekstrak seluruh citra**.
2. Setiap frame terlihat dianalisis dengan MediaPipe HandLandmarker (mode VIDEO,
   `num_hands=1`, confidence 0,1), menghasilkan 21 titik `(x, y, z)` per frame.
3. Potongan citra tangan (ROI 224×224) disimpan di `sesi_simulasi/roi/` untuk jalur TL.
4. Keluaran sesi: `dataset.npz`, `label.csv`, `sesi.json`, `landmark_mentah.npz`.

### Catatan laju rekaman

Rencana meja menulis interval **0,1 detik/frame**, tetapi metadata rekaman web
(`rekam-web.json`, `kamera.selangMs=1000`) dan indeks `kamera_index/*.csv` menunjukkan
**1 detik/frame** (interval terukur 0,998 detik). Protokol memakai timestamp asli
rekaman, bukan asumsi 0,1 detik. Akibatnya, setelah membuang 1 detik pertama, satu
kondisi 3 detik hanya menyisakan sekitar 1–2 frame pada rekaman web ini. Data aktual
dari komputer meja tetap memakai laju penuh sesuai label sesi.

## 2. Aturan pemotongan (dipakai `data.py`)

1. **Buang 1 detik pertama setiap kondisi.** Slot kondisi berdurasi 3 detik; sampel
   hanya diambil pada `[slot_mulai + 1,0 s, slot_selesai)`.
2. Slot disusun dengan kadens rencana `durasi 3,0 s + jeda 0,5 s = 3,5 s`,
   dijangkarkan mundur dari frame tangan valid terakhir tiap partisipan.
3. Frame tanpa deteksi tangan **tidak diisi dan tidak diinterpolasi**.
4. Jumlah sampel per partisipan boleh berbeda.

## 3. Aturan split (dipakai `data.py`)

1. **Data uji dipisah per partisipan.** Tidak ada partisipan yang muncul di dua sisi
   split sekaligus.
2. Split beku sesi simulasi Sprint 1:
   - latih: `P01, P02, P03`
   - validasi: `P04`
   - uji: `P05` (disisihkan, **belum dievaluasi** pada Sprint 1)
3. Untuk komparasi model dipakai **GroupKFold per partisipan** pada `P01–P04`:
   satu partisipan menjadi lipat uji, partisipan berikutnya menjadi validasi,
   sisanya latih. `P05` tetap menjadi uji akhir yang tidak disentuh.
4. Pemeriksaan kebocoran dijalankan oleh `meja.py --simulasi periksa` dan menulis
   `sprint/sprint-1/hasil/periksa_kebocoran.json`. Pemeriksaan mencakup irisan
   partisipan, irisan kondisi, irisan frame, dan kecocokan statistik normalisasi.
   Status Sprint 1: **82 butir, 0 gagal**.
5. Split acak 10 % pada protokol Sprint 0 **tidak lagi dipakai** karena melanggar
   aturan pemisahan per partisipan.

## 4. Aturan normalisasi (dipakai `data.py`)

1. **Normalisasi dihitung dari data latih saja.** Mean/std di-*fit* pada `X_latih`
   lipat yang sedang dievaluasi, lalu diterapkan ke validasi dan uji.
2. Sebelum standardisasi, setiap sampel dinormalisasi pose:
   - tangan kiri dicerminkan (`x → -x`) agar seragam dengan tangan kanan;
   - titik asal dipindah ke pergelangan tangan (landmark 0);
   - skala dibagi jarak pergelangan → pangkal jari tengah (landmark 9).
3. Normalisasi pose tidak memakai statistik lintas sampel, sehingga aman diterapkan
   sebelum split. Standardisasi mean/std tetap hanya dari data latih.
4. `periksa_kebocoran.json` memverifikasi bahwa mean/std yang dipakai benar-benar sama
   dengan mean/std data latih (toleransi 1e-5).

## 5. Metrik dan pelaporan

1. Metrik utama: **F1-makro per partisipan**, dihitung oleh
   `src/protokol/metrik.py::per_peserta`.
2. Ringkasan: rerata dan simpangan baku F1-makro antar-partisipan (3 seed: 1, 2, 3).
3. Evaluasi baseline Sprint 1 memakai:
   - Random Forest 300 pohon, `class_weight="balanced"`, fitur 210 jarak berpasangan
     dari pose ternormalisasi;
   - MLP PyTorch 2 lapisan tersembunyi (64, 32), dropout, early stopping pada validasi,
     fitur 63 koordinat pose ternormalisasi + standardisasi latih.
4. Data uji akhir hanya boleh dievaluasi **sekali** pada sprint terakhir setelah model
   final dipilih. Sprint 1 hanya melaporkan hasil lintas-partisipan pada `P01–P04` dan
   validasi `P04`.

## 6. Cara menjalankan

```bash
# 1. Potong sesi simulasi (menulis dataset + label + ROI)
python sprint/sprint-1/meja.py --simulasi jalankan sprint/rencana/t13-gestur-kamera.yaml

# 2. Periksa kebocoran partisipan/kondisi/frame + normalisasi
python sprint/sprint-1/meja.py --simulasi periksa sprint/sprint-1/sesi_simulasi

# 3. Evaluasi baseline (F1 per partisipan, GroupKFold)
python sprint/sprint-1/evaluasi_baseline.py
```

Kontrak pemuatan data tetap:

```python
from src.protokol import data
X_train, y_train, X_val, y_val, X_test, y_test = data.muat()
```

## 7. Keterbatasan yang diketahui

1. Rekaman web hanya berisi **5 blok partisipan** dari 8 yang direncanakan.
2. Kode `P01–P05` pada sesi simulasi adalah **urutan blok** rekaman web, bukan
   identitas partisipan terverifikasi. Sesi aktual tim memakai kode P01, P02, P04, P05,
   P06 (P03/P07 frame hitam, P08 tidak terekam). Pemisahan per blok tetap sah karena
   tiap blok adalah orang berbeda.
3. Rekaman web berjarak **1 detik/frame**, sehingga sampel per kondisi sangat sedikit
   dan gerakan cepat tidak terekam.
4. Rekaman web tidak menyertakan `label.csv` sesi; label gestur mengikuti urutan
   rencana. Kesalahan penyelarasan slot mungkin terjadi.
5. F1 lintas-partisipan pada Sprint 1 masih rendah (RF 0,082 ± 0,057; MLP 0,084 ± 0,018).
   Angka ini adalah **verifikasi jalur evaluasi**, bukan hasil final; lihat
   `sprint/sprint-1/LAPORAN.md`.
6. Diagnostik Sprint 2 menunjukkan sinyal gestur tidak terpisah dari acak pada data
   Sprint 1; lihat `sprint/sprint-2/hasil/diagnostik.md` dan bagian 8.

---

## 8. Protokol Sprint 2 — diagnostik mutu data (status L3)

Sprint 2 **tidak** menjawab pertanyaan kasus dengan menyetel hyperparameter.
Pembimbing menetapkan bahwa data Sprint 1 belum menjawab pertanyaan tim: uji geser
label datar, rekaman web tidak selesai, kamera 1 fps untuk kondisi 3 detik, dan semua
jalur model berada di sekitar F1-makro acak. Karena itu fokus Sprint 2 adalah
**menunjukkan dengan kode di mana sinyal hilang** dan menuliskan batas data secara
jujur. Tuning model pada data ini tidak memenuhi DoD A.

### 8.1 Posisi data

1. Data Sprint 2 adalah **data Sprint 1 apa adanya**. Tidak ada pengambilan data ulang.
2. `data_hash` yang dilaporkan seluruh anggota tetap
   `1eb2c0788c58a99821d9b44aea1f7c48`. Semua `results/<nim>/metrics.json` wajib
   memuat nilai itu; kesamaan hash diperiksa oleh `tests/test_hash_anggota.py`.
3. Berkas lokal `data/aktual/gestur_primer.npz` saat ini menghasilkan hash kanonik
   `01ac48653649b59c2590962f3492e9a1` (SHA-256 mentah
   `420d89940149b79193f4a56e5dc5460c`), bukan `1eb2c078…`. Berkas itu berisi 333
   sampel P01–P05 dan identik dengan dataset sesi simulasi. Ini dicatat sebagai batas
   material, bukan ditutupi dengan mengarang data.
4. Hash sesi simulasi yang benar untuk
   `sprint/sprint-1/sesi_simulasi/dataset.npz` adalah
   `e5f6a5b0c2789053b1a2f645a5bf3859`. Nilai lama `2122804488d5d5e95141e832ebed91ed`
   adalah sisa versi berkas lama dan sudah dikoreksi di MANIFEST serta protokol ini.

### 8.2 Diagnostik wajib

Skrip `sprint/sprint-2/diagnostik.py` menjalankan lima pemeriksaan dan menulis
`sprint/sprint-2/hasil/diagnostik.json` + `diagnostik.md`:

1. **Uji geser label.** Label digeser menurut urutan frame di dalam tiap partisipan
   (offset −12…+12), lalu probe sinyal dievaluasi dengan GroupKFold per partisipan.
   Bila label selaras dengan gestur, F1 harus memuncak di offset 0. Pada data Sprint 1
   puncak justru di offset 4 dan F1(0) berada di dalam sebaran acak.
2. **Uji acak label.** Label diacak 100 kali di dalam partisipan; F1 observasi
   dibandingkan dengan sebaran null untuk memperoleh p-value.
3. **Sidik blok/pemasangan.** Mengukur seberapa mudah identitas partisipan diprediksi
   dari fitur (vs peluang acak), membandingkan silhouette partisipan vs gestur, serta
   memeriksa duplikasi baris antara berkas aktual lokal dan sesi simulasi.
4. **Modalitas yang hilang.** Mencatat kunci yang ada/tidak ada di `dataset.npz` dan
   `gestur_primer.npz` (ROI, bbox, timestamp, handedness, sensor).
5. **Mutu rekaman.** Menghitung frame terlihat, interval, kondisi tanpa sampel,
   kondisi ≤ 1 sampel, peserta hilang (termasuk P08), dan persentase frame tanpa tangan
   per taraf lampu.

### 8.3 Aturan split dan uji

1. Aturan split tidak berubah dari Sprint 1: **satuan pemisahan adalah partisipan**;
   satu partisipan hanya boleh ada di satu sisi split.
2. `tests/test_pemisah.py` memeriksa bahwa tidak ada partisipan, kondisi, atau frame
   yang muncul di latih dan validasi sekaligus, baik pada split beku maupun GroupKFold.
3. `tests/test_pemotong.py` memeriksa buang 1 detik pertama, batas akhir eksklusif,
   hanya frame bertangan, batas blok peserta, dan dua slot berurutan tidak beririsan.
4. Data uji `P05` dan evaluasi `--final` **belum disentuh**. Berkas `pred_test_lipat*`
   adalah prediksi GroupKFold per partisipan, bukan evaluasi data uji akhir. Catatan
   historis: lipat `P05` pernah ikut GroupKFold Sprint 1; mulai Sprint 2, `P05` tidak
   dipakai lagi untuk memilih model atau hyperparameter.
5. Seluruh uji dijalankan dengan `pytest` dan harus lolos sebelum cabang diajukan.

### 8.4 Seed dan klaim

1. Sprint 2 tidak menjalankan eksperimen penyetelan hyperparameter. Bila tiga seed
   dijalankan untuk memeriksa kestabilan, hanya pada **satu jalur** (CNN); jalur lain
   tidak di-tuning pada Sprint 2.
2. Hasil Sprint 2 bukan klaim tuning dan bukan hasil final. Angka F1 rendah dibaca
   sebagai bukti bahwa sinyal gestur belum terpisah, bukan sebagai kegagalan model semata.
3. Data uji akhir hanya boleh dievaluasi sekali pada sprint terakhir setelah label
   terverifikasi dan model final dipilih.

### 8.5 Cara menjalankan

```bash
# Sekali saja: pasang dependensi uji
pip install -r requirements-dev.txt

# Diagnostik (menulis JSON + Markdown + log)
python sprint/sprint-2/diagnostik.py

# Uji pemotong, pemisah, dan konsistensi hash
python -m pytest -q
```

### 8.6 DoD Sprint 2

- [x] `PROTOKOL.md` memuat protokol Sprint 2 dan perubahannya dari Sprint 1.
- [x] `pytest` untuk pemotong/pemisah lolos; tidak ada satuan pemisahan yang muncul
      di latih dan validasi sekaligus.
- [x] Semua anggota memakai `data_hash` yang sama
      (`1eb2c0788c58a99821d9b44aea1f7c48` pada 7 `metrics.json`).
- [x] Data uji (`--final`) belum disentuh (`n_test = 0` di semua metrics).
- [x] Laporan `sprint/sprint-2/122450130.md` memuat bukti dan batas data.

### 8.7 Perubahan dari Sprint 1

| Butir | Sprint 1 | Sprint 2 |
|---|---|---|
| Fokus | verifikasi jalur evaluasi + metrik awal | diagnostik mutu data dan letak sinyal hilang |
| Data | sesi 18 Nov + data primer | data Sprint 1 apa adanya, tanpa re-collect |
| Klaim | F1 rendah sebagai verifikasi jalur | F1 rendah sebagai bukti sinyal belum terpisah |
| Seed | 1 seed CNN; 3 seed GroupKFold simulasi | aturan: 3 seed hanya pada satu jalur (CNN), bukan tuning; Sprint 2 tidak menjalankan seed baru |
| Uji | belum ada pytest | `tests/test_pemotong.py`, `test_pemisah.py`, `test_hash_anggota.py` |
| Hash | `1eb2…` dilaporkan | `1eb2…` tetap; hash material lokal diaudit dan batasnya ditulis |
| Hash sesi | `212280…` (stale) | `e5f6a5b0c2789053b1a2f645a5bf3859` |
| Luaran | `metrics.json` + laporan | `diagnostik.json`, `diagnostik.md`, log, laporan Sprint 2 |

### 8.8 Batas Sprint 2

1. Berkas resmi 331 sampel tidak tersedia lokal; angka `1eb2…` belum dapat direproduksi
   ulang tanpa berkas itu.
2. Rekaman hanya berisi 5 blok; P06, P07, dan P08 tidak ada. P08 tidak punya bingkai.
3. Kamera 1 fps untuk kondisi 3 detik: setelah buang 1 detik, 47/240 kondisi tanpa
   sampel dan 101/240 kondisi hanya punya ≤ 1 sampel.
4. Label gestur mengikuti urutan rencana, bukan verifikasi visual per kondisi; uji geser
   label dan uji acak dipakai untuk menunjukkan ketidakselarasan ini.
5. Berkas aktual lokal tidak memuat ROI, bbox, timestamp, handedness, atau sensor;
   sensor suhu/lux hanya ada di label tingkat kondisi dan pintu kosong.
6. Wajah pada citra README/Portofolio harus disamarkan sebelum publikasi.
