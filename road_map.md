# MASTER ROADMAP CAPSTONE DEEP LEARNING: RUANG CERDAS 5 VOLT
**Tim 13 — Kelas Deep Learning (ITERA)**
*Dosen Pembimbing: Ahmad Luky Ramdani*

---

## 📌 1. Identitas Proyek & Struktur Tim

* **Kasus:** Gestur tangan pengendali meja (kamera) — *Ruang Cerdas 5 Volt*
* **Tugas Pokok:** Klasifikasi 8 gestur statis dari 21 titik tangan MediaPipe ($x, y, z = 63$ fitur) + potongan citra tangan, dengan batas ukuran/latensi rendah untuk dipasang di CPU laptop meja uji.
* **8 Kelas Gestur:**
  1. `0`: Tangan terbuka
  2. `1`: Kepalan
  3. `2`: Jempol ke atas
  4. `3`: Jempol ke bawah
  5. `4`: Telunjuk ke atas
  6. `5`: Dua jari (V)
  7. `6`: Tanda OK
  8. `7`: Telapak menghadap kamera lalu turun

### Pembagian Peran Anggota Tim 13:
| No | Anggota | NIM | Komponen Model | Tugas Sampingan | Tanggung Jawab Utama |
|---|---|---|---|---|---|
| 1 | **Desman Velius Halawa** | `123450114` | **Autoencoder (AE)** | **Koordinator** | Memimpin koordinasi sprint, kepatuhan DoD, bimbingan, arsitektur AE representasi laten |
| 2 | **Bastian Heskia Silaban** | `122450130` | **CNN dari nol** | **Penjaga Data & Evaluasi** | Menjaga dataset primer meja uji, MANIFEST, data.py, baseline non-DL (Random Forest pose) |
| 3 | **Nasywa Nur Afifah** | `122450125` | **Transfer Learning (TL)** | **Integrator** | MobileNet pada potongan tangan, manajemen merge PR ke `main`, konsistensi format data |
| 4 | **Khoirul Muttoharoh** | `123450021` | **RNN / LSTM / GRU** | **Analis Utama** | Model dependensi sekuensial deret waktu/baris, analisis komparasi 5 model, matriks kebingungan |
| 5 | **Aditya Taufiqurrohman** | `123450032` | **Transformer Encoder** | **Reproduksi & Demo** | Model self-attention relasi titik sendi, validasi CPU laptop meja, produksi rekaman video demo |

---

## 📅 2. Timeline & Jadwal Kritis Resmi (Sesuai DSWorkbench)

```
[Sprint 0: 26 Okt - 1 Nov] ──> [Sprint 1: 2 Nov - 19 Nov] ──> [Sprint 2: 20 Nov - 27 Nov] ──> [Wawancara: 28 Nov - 4 Des]
      (Setup & Protokol)          (Model Dasar & Meja Uji)        (Tuning, Ablation & Laporan)     (Ujian Lisan Penentu)
```

* **31 Okt – 1 Nov 2026:** Tenggat Sprint 0 (Kontrak Tim, Repo, First Push, Baseline).
* **2 Nov 2026:** Pembukaan resmi Sprint 1.
* **Kamis, 12 Nov 2026 (11.00 – 12.00 WIB):** **JADWAL OPERATOR MEJA UJI** (Ruang Prodi 1, Pak Ardika Satria — 384 kondisi, P01–P08).
* **19 Nov 2026 (Tutup: 20 Nov 23.59 WIB):** Tenggat Sprint 1 (DoD: Model dasar 5 anggota jalan pada data primer, baseline non-DL, `metrics.json` valid, Video Demo 1).
* **20 Nov 2026:** Pembukaan resmi Sprint 2.
* **Selasa, 24 Nov 2026 (14.00 – 14.30 WIB):** **UJI PURWARUPA MEJA UJI** (Pengujian kendali meja via gestur real-time).
* **27 Nov 2026:** Tenggat Sprint 2 (DoD: Tuning HP, 2 ablation, 3 seed, `run_all.py` dari nol, Laporan Tim, Video Demo 2).
* **28 Nov – 4 Des 2026:** Jendela Wawancara Tim (10 menit per anggota + 10 menit tim).

---

## 🚀 3. Rincian Roadmap per Sprint

---

### SPRINT 0: Setup, Kontrak, & Pembekuan Protokol (SELESAI ✅)
* [x] **Kontrak Tim:** Terisi 5/5 bagian di Workbench.
* [x] **Repositori Tim:** Dibuat dari template, diikat di Papan Tim (`desmanveliushalawa/capstone-dl-2026-tim13`).
* [x] **First Push:** Seluruh anggota push pertama dari branch `<nim>/kerja` dan saling review PR.
* [x] **Starter Dosen:** Protokol data sampel dan evaluasi baseline starter sukses menghasilkan `results/baseline/metrics.json` (`data_hash: 148ea43c92e5045c3713e47e851bbe79`).
* [x] **Log Sprint 0:** Terisi di Workbench.

---

### SPRINT 1: Model Dasar, Akuisisi Data Primer, & Demo 1 (2 Nov – 19 Nov 2026)

#### A. Tugas Bersama Tim (Koordinasi):
1. **Persiapan Sesi Meja Uji (Sebelum 12 Nov):**
   * Buat dan serahkan berkas konfigurasi `t13-gestur-kamera.yaml` ke Pak Ardika Satria (Ruang Prodi 1).
   * Pelajari protokol perekaman: 8 partisipan (P01–P08), 8 gestur isyarat, kondisi lampu [128, 255], ulangan 3, tiap kondisi 3 detik (total 384 kondisi).
   * Siapkan skrip kamera / MediaPipe logging di laptop meja (`scripts/rekam_gestur_meja.py`).
2. **Eksekusi Meja Uji (Kamis, 12 Nov, 11.00–12.00 WIB):**
   * Tim hadir tepat waktu di Meja Uji Fisik / Ruang Prodi 1 sebagai Operator slot tim.
   * Ambil data primer 384 kondisi untuk partisipan P01–P08.
   * Terima data sesi dari pengelola meja, simpan ke folder `data/` dan perbarui `data/MANIFEST.json` tim.
3. **Praproses Data Primer (Tugas Penjaga Data & Integrator):**
   * Buang 1 detik pertama tiap kondisi (sesuai batasan kasus).
   * Terapkan GroupKFold berdasarkan partisipan/sesi/blok.
   * Normalisasi fitur dihitung **hanya dari data latih** (mencegah kebocoran data).
4. **Demo Sprint 1 (Tugas Reproduksi & Demo - Aditya):**
   * Buat rekaman layar $\le$ 10 menit (menjelaskan kasus, rekaman data meja uji, dan eksekusi 5 model dasar).
   * Unggah berkas rekaman (MP4/WebM $\le$ 50 MB) atau link YouTube/Drive ke form Demo Sprint di Workbench sebelum 20 Nov 23.59 WIB.
5. **Log Sprint 1:** Seluruh anggota wajib mengirimkan 3 baris log sebelum 20 Nov 23.59 WIB.

#### B. Tugas Khusus Desman (Koordinator & Jalur Autoencoder):
1. **Peran Koordinator:**
   * Membuka rapat mingguan / standup tim.
   * Memastikan jadwal meja uji 12 Nov dihadiri seluruh tim.
   * Memantau Papan Tim agar tidak ada rekan yang tertinggal (lampu tetap hijau).
2. **Pengembangan Model Autoencoder (`models/123450114/run.py`):**
   * [x] **Arsitektur:** Bangun Autoencoder (Encoder + Decoder) PyTorch:
     * *Encoder:* Input 63 fitur ($21 \times 3$) $\rightarrow$ Linear(63, 32) $\rightarrow$ ReLU $\rightarrow$ Linear(32, 16) [Representasi Laten].
     * *Decoder (untuk pre-training rekonstruksi):* Linear(16, 32) $\rightarrow$ ReLU $\rightarrow$ Linear(32, 63).
     * *Classifier Head:* Linear(16, 8) di atas representasi laten untuk klasifikasi 8 gestur.
   * [x] Pastikan output validasi tersimpan di `results/123450114/pred_val.npy` dan dievaluasi via `src.common.evaluate`.
   * [x] Jalankan seed 1: `python models/123450114/run.py --seed 1`.
   * [x] Periksa di Workbench: pastikan `results/123450114/metrics.json` tervalidasi memenuhi syarat.
   * [ ] Push ke `123450114/kerja` dan buat PR ke `main`.

#### C. Tugas Rekan Setim (Sprint 1):
* **Bastian (122450130 - CNN):** Buat 1D CNN atas 21 koordinat landmark pose di `models/122450130/run.py`.
* **Nasywa (122450125 - TL):** Siapkan MobileNet pralatih atas potongan citra tangan di `models/122450125/run.py`.
* **Khoirul (123450021 - RNN):** Buat LSTM/GRU dua arah atas sekuens koordinat pose di `models/123450021/run.py`.
* **Aditya (123450032 - Transformer):** Buat Transformer Encoder dengan Multi-Head Attention atas landmark di `models/123450032/run.py`.

---

### SPRINT 2: Tuning, Ablation, Purwarupa, & Laporan Akhir (16 Nov – 23 Nov 2026)

#### A. Tugas Bersama Tim:
1. **Uji Purwarupa Meja Uji (Rabu, 18 Nov, 14.00–14.30 WIB):**
   * Uji model terbaik tim untuk mengendalikan meja pintar secara langsung (mengubah tinggi/gerak meja sesuai 8 gestur tangan).
   * Catat latensi inferensi (ms) dan konsumsi memori ONNX (KB) di CPU laptop meja.
2. **Perintah Reproduksi Satu Baris (`python run_all.py`):**
   * Pastikan skrip `run_all.py` menjalankan ke-5 model secara berurutan dan menghasilkan tabel komparasi otomatis di `reports/hasil_komparasi.md`.
   * Waktu total eksekusi seluruh model wajib $\le$ 20 menit di CPU laptop.
3. **Penyusunan Laporan Bersama Tim (`reports/tim.md`):**
   Laporan bersama berisi 6 bab wajib:
   * *1. Ringkasan:* Apa yang dibandingkan, temuan utama.
   * *2. Protokol:* Bukti perbandingan adil (split beku seed 2026, metrik, komputasi).
   * *3. Hasil:* Tabel komparasi 5 model + baseline (val_acc, val_macro_f1 mean $\pm$ std dari 3 seed, jumlah parameter, durasi, test_acc). Analisis kebingungan kelas.
   * *4. Analisis:* Penjelasan mekanistik mendalam mengapa arsitektur tertentu unggul/gagal.
   * *5. Rekomendasi:* Model mana yang paling layak dipasang di meja 5V dengan alasan bukti latensi dan akurasi.
   * *6. Pembagian Kerja:* Rekap kontribusi tiap anggota.
4. **Demo Sprint 2 (Video Final):**
   * Video rekaman $\le$ 10 menit mendemonstrasikan `python run_all.py` dari nol dan video rekaman uji purwarupa di meja fisik kampus.
5. **Evaluasi Data Uji Akhir (`--final`):**
   * Dilakukan sekali di akhir oleh Penjaga Data (Bastian) untuk mengisi kolom `test_acc`.

#### B. Tugas Khusus Desman (Individu - Autoencoder):
1. **Pemilihan Optimizer & Regularisasi:**
   * Pilih optimizer dengan alasan tertulis di `models/123450114/catatan.md` (misal: AdamW dengan weight decay $1e-4$ vs SGD momentum).
   * Terapkan minimal 1 regularisasi nyata (misal Dropout $0.2$ pada representasi laten atau Denoising Noise).
2. **Pencarian Hyperparameter (Tuning):**
   * Lakukan tuning dimensi laten ($8, 16, 32$) dan learning rate ($0.01, 0.001$).
   * Catat riwayat eksperimen di tabel `models/123450114/catatan.md`.
3. **Minimal 2 Eksperimen Ablation:**
   * *Ablation 1:* AE dengan pre-training rekonstruksi vs AE dilatih *end-to-end* langsung klasifikasi.
   * *Ablation 2:* Dengan bottleneck laten (16) vs tanpa bottleneck (63 langsung).
4. **Eksekusi 3 Seed pada Konfigurasi Akhir:**
   ```powershell
   python models/123450114/run.py --seed 1
   python models/123450114/run.py --seed 2
   python models/123450114/run.py --seed 3
   ```
   *(Hasil di `metrics.json` akan mencatat rata-rata $\pm$ standar deviasi)*.
5. **Menulis Laporan Individu (`reports/individu/123450114.md`):**
   * Maksimal 1200 kata.
   * Berisi 5 bab: Komponen saya, Keputusan desain, Kegagalan dan pelajaran, Hasil (tabel 3 seed & ablation), dan Rencana perbaikan.

---

### FASE WAWANCARA: Ujian Penentu (24 Nov – 30 Nov 2026)

Wawancara tim bersama Pak Ahmad Luky Ramdani adalah **penentu akhir nilai (Pengali $\times 0.3$ hingga $\times 1.0$)**.

#### Format Wawancara (10 Menit/Anggota + 10 Menit Tim):
1. **Sesi Individu (Tiap Anggota Ditanya 3 Hal):**
   * **(a) Jelaskan Komponen Anda:**
     * *Pertanyaan:* Jelaskan 1 keputusan desain utama dan 1 kegagalan nyata yang Anda alami.
     * *Jawaban Desman:* Keputusan memilih bottleneck laten 16 dimensi pada Autoencoder untuk mereduksi noise getaran sensor kamera; kegagalan awal saat loss rekonstruksi tidak konvergen karena normalisasi skala koordinat belum seragam.
   * **(b) Ubah Kode di Tempat (Live Coding):**
     * Pembimbing akan meminta perubahan kecil langsung pada file `models/<nim>/run.py` laptop Anda dan menjalankannya (misal: "Ubah learning rate jadi 0.05", "Ganti optimizer ke Adam", atau "Tampilkan bentuk tensor laten").
   * **(c) Pertanyaan Silang (Cross Question):**
     * Anda akan ditanya tentang model rekan setim Anda! (Contoh: *"Desman, kenapa model MobileNet milik Nasywa membutuhkan ukuran input citra lebih besar dibanding model pose tanganmu?"*).
2. **Sesi Diskusi Tim:**
   * Pembimbing menguji pemahaman bersama mengenai perbandingan 5 model di tabel komparasi dan alasan pemilihan model rekomendasi tim.

---

## 🎯 4. Strategi Nilai Maksimal (Target Nilai A & Badge)

| Komponen | Bobot | Kunci Sukses |
|---|---|---|
| **Individu: Komponen Model** | **30%** | Skrip `run.py` modular, optimizer beralasan, $\ge 1$ regularisasi, $\ge 2$ ablation, 3 seed |
| **Individu: Laporan Pribadi** | **15%** | `reports/individu/<nim>.md` $\le 1200$ kata, jujur membahas kegagalan nyata, angka cocok dengan `metrics.json` |
| **Individu: Proses Git & Log** | **15%** | Commit rutin di branch sendiri, selalu isi Log Sprint tepat waktu, minimal $\ge 5$ review PR bermakna |
| **Tim: Analisis Komparasi** | **25%** | Dokumen `reports/tim.md` mendalam, visualisasi matriks kebingungan, penjelasan berbasis bukti fisik meja |
| **Tim: Reproduksibilitas & Demo**| **15%** | `python run_all.py` jalan lancar $\le 20$ menit CPU, video demo jernih |
| **Faktor Pengali Wawancara** | **$\times 1.0$** | Kuasai kode sendiri, bisa live tweak di tempat, dan pahami garis besar model rekan setim! |

---
*Roadmap ini adalah panduan kerja internal Tim 13. Perbarui catatan kemajuan di setiap akhir sesi mingguan!*

