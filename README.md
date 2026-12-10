# Capstone Deep Learning — starter tim

Template repositori tim untuk **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Satu tim = satu repositori yang
dibuat dari template ini; setiap anggota memiliki satu keluarga model dan satu folder.

**Kasus dan dataset tiap tim berbeda.** Keduanya ditetapkan tim pengajar (dosen pengampu bersama
pembimbing) dan tercatat di kartu *Kasus tim* pada Papan Tim Workbench beserta tautan
datasetnya. Starter ini tidak memuat dataset apa pun; yang dibakukan adalah **cara
mengevaluasi dan melaporkan**, sehingga lima model tim dibandingkan secara adil dan hasilnya
dapat direproduksi.

## Struktur

```text
src/common/        milik starter — jangan diubah: evaluate (penilai), split (split beku), manifest (data_hash), baseline
src/protokol/      milik tim, DIBEKUKAN setelah Sprint 0 dengan persetujuan pembimbing: data.py (pemuat kasus tim), PROTOKOL.md
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      milik satu anggota — kode model, run.py
results/<nim>/     berkas hasil anggota: pred_val.npy, pred_test.npy, metrics.json
reports/individu/<nim>.md   laporan perorangan (≤ 1200 kata)
reports/tim.md     laporan tim (6 bagian)
AI_LOG.md          catatan pemakaian AI tim
run_all.py         satu perintah: jalankan semua model dan rakit tabel komparasi
```

## Sprint 0: membekukan protokol tim

Penjaga Data \& Evaluasi mengerjakan ini bersama tim, lalu meminta persetujuan pembimbing
lewat *pull request* ke `main`:

1. Unduh dataset dari tautan di kartu *Kasus tim* ke `data/` (folder ini tidak di-commit).
   Isi `data/MANIFEST.json` dengan tautan sumber dan daftar berkas; `src.common.manifest`
   menghitung `data_hash` dari isi berkas itu, sehingga semua anggota memakai data yang sama.
2. Isi `src/protokol/data.py`: fungsi `muat()` mengembalikan `X_train, y_train, X_val, y_val,
   X_test, y_test` memakai split beku dari `src.common.split` (seed 2026). Contoh lengkap
   untuk Fashion-MNIST ada di `src/protokol/contoh_fashion_mnist.py`.
3. Tulis `src/protokol/PROTOKOL.md`: jenis tugas (`klasifikasi` atau `regresi`), metrik utama,
   ukuran split, anggaran komputasi, dan aturan evaluasi data uji (sekali, di sprint terakhir).
4. Jalankan baseline untuk memastikan jalur evaluasi hidup:

   ```bash
   pip install -r requirements.txt
   python -m src.common.baseline --seed 2026
   ```

   Hasilnya di `results/baseline/metrics.json`: batas bawah yang harus dilampaui setiap model.

Setelah *pull request* protokol digabung, `src/protokol/` tidak diubah lagi sampai akhir;
perubahan hanya lewat *pull request* yang disetujui pembimbing.

## Sprint 1 dan seterusnya: model tiap anggota

1. Salin `models/TEMPLATE/` menjadi `models/<nim>/`, isi `run.py` sesuai `models/README.md`.
2. Jalankan tiga seed pada konfigurasi akhir:

   ```bash
   python models/<nim>/run.py --seed 1 && python models/<nim>/run.py --seed 2 && python models/<nim>/run.py --seed 3
   ```

   Setiap run menulis `results/<nim>/metrics.json` lewat `src.common.evaluate`; Local Runner
   memeriksanya (skema `metrik/seed/data_hash`, isi sama dengan HEAD) saat *Periksa artefak*
   ditekan di aplikasi DSWorkbench.
3. Perintah reproduksi tim (dinilai pada sprint terakhir): `python run_all.py`.

## Yang dibakukan untuk semua tim

- Split latih/validasi beku dari data latih dengan seed 2026 (`src/common/split.py`); data uji
  hanya dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir (`--final`).
- Metrik: klasifikasi → akurasi dan macro-F1; regresi → RMSE, MAE, R². Metrik utama ditulis di
  `PROTOKOL.md`. Hasil konfigurasi akhir dilaporkan sebagai rerata ± simpangan baku dari 3 seed.
- Anggaran komputasi ≤ 20 menit pelatihan per run di CPU laptop (atau sesuai yang disetujui
  pembimbing untuk kasus tim); catat `--durasi` dan `--perangkat`.
- `data_hash` dihitung dari berkas di `data/MANIFEST.json` dan split; jangan diisi manual.

## Jalur model

| Jalur | Keluarga | Modul |
|---|---|---|
| `cnn` | CNN (1D/2D sesuai data) | 05 |
| `tl` | Transfer learning / fine-tuning model pralatih | 06 |
| `rnn` | RNN → LSTM/GRU | 07–08 |
| `trf` | Transformer encoder | 09 |
| `ae` | Autoencoder → representasi untuk klasifikasi/regresi/anomali | — |

Pembimbing boleh menyesuaikan pilihan jalur dengan sifat data kasus tim. Syarat semua model:
optimizer dengan alasan tertulis, ≥ 1 regularisasi, tuning hyperparameter dengan catatan
pencarian, ≥ 2 ablation, 3 seed pada konfigurasi akhir.

---

## Reproduksi Pipeline Tim 13 (Data Meja → Pemotong → 5 Jalur → Tabel Komparasi)

Anggota Tim 13 (*Ruang Cerdas 5 Volt — Gestur Tangan Pengendali Meja*):
`123450114` (AE), `122450130` (CNN), `122450125` (TL), `123450021` (RNN), `123450032` (Transformer).

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Reproduksi pada Data Simulasi (`sprint/sprint-1/sesi_simulasi/`)
```bash
# 1. Verifikasi pemotong jendela & pemeriksaan kebocoran (82 butir)
python sprint/sprint-1/meja.py --simulasi periksa sprint/sprint-1/sesi_simulasi

# 2. Jalankan baseline + seluruh 5 jalur model & rakit tabel komparasi
# (Windows PowerShell: $env:PYTHONIOENCODING="utf-8")
python run_all.py --seeds 1
```

### 3. Reproduksi pada Data Primer Meja (`data/aktual/gestur_primer.npz`)
```bash
# 1. Ekstrak 21 landmark MediaPipe dari rekaman meja 18 Nov (setelah arsip ditaruh di data/aktual/)
python scripts/ekstrak_landmark_aktual.py

# 2. Jalankan seluruh 5 jalur model + baseline pada data primer
# Windows PowerShell:
$env:PYTHONIOENCODING="utf-8"; $env:PROTOKOL_SUMBER="aktual"; python run_all.py --seeds 1

# 3. Jalankan pembanding non-DL (Random Forest + sudut sendi)
python scripts/baseline_rf.py --seed 2026
```

Keluaran metrik tiap anggota tersimpan di `results/<nim>/metrics.json` (tervalidasi `data_hash` terhadap `data/MANIFEST.json`) dan tabel ringkasan tersimpan di `reports/hasil_komparasi.md`.

### 4. Purwarupa B-min (DoD B — Status L3)

Purwarupa inferensi ringan diimplementasikan di `inferensi.py` dengan artefak model `results/bmin_rf.joblib` (jalur **21 titik tangan MediaPipe + 93 fitur sudut sendi + Random Forest**).

```bash
python inferensi.py
```

- **Alasan pemilihan jalur:** Pada protokol tanpa kebocoran partisipan (`S1`, *leave-one-participant-out*) serta uji geser label (`G0` vs `G1`: +0/+1/+2/+3 kondisi), seluruh jalur DL maupun non-DL berada di sekitar tebakan acak (RF `macro_f1 = 0.1150` vs Transformer `0.1141`; uji geser `0.0822–0.1150` tanpa puncak). Oleh karena itu dipilih jalur **21 titik tangan + Random Forest** karena paling selaras dengan alur pose kartu kasus serta memiliki jejak memori kecil dan latensi rendah di CPU.
- **Ukuran & latensi di CPU:**
  - Ukuran artefak (`results/bmin_rf.joblib`): **352.3 KB**
  - Latensi model (ekstraksi 93 fitur + `RandomForest.predict`): **4.134 ms / contoh** (rerata 100 run, 1 thread CPU)
  - Latensi ekstraksi pose (MediaPipe HandLandmarker `float16`): **15.4 ms / bingkai** (rerata 5 bingkai kamera)
  - **Total end-to-end:** **19.5 ms / bingkai** di CPU
- **Contoh inferensi pada data validasi** (`PROTOKOL_SUMBER=aktual`, split `n_val=33`, bukan data uji; `val_acc = 0.4545`, `val_macro_f1 = 0.4006` pada split acak `S0`, namun `0.1150` pada `S1`):

| Indeks | Label Asli | Prediksi | Cocok | Aksi Meja (opsional) |
|---|---|---|---|---|
| 0 | `dua jari (V)` | `kepalan` | TIDAK | matikan lampu |
| 8 | `tangan terbuka` | `jempol ke atas` | TIDAK | naikkan tinggi meja |
| 16 | `tanda OK` | `telunjuk ke atas` | TIDAK | buka kunci kontrol |
| 24 | `telunjuk ke atas` | `telapak menghadap kamera lalu turun` | TIDAK | reset posisi awal |
| 32 | `jempol ke atas` | `jempol ke atas` | YA | naikkan tinggi meja |

> **Disclaimer Status L3:** Model ini **belum layak dipakai produksi** karena data Sprint 1 (~1 fps untuk gestur 3 detik dan 49,5%–49,7% bingkai gagal deteksi tangan) masih menghasilkan kinerja setara tebakan acak pada protokol `S1` dan uji geser label datar. Artefak `inferensi.py` + `results/bmin_rf.joblib` disediakan sebagai purwarupa alur inferensi *end-to-end* sebelum pengambilan data ulang.

Lisensi: MIT. Repo ini masuk Galeri Capstone sebagai portofolio setelah semester berakhir.
