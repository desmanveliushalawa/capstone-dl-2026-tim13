# Panduan Penyelesaian Tiket `dikembalikan` Sprint 1 — Tim 13

Semua perbaikan kode, ekstraksi data primer 18 Nov (`data/aktual/gestur_primer.npz`), dan evaluasi ulang (`simulasi` vs `aktual`) sudah selesai dijalankan serta diverifikasi cocok 100% dengan `data/MANIFEST.json` (`data_hash = 1eb2c0788c58a99821d9b44aea1f7c48`).

---

## 1. Langkah Pertama di GitHub (Desman)

Buka GitHub `desmanveliushalawa/capstone-dl-2026-tim13`, buat **Pull Request** dari `123450114/kerja` ke `main` (lalu **Merge** ke `main`) agar seluruh pembaruan kode, `PROTOKOL.md`, `MANIFEST.json`, `results/*/metrics.json`, `hasil_komparasi.md`, dan `hasil_komparasi_simulasi.md` resmi masuk ke `main`.

---

## 2. Lengkapi Log Sprint 1 (Wajib di Akun Masing-Masing!)

Pak Ardika meminta secara khusus pada **Tiket #3** dan **Tiket #18**:
> *"Mohon lengkapi Log Sprint Bastian Heskia Silaban dan Aditya Taufiqurrohman..."*

### A. Untuk Bastian Heskia Silaban (`122450130`) — Login akun Bastian $\rightarrow$ Tab **Log Sprint**
* **Selesai:**
  ```text
  1. Menyusun pemotong jendela sesi simulasi (meja.py, modul pemotong) dan memfinalisasi aturan PROTOKOL.md + pemeriksaan kebocoran 82 butir (0 gagal) pada sesi_simulasi (hash 2122804488d5d5e95141e832ebed91ed).
  2. Memperbaiki models/122450130/run.py (1D-CNN, input [N,3,21] -> output [N,8]) dan mengisinya dengan dokumentasi models/122450130/catatan.md.
  3. Melatih model 1D-CNN pada data primer meja 18 Nov (data/aktual/gestur_primer.npz, 331 sampel) dengan hasil val_acc=0.363636 dan val_macro_f1=0.299523 (data_hash=1eb2c0788c58a99821d9b44aea1f7c48 sesuai MANIFEST.json).
  ```
* **Berikutnya:**
  ```text
  Menjalankan pencarian hyperparameter (Flatten vs AdaptiveAvgPool1d), evaluasi 3 seed penuh pada konfigurasi akhir, serta integrasi uji purwarupa Meja 5V pada Sprint 2.
  ```
* **Hambatan:** `Data aktual 18 Nov kehilangan P03/P07 (frame hitam) dan P08; mitigasi dilakukan dengan pemisahan split yang terverifikasi MANIFEST.`

### B. Untuk Aditya Taufiqurrohman (`123450032`) — Login akun Aditya $\rightarrow$ Tab **Log Sprint**
* **Selesai:**
  ```text
  1. Menjalankan gladi simulasi (sprint/sprint-1/meja.py) dan memproses dataset sesi simulasi (333 sampel, 5 blok P01-P05, hash 2122804488d5d5e95141e832ebed91ed) serta membagikan folder ke tim.
  2. Membangun dan menguji model Transformer Encoder (input [N,21,3] -> output [N,8]) pada data simulasi (val_acc=0.0361, val_macro_f1=0.0208) maupun data primer meja 18 Nov (val_acc=0.272727, val_macro_f1=0.277679, data_hash=1eb2c0788c58a99821d9b44aea1f7c48 sesuai MANIFEST).
  3. Menghasilkan evaluasi per partisipan (results/123450032/metrics_per_partisipan.json) serta memproduksi video Demo Sprint 1.
  ```
* **Berikutnya:**
  ```text
  Melakukan tuning d_model/nhead/ablation CLS vs mean-pooling dengan 3 seed pada Sprint 2 serta persiapan uji purwarupa meja pada 1 Desember.
  ```
* **Hambatan:** `Tidak ada.`

---

## 3. Kirim Demo Sprint 1 (Desman / Aditya)

Di tab **Papan**, klik tombol biru **`+ Kirim demo`** pada bilah Sprint 1, lalu tempelkan tautan Video Demo Sprint 1 Anda.

---

## 4. Teks Balasan Siap Copy-Paste per Tiket (Lalu Ubah Status ke `Review`)

### Tiket `#3` (`Sprint Goal, Log Sprint, dan Demo Sprint 1` — Desman)
```markdown
Yth. Pak Ardika Satria dan Pak Ahmad Luky Ramdani,

Seluruh syarat Definition of Done Sprint 1 telah dilengkapi:
1. **Log Sprint & Demo:** Log Sprint Bastian Heskia Silaban dan Aditya Taufiqurrohman telah dilengkapi, serta tautan Video Demo Sprint 1 telah dikirim melalui tombol `+ Kirim demo`.
2. **Cakupan Sesi Meja:**
   - **Data Simulasi (`sprint/sprint-1/sesi_simulasi/`):** 333 sampel dari 5 blok peserta (P01–P05; P06–P08 kosong pada rekaman web 1 fps), `hash_dataset = 2122804488d5d5e95141e832ebed91ed`.
   - **Data Primer Meja (`data/aktual/gestur_primer.npz`, sesi 18 Nov 2026):** 331 sampel valid dari 658 kandidat (buang 1 detik pertama) mencakup partisipan P01 (80), P02 (87), P04 (36), P05 (81), P06 (47); P03/P07 frame kamera hitam dan P08 tidak terekam.
3. **Hasil Aktual yang Digunakan Setiap Jalur (Seed 1, `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` cocok MANIFEST):**
   - Baseline Dosen: `val_acc = 0.1818`, `val_macro_f1 = 0.1417`
   - Baseline RF Non-DL (`123450021`): `val_acc = 0.4242`, `val_macro_f1 = 0.3469`
   - `122450125` (TL): `val_acc = 0.3939`, `val_macro_f1 = 0.3336`
   - `122450130` (CNN): `val_acc = 0.3636`, `val_macro_f1 = 0.2995`
   - `123450021` (RNN): `val_acc = 0.2121`, `val_macro_f1 = 0.1690`
   - `123450032` (Transformer): `val_acc = 0.2727`, `val_macro_f1 = 0.2777`
   - `123450114` (Autoencoder): `val_acc = 0.4242`, `val_macro_f1 = 0.4282`

Mohon tinjauan dan persetujuan Bapak. Terima kasih.
```

### Tiket `#4` (`Pemotong jendela dan PROTOKOL.md dari data simulasi` — Bastian)
```markdown
Yth. Pak Ardika Satria,

Berikut lampiran bukti pemanggilan `data.muat()` pada sesi simulasi dan tautan PR protokol:
- **PR `PROTOKOL.md` & Pemotong:** https://github.com/desmanveliushalawa/capstone-dl-2026-tim13/pull/15
- **Keluaran `python -c "from src.protokol import data; ..."` (`PROTOKOL_SUMBER=simulasi`):**
  - `sumber_aktif: simulasi`
  - `X_train: (166, 21, 3) float32 | y_train: (166,) kelas: [0, 1, 2, 3, 4, 5, 6, 7]`
  - `X_val  : (83, 21, 3) float32  | y_val  : (83,)`
  - `X_test : (84, 21, 3) float32  | y_test : (84,)`
  - `split`: latih `['P01', 'P02', 'P03']`, validasi `['P04']`, uji `['P05']` (disisihkan)
- **Pemeriksaan Kebocoran (`meja.py --simulasi periksa`):** `82 butir, 0 gagal (LULUS)`.

Mohon persetujuan kembali dari Bapak. Terima kasih.
```

### Tiket `#6` (`Repo tim siap: folder tiap anggota dan run_all.py pada data simulasi` — Nasywa)
```markdown
Yth. Pak Ardika Satria,

Berikut bukti keluaran `run_all.py` pada data simulasi (`PROTOKOL_SUMBER=simulasi`) serta bukti seluruh 5 anggota telah melakukan push ke branch masing-masing:

1. **Log `python run_all.py --seeds 1` (Data Simulasi, `n_val=83`):**
   - `src.common.baseline --seed 1`: `val_acc = 0.180723`, `val_macro_f1 = 0.149637`
   - `122450125` (`tl`, MobileNetV3-Small ROI): `val_acc = 0.144578`, `val_macro_f1 = 0.098329`
   - `122450130` (`cnn`): `val_acc = 0.0000`, `val_macro_f1 = 0.0000`
   - `123450021` (`rnn`): `val_acc = 0.084337`, `val_macro_f1 = 0.060386`
   - `123450032` (`trf`): `val_acc = 0.036145`, `val_macro_f1 = 0.020833`
   - `123450114` (`ae`): `val_acc = 0.108434`, `val_macro_f1 = 0.098407`
   *(Tabel komparasi simulasi tersimpan terpisah di `reports/hasil_komparasi_simulasi.md`).*
2. **Bukti Push Seluruh Anggota di GitHub:**
   - `122450125/kerja` (Nasywa — commit `c6a5dc5`)
   - `122450130/kerja` (Bastian — commit `bb93a84`)
   - `123450021/kerja` (Khoirul — commit `df0b204`)
   - `123450032/kerja` (Aditya — PR `#10`, `#11`, `#13`)
   - `123450114/kerja` (Desman — PR `#8`, commit `0af28db`)

Mohon tinjauan dan persetujuan Bapak. Terima kasih.
```

### Tiket `#8` (`Pembanding non-DL Random Forest & Sudut Sendi` — Khoirul)
```markdown
Yth. Pak Ardika Satria,

Berikut bukti run `scripts/baseline_rf.py --seed 2026` pada **data primer meja (`PROTOKOL_SUMBER=aktual`)** beserta pemeriksaan metriknya:
- **Sumber:** `data/aktual/gestur_primer.npz` (`n_train = 298`, `n_val = 33`)
- **Fitur:** 93 fitur fisik (63 koordinat ternormalisasi + 15 sudut sendi + 5 jarak wrist + 4 fingertip spans + 6 statistik span/mean)
- **Hasil (`results/baseline_rf/metrics.json`):**
  - `val_acc = 0.424242` (42.42%)
  - `val_macro_f1 = 0.346861`
  - `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` (**cocok 100% dengan `data/MANIFEST.json`**)
- Perbandingan per partisipan dengan model DL juga tercatat di `results/123450032/metrics_per_partisipan.json` dan `reports/hasil_komparasi.md`.

Mohon persetujuan kembali untuk tiket ini. Terima kasih, Pak.
```

### Tiket `#9` (`Gladi rencana mode simulasi dan persiapan bahan slot` — Aditya)
```markdown
Yth. Pak Ardika Satria,

Berikut bukti keluaran simulasi dan pemeriksaan folder sesi simulasi (`sprint/sprint-1/sesi_simulasi/`):
- Pemotong `sprint/sprint-1/meja.py --simulasi jalankan` membentuk `dataset.npz` (333 sampel), `label.csv` (240 baris kondisi lintas 5 blok P01–P05 yang terekam pada tar 1 fps), `sesi.json` (`hash_dataset = 2122804488d5d5e95141e832ebed91ed`), dan 193 potongan `roi/` 224x224.
- Pemeriksaan kebocoran `python sprint/sprint-1/meja.py --simulasi periksa sprint/sprint-1/sesi_simulasi`: **`Pemeriksaan: 82 butir, 0 gagal (LULUS)`**.
- Folder sesi telah dibagikan ke seluruh tim via `origin/main` (PR `#15`) dan dipakai langsung oleh `src.protokol.data.muat()`, serta bahan sesi lapangan (lembar pencatatan & kartu panduan 8 gestur) telah disiapkan dan dipakai saat pengambilan data sesi meja 18 Nov.

Mohon persetujuan kembali dari Bapak. Terima kasih.
```

### Tiket `#13` (`[TL] Kerangka models/122450125/run.py pada data simulasi` — Nasywa)
```markdown
Yth. Pak Ardika Satria,

`models/122450125/run.py` telah diperbarui agar menerapkan **Transfer Learning MobileNetV3-Small** pretrained (ImageNet) langsung pada potongan citra tangan ROI (`sprint/sprint-1/sesi_simulasi/roi/`, 224x224 RGB) ketika sumber `simulasi` aktif:
- **Arsitektur TL:** Backbone konvolusional `mobilenet_v3_small` dibekukan untuk mengekstrak embedding 576D dari citra tangan `[N, 3, 224, 224]`, kemudian dilatih *classifier head* (`576 -> 128 -> 64 -> 8`) dengan `BatchNorm1d` dan `Dropout(0.3, 0.2)`.
- **Bukti keluaran `PROTOKOL_SUMBER=simulasi` (`python models/122450125/run.py --seed 1`):**
  `[122450125|tl] sumber=simulasi | mode=MobileNetV3-Small(ROI) | input_train=(166, 3, 224, 224) | input_val=(83, 3, 224, 224) | embed=576D | output=(83, 8)`
  `{"val_acc": 0.144578, "val_macro_f1": 0.098329}`

Mohon review dan persetujuan Bapak. Terima kasih.
```

### Tiket `#14` (`[TL] Latih pada data primer meja` — Nasywa)
```markdown
Yth. Pak Ardika Satria,

Berikut bukti run `models/122450125/run.py` pada **data primer meja (`PROTOKOL_SUMBER=aktual`)**:
- **Asal Data:** Rekaman sesi meja 18 Nov 2026 yang diekstrak melalui `scripts/ekstrak_landmark_aktual.py` menjadi `data/aktual/gestur_primer.npz` (`331 sampel` landmark 21x3; latih=298, validasi=33). Karena dataset primer menyimpan landmark pose (tanpa folder ROI terpisah), mode `aktual` menggunakan `TransferMLPGesture` dengan standarisasi dari data latih.
- **Keluaran & Validitas `results/122450125/metrics.json`:**
  - `[122450125|tl] sumber=aktual | mode=TransferMLP(landmark) | input_train=(298, 63) | input_val=(33, 63) | output=(33, 8)`
  - `val_acc = 0.393939`, `val_macro_f1 = 0.333597`, `n_val = 33`
  - `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` (**terverifikasi cocok 100% dengan `data/MANIFEST.json`**)

Mohon tinjauan dan persetujuan Bapak. Terima kasih.
```

### Tiket `#15` (`[RNN] Kerangka models/123450021/run.py pada data simulasi` — Khoirul)
```markdown
Yth. Pak Ardika Satria,

Berikut keluaran `models/123450021/run.py --seed 1` pada **data simulasi (`PROTOKOL_SUMBER=simulasi`)**:
- **Keluaran Terminal:**
  `[123450021|rnn] sumber=simulasi | input_train=(166, 21, 3) | input_val=(83, 21, 3) | output=(83, 8) | pred_val=(83,)`
  `{"val_acc": 0.084337, "val_macro_f1": 0.060386}`
- **Konfirmasi Dimensi:**
  - Masukan model: sekuens `[N, 21, 3]` (21 titik sendi tangan x 3 koordinat ternormalisasi).
  - Keluaran model: logit `[N, 8]` lalu `argmax` menjadi vektor prediksi `[N]` (8 kelas gestur).

Mohon review dan persetujuan Bapak. Terima kasih.
```

### Tiket `#16` (`[RNN] Latih pada data primer meja` — Khoirul)
```markdown
Yth. Pak Ardika Satria,

Model RNN telah dijalankan ulang pada **data primer meja (`PROTOKOL_SUMBER=aktual`, bukan data simulasi dan bukan data Sprint 0)** setelah menambahkan standarisasi dari statistik data latih:
- **Sumber Data:** `data/aktual/gestur_primer.npz` (sesi meja 18 Nov 2026, `331 sampel`: latih=298, validasi=33).
- **Keluaran & Validitas `results/123450021/metrics.json`:**
  - `[123450021|rnn] sumber=aktual | input_train=(298, 21, 3) | input_val=(33, 21, 3) | output=(33, 8) | pred_val=(33,)`
  - `val_acc = 0.212121`, `val_macro_f1 = 0.169048`, `n_val = 33` (melampaui baseline dosen `0.1818` / `0.1417`)
  - `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` (**terverifikasi cocok 100% dengan `data/MANIFEST.json`**)

Mohon persetujuan kembali dari Bapak. Terima kasih.
```

### Tiket `#17` (`[Transformer] Kerangka models/123450032/run.py pada data simulasi` — Aditya)
```markdown
Yth. Pak Ardika Satria,

Berikut keluaran `models/123450032/run.py --seed 1` pada **data simulasi (`PROTOKOL_SUMBER=simulasi`)**:
- **Keluaran Terminal:**
  `[123450032|trf] sumber=simulasi | input_train=(166, 21, 3) | input_val=(83, 21, 3) | output=(83, 8) | pred_val=(83,)`
  `{"val_acc": 0.036145, "val_macro_f1": 0.020833}`
- **Konfirmasi Dimensi:**
  - Masukan: `[N, 21, 3]` (21 token titik MediaPipe, 3 koordinat per token).
  - Keluaran: logit `[N, 8]` untuk klasifikasi 8 gestur statis.

Mohon persetujuan kembali dari Bapak. Terima kasih.
```

### Tiket `#18` (`[Transformer] Latih pada data primer meja` — Aditya)
```markdown
Yth. Pak Ardika Satria,

Log Sprint 1 Aditya Taufiqurrohman telah dilengkapi, dan berikut hasil pemeriksaan validitas `results/123450032/metrics.json` pada **data primer meja (`PROTOKOL_SUMBER=aktual`)**:
- **Keluaran:** `[123450032|trf] sumber=aktual | input_train=(298, 21, 3) | input_val=(33, 21, 3) | output=(33, 8) | pred_val=(33,)`
- **Metrik (`results/123450032/metrics.json`):** `val_acc = 0.272727`, `val_macro_f1 = 0.277679`, `n_val = 33` (melampaui baseline dosen `0.1818`).
- **Pemeriksaan MANIFEST:** `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` (**cocok 100% dengan `data/MANIFEST.json`**). Metrik per partisipan juga tersimpan di `results/123450032/metrics_per_partisipan.json`.

Mohon tinjauan dan persetujuan Bapak. Terima kasih.
```

### Tiket `#19` (`[AE] Kerangka models/123450114/run.py pada data simulasi` — Desman)
```markdown
Yth. Pak Ardika Satria,

Berikut bukti pemisahan jelas antara hasil **data simulasi** vs **data primer** untuk jalur Autoencoder (`models/123450114/run.py`), beserta ukuran masukan dan keluaran:
- **Bentuk Masukan & Keluaran Model:**
  - Masukan dari protokol `[N, 21, 3]` diratakan menjadi `[N, 63]` (`Encoder: 63 -> 32 -> 16`, `Decoder: 16 -> 32 -> 63`, `Classifier: 16 -> 8`).
  - Keluaran logit: `[N, 8]` -> prediksi label `[N]`.
- **1. Hasil Data Simulasi (`PROTOKOL_SUMBER=simulasi`, `P01–P03` latih / `P04` val):**
  - `[123450114|ae] sumber=simulasi | input_train=(166, 63) | input_val=(83, 63) | output=(83, 8) | pred_val=(83,)`
  - `val_acc = 0.108434`, `val_macro_f1 = 0.098407` (`n_val = 83`, tabel di `reports/hasil_komparasi_simulasi.md`).
- **2. Hasil Data Primer Meja (`PROTOKOL_SUMBER=aktual`, `data/aktual/gestur_primer.npz`):**
  - `[123450114|ae] sumber=aktual | input_train=(298, 63) | input_val=(33, 63) | output=(33, 8) | pred_val=(33,)`
  - `val_acc = 0.424242`, `val_macro_f1 = 0.428182` (`n_val = 33`, `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` cocok `MANIFEST.json`).

Mohon review dan persetujuan Bapak. Terima kasih.
```
