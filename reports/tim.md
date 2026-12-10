# Laporan Tim 13 — Sprint 2 (Status L3)

Dokumen ini merangkum diagnostik mutu data Sprint 1 apa adanya, hasil komparasi 3 seed dari `reports/hasil_komparasi.md`, serta rekomendasi purwarupa B-min. Fakta angka diambil langsung dari `results/*/metrics.json`, `reports/mutu-data.md`, dan `inferensi.py`; interpretasi dan dugaan ditandai secara eksplisit.

## Ringkasan
- **Kasus:** Klasifikasi 8 gestur tangan dari kamera → perintah aktuator meja.
- **Temuan utama (Status L3):** Data Sprint 1 belum menjawab pertanyaan kasus karena laju rekaman ~1 fps untuk kondisi 3 detik, rekaman web tidak selesai (`P08` tanpa bingkai; `P03`/`P07` hitam), dan hanya 50,30% (331/658) bingkai kandidat yang terdeteksi tangannya. Seluruh jalur berada di sekitar tebakan acak (12,5% untuk 8 kelas).

## Protokol
- **Mengapa Sprint 1 gagal:** Uji geser label (`G0` vs `G1`: +0/+1/+2/+3 kondisi) menghasilkan kurva rata di sekitar acak (0,1839 → 0,1515 → 0,1417 → 0,1116) tanpa puncak tajam, membuktikan ketidakpastian penyelarasan waktu pada 1 fps.
- **Masukan:** Piksel RGB badan atas (`P0`) dan 21 titik koordinat tangan MediaPipe (`P1`, 63 fitur).
- **Pemisahan:** `GroupKFold` per partisipan (`S1`) agar tidak ada kebocoran identitas partisipan antara latih dan validasi (diverifikasi oleh `tests/test_split.py`).
- **Metrik:** `val_acc` dan `val_macro_f1` pada 3 seed (`--seeds 1 2 3`); `--final` (data uji) **tidak dijalankan** di Sprint 2.

## Hasil
### 1. Diagnostik Mutu Data (`reports/mutu-data.md`)
- **Uji Geser (G0 vs G1):** +0 (0,1839), +1 (0,1515), +2 (0,1417), +3 (0,1116) — rata di sekitar acak.
- **Uji Modalitas (P0 vs P1):** P0 RGB badan atas (0,1451) vs P1 21 titik MediaPipe (0,1839).
- **Uji Kelengkapan (Q0 vs Q1):** Q0 semua data valid 331 sampel (0,1839) vs Q1 blok >= 45 sampel 295 sampel (0,1278).

### 2. Komparasi 3 Seed (`reports/hasil_komparasi.md`)
| NIM | Jalur | `val_acc` (seed 1, 2, 3) | `val_macro_f1` (seed 1, 2, 3) |
|---|---|---|---|
| `baseline` | MLP Dosen | 0.1807 (seed 1) | 0.1496 (seed 1) |
| `122450125` | TL (MobileNetV3-Small) | 0.1446, 0.0843, 0.0723 | 0.0983, 0.0498, 0.0176 |
| `122450130` | CNN / Trf | 0.0361, 0.1205, 0.0723 | 0.0208, 0.0818, 0.0644 |
| `123450021` | RNN (Bi-LSTM) | 0.0843, 0.1446, 0.0723 | 0.0604, 0.1071, 0.0550 |
| `123450032` | Transformer | 0.0361, 0.1205, 0.0723 | 0.0208, 0.0818, 0.0644 |
| `123450114` | AE (Autoencoder) | 0.1084, 0.1084, 0.0964 | 0.0984, 0.1195, 0.0727 |

## Analisis
- **Fakta eksperimen:** Semua model DL maupun non-DL menghasilkan `val_macro_f1` antara 0,0176 hingga 0,1496 (setara tebakan acak 0,125).
- **Interpretasi:** Penyetelan hyperparameter pada data Sprint 1 tidak dapat menaikkan skor secara bermakna karena sinyal gestur hilang di tingkat akuisisi (1 fps untuk gestur sesaat 3 detik dan 49,7% bingkai tanpa deteksi tangan).
- **Dugaan:** Perekaman ulang dengan laju bingkai lebih tinggi (mis. >= 15 fps) dan instruksi tahan gestur + ekstraksi 21 titik tangan MediaPipe akan memulihkan sinyal gestur.

## Rekomendasi (Purwarupa B-min)
- **Kandidat B-min:** Jalur ringan **21 titik tangan + RandomForest** (`inferensi.py` → `results/bmin_rf.joblib`).
- **Alasan pemilihan:** Pada protokol yang benar (`S1`, *leave-one-participant-out*) dan uji geser label (`G0` vs `G1`), seluruh jalur berada di sekitar tebakan acak (RF `macro_f1 = 0.1150` vs Transformer `0.1141`, setelah label digeser pun kurva tetap datar `0.0822–0.1150`), sehingga jalur non-DL dipilih karena paling ringan, cepat di CPU, dan mudah diaudit tanpa melatih ulang jaringan dalam.
- **Ukuran & Latensi:** **352.3 KB** (`results/bmin_rf.joblib`), latensi **4.134 ms / contoh** (ekstraksi 93 fitur + RF) + **15.4 ms / bingkai** (ekstraksi 21 titik MediaPipe di CPU) = **19.5 ms total end-to-end** di CPU.
- **Disclaimer L3:** Model ini **belum layak dipakai produksi** karena data Sprint 1 setara acak; artefak disediakan sebagai purwarupa alur inferensi end-to-end.
- **Syarat sebelum uji final (`--final`):** Verifikasi ulang akuisisi data sehingga uji geser menunjukkan puncak yang jelas di atas tebakan acak.

## Pembagian Kerja
| Anggota | NIM | Jalur | Ablation Utama | Bagian Laporan |
|---|---|---|---|---|
| Nasywa Nur Afifah | `122450125` | TL & Integrator (`#22`, `#29`) | G0 vs G1, P0 vs P1 | Catatan TL, `README.md`, Portofolio |
| Bastian Heskia Silaban | `122450130` | CNN / Penjaga Data (`#27`) | S0 vs S1, P0 vs P1 | `reports/mutu-data.md`, `PROTOKOL.md` |
| Khoirul Muttoharoh | `123450021` | RNN & Non-DL (`#23`, `#26`) | Bi-LSTM pooling, G0 vs G1 | Catatan RNN & Baseline Non-DL |
| Aditya Taufiqurrohman | `123450032` | Transformer & B-min (`#24`, `#28`) | CLS vs Mean, S0 vs S1 | Catatan Transformer, Purwarupa `inferensi.py` |
| Desman Velius Halawa | `123450114` | AE & Koordinator (`#25`, `#30`) | Pretrain vs Scratch, Latent Dim | `reports/tim.md`, `AI_LOG.md`, Sprint Goal |
