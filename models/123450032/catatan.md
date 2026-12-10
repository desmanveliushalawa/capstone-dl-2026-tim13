# Catatan model 123450032 (Transformer encoder, jalur `trf`)

Status: Sprint 1 selesai (seed 1 pada data primer meja). Sprint 2: ablation, penyetelan, dan tiga seed
dijalankan lewat `models/123450032/sweep.py`; hasilnya di `results/123450032/ablasi/`.

## Arsitektur singkat

- Masukan `[N, 21, 3]`: 21 titik MediaPipe menjadi 21 token (x, y, z), ditambah token CLS dan embedding posisi yang dipelajari.
- Encoder 2 lapis, 4 head, `d_model=32`, `dim_feedforward=2*d_model`, pre-norm. Keluaran: logit `[N, 8]`. Parameter: 18.280.
- Standarisasi per koordinat memakai statistik data latih saja.
- Potongan tangan (citra) belum dipakai: `data.muat()` hanya membawa landmark.

## Alasan optimizer

**AdamW**, `lr=2e-3`, `weight_decay=1e-2`, jadwal OneCycle (pemanasan 10 %).

- Transformer peka terhadap skala gradien; Adam menyesuaikan laju belajar per parameter sehingga lebih stabil daripada SGD pada data kecil (298 sampel latih).
- AdamW memisahkan weight decay dari pembaruan gradien, jadi penalti bobot bekerja sebagaimana mestinya (pada Adam biasa, L2 ikut diskalakan oleh momen adaptif).
- OneCycle (naik lalu turun) membantu model tanpa pemanasan yang lama menghindari lonjakan awal.

## Regularisasi

- Dropout 0,1 pada lapisan encoder.
- Weight decay 0,01 lewat AdamW.
- Pre-norm (`norm_first=True`) dan LayerNorm akhir untuk menjaga kestabilan latihan.
- Ukuran model kecil (`d_model=32`, 2 lapis) sebagai pembatas kapasitas.

## Hasil Sprint 1 (seed 1, data primer meja)

Perintah: `PROTOKOL_SUMBER=aktual python models/123450032/run.py --seed 1` lalu `python models/123450032/evaluasi_partisipan.py --seed 1`.

- `val_acc = 0.272727`, `val_macro_f1 = 0.277679`, `n_val = 33`, durasi 9,8 detik (batas 20 menit).
- `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` (sama dengan `data/MANIFEST.json`). Data latih/validasi: 298 / 33.
- Pembanding non-DL tim (Random Forest + sudut sendi, 93 fitur, seed 2026), split yang sama: `val_acc = 0.424242`, `val_macro_f1 = 0.346861`. Transformer belum mengungguli pembanding.

F1 per partisipan pada validasi acak 10 % (jumlah sampel sangat kecil, sangat berderau):

| Partisipan | n | Transformer acc | Transformer macro-F1 | RF macro-F1 |
|---|---|---|---|---|
| P01 | 4 | 0,7500 | 0,6667 | 0,6000 |
| P02 | 14 | 0,2857 | 0,2321 | 0,2604 |
| P04 | 4 | 0,0000 | 0,0000 | 0,2000 |
| P05 | 7 | 0,0000 | 0,0000 | 0,0000 |
| P06 | 4 | 0,5000 | 0,4000 | 1,0000 |

Catatan: split acak 10 % menaruh frame dari partisipan yang sama di latih dan validasi, jadi angka ini
tidak menjawab "model baru pada partisipan baru". Itu diuji di Sprint 2 dengan split per partisipan (S1).

## Pencarian hyperparameter (tabel)

Satu faktor per percobaan dari konfigurasi dasar, evaluasi S1 (leave-one-participant-out, 5 lipatan),
3 seed, metrik rerata macro-F1 antar-partisipan.

<!-- Tabel dari results/123450032/ablasi/ringkasan.md -->

| Kode | Konfigurasi | macro-F1 antar-partisipan | acc | Δ F1 vs dasar | seed | parameter | durasi/seed (s) |
|---|---|---|---|---|---|---|---|
| dasar | Konfigurasi resmi: CLS, dengan embedding posisi, 2 lapis, d_model 32 | 0.1141 ± 0.0097 | 0.1627 ± 0.0095 | — | 3 | 18280 | 18 |
| T_d16 | d_model 16 | 0.0871 ± 0.0051 | 0.1455 ± 0.0184 | -0.0271 * | 3 | 5048 | 15 |
| T_d64 | d_model 64 | 0.0878 ± 0.0196 | 0.1253 ± 0.0227 | -0.0264 * | 3 | 69320 | 23 |
| T_L1 | 1 lapis encoder | 0.1134 ± 0.0144 | 0.1588 ± 0.0154 | -0.0007 | 3 | 9736 | 9 |
| T_L3 | 3 lapis encoder | 0.0991 ± 0.0066 | 0.1489 ± 0.0199 | -0.0151 * | 3 | 26824 | 25 |
| T_do02 | dropout 0,2 | 0.0895 ± 0.0133 | 0.1415 ± 0.0143 | -0.0246 * | 3 | 18280 | 17 |
| T_do03 | dropout 0,3 | 0.0744 ± 0.0099 | 0.1344 ± 0.0149 | -0.0398 * | 3 | 18280 | 17 |
| T_lr1e-3 | learning rate 1e-3 | 0.0837 ± 0.0038 | 0.1380 ± 0.0186 | -0.0305 * | 3 | 18280 | 18 |
| T_lr5e-3 | learning rate 5e-3 | 0.1131 ± 0.0409 | 0.1586 ± 0.0441 | -0.0011 | 3 | 18280 | 17 |

**Kesimpulan pencarian hyperparameter:** Tidak ada variasi `d_model`, jumlah lapis, dropout, atau learning rate yang melampaui konfigurasi dasar (`0.1141 ± 0.0097`) di luar derau antar seed pada protokol S1, sehingga konfigurasi dasar dipertahankan.

Rentang: `d_model` ∈ {16, 32, 64}, lapis ∈ {1, 2, 3}, dropout ∈ {0,1; 0,2; 0,3}, LR ∈ {1e-3; 2e-3; 5e-3}.
Grid penuh (81 kombinasi) tidak dijalankan karena anggaran waktu; yang dijalankan hanya variasi satu faktor.

## Ablation (>= 2)

1. **Token CLS vs mean pooling** (`A1_mean`): keluaran token CLS (dasar) dibandingkan rata-rata 21 token titik.
2. **Embedding posisi** (`A2_tanpa_pos`): dengan embedding posisi (identitas sendi) dibandingkan tanpa (21 token sebagai himpunan).
3. **Normalisasi pose** (`A3_norm_pose`, opsional): pusat di pergelangan dan skala tangan (`sesi.normalkan_pose`, tanpa pencerminan karena sisi tangan per partisipan tidak dimuat).
4. **Split acak S0 vs per partisipan S1** (`A4_split_acak`): mengukur seberapa besar skor naik karena kebocoran partisipan.
5. **Uji geser label G0 vs G1 (+0/+1/+2/+3 kondisi)** (utama, RF + sudut sendi, 1 seed = 2026, S1): menguji apakah ada puncak penyelarasan waktu antara label kondisi dan bingkai kamera.

| Kode | Konfigurasi | macro-F1 antar-partisipan | acc | Δ F1 vs dasar | seed | parameter | durasi/seed (s) |
|---|---|---|---|---|---|---|---|
| dasar | Konfigurasi resmi: CLS, dengan embedding posisi, 2 lapis, d_model 32 | 0.1141 ± 0.0097 | 0.1627 ± 0.0095 | — | 3 | 18280 | 18 |
| A1_mean | Ablation 1: mean pooling (tanpa token CLS) | 0.1058 ± 0.0266 | 0.1577 ± 0.0231 | -0.0083 | 3 | 18216 | 16 |
| A2_tanpa_pos | Ablation 2: tanpa embedding posisi | 0.0899 ± 0.0159 | 0.1251 ± 0.0163 | -0.0243 * | 3 | 17576 | 17 |
| A3_norm_pose | Ablation 3 (opsional): normalisasi pose (cermin, pergelangan, skala) | 0.1097 ± 0.0036 | 0.1540 ± 0.0062 | -0.0045 | 3 | 18280 | 18 |
| A4_split_acak | Ablation 4: split acak 10 % (S0), bukan per partisipan | 0.1823 ± 0.0721 | 0.2424 ± 0.0802 | — | 3 | 18280 | 4 |
| RF | Pembanding non-DL: Random Forest + sudut sendi (seed 2026) [fitur sudut sendi tim (93 fitur)] | 0.1150 ± 0.0000 | 0.1358 ± 0.0000 | +0.0008 | 1 | — | 1 |

Tabel uji geser label (`G0` vs `G1`, RF + sudut sendi, seed 2026, S1):

| Varian geser | Jumlah sampel | acc antar-partisipan | macro-F1 antar-partisipan |
|---|---|---|---|
| G0 (geser +0 kondisi) | 332 | 0.1358 | 0.1150 |
| G1 (geser +1 kondisi) | 327 | 0.1302 | 0.0941 |
| G1 (geser +2 kondisi) | 322 | 0.1288 | 0.0822 |
| G1 (geser +3 kondisi) | 316 | 0.1394 | 0.0954 |

**Kesimpulan tiap ablation:**
- `A1_mean` (CLS vs mean pooling): Penggunaan token CLS sedikit lebih tinggi dan lebih stabil daripada mean pooling (`0.1141 ± 0.0097` vs `0.1058 ± 0.0266`), meski keduanya masih setara tebakan acak (0.125).
- `A2_tanpa_pos` (embedding posisi): Menghapus embedding posisi menurunkan macro-F1 (`-0.0243`), menunjukkan identitas sendi membantu representasi, namun belum cukup mengangkat kinerja di atas acak.
- `A3_norm_pose` (normalisasi pose): Normalisasi pergelangan dan skala menghasilkan skor serupa tanpa perbaikan (`0.1097 ± 0.0036` vs `0.1141 ± 0.0097`).
- `A4_split_acak` (S0 vs S1): Split acak `S0` menaikkan skor menjadi `0.1823 ± 0.0721` (acc `0.2424 ± 0.0802`) dibanding split per partisipan `S1` (`0.1141 ± 0.0097`), membuktikan skor tinggi pada S0 berasal dari kebocoran identitas partisipan.
- `G0` vs `G1` (uji geser label): Akurasi dan macro-F1 tetap rata di sekitar tebakan acak (`0.1288`–`0.1394` acc) tanpa puncak tajam pada geser +0/+1/+2/+3, menandakan lemahnya sinyal gestur pada rekaman ~1 fps.

## Catatan Khusus Jalur Transformer (MediaPipe & Modalitas)

- **Versi MediaPipe:** `mediapipe 1.2.3` (`hand_landmarker.task` float16, 21 titik koordinat `x, y, z` per frame).
- **Rasio gagal deteksi:** Dari 658 bingkai kandidat (setelah membuang 1 detik pertama), 326 bingkai ditolak karena tangan tidak terdeteksi (**49,54%** gagal deteksi; 332/658 = **50,46%** terdeteksi pada `data/aktual/gestur_primer_ringkasan.json` lokal; pada `data/MANIFEST.json` tercatat 331/658 = 50,30% terdeteksi, 49,70% gagal).
- **ROI tangan vs badan atas:** `src.protokol.data.muat()` hanya memuat 21 titik landmark tangan (`[N, 21, 3]`), bukan piksel RGB badan atas (`P0`), sehingga perbandingan langsung piksel badan atas vs ROI/titik tangan tidak dijalankan di jalur ini; merujuk temuan tim (`reports/tim.md`), fitur 21 titik MediaPipe (`P1`, `0,1839`) sedikit di atas RGB badan atas (`P0`, `0,1451`), namun keduanya masih di sekitar tebakan acak.

## Hasil 3 seed konfigurasi akhir

Perintah (evaluasi split S0 `PROTOKOL_SUMBER=aktual`, `n_val=33`):

```bash
$env:PROTOKOL_SUMBER="aktual"; python run_all.py --seeds 1 2 3 --hanya 123450032 --tanpa-baseline
```

| Seed | val_acc | val_macro_f1 | durasi (s) | perangkat |
|---|---|---|---|---|
| 1 | 0.3333 | 0.2596 | 7 | cpu laptop |
| 2 | 0.1818 | 0.1170 | 6 | cpu laptop |
| 3 | 0.2121 | 0.1704 | 6 | cpu laptop |
| **Rerata ± std** | **0.2424 ± 0.0802** | **0.1823 ± 0.0721** | **6.3** | — |

F1 per partisipan pada protokol yang benar (S1 leave-one-participant-out, 3 seed):

| Model | P01 | P02 | P04 | P05 | P06 | rerata ± std antar-partisipan |
|---|---|---|---|---|---|---|
| dasar | 0.097 ± 0.043 | 0.145 ± 0.054 | 0.065 ± 0.040 | 0.110 ± 0.015 | 0.154 ± 0.052 | 0.114 ± 0.036 |
| RF | 0.076 ± 0.000 | 0.161 ± 0.000 | 0.221 ± 0.000 | 0.087 ± 0.000 | 0.030 ± 0.000 | 0.115 ± 0.075 |

Jumlah sampel uji per partisipan: P01 = 80, P02 = 84, P04 = 36, P05 = 82, P06 = 50.

**Diagnostik:** Pada protokol S1 yang benar (tanpa kebocoran partisipan), konfigurasi akhir Transformer menghasilkan macro-F1 `0.1141 ± 0.0097` (setara tebakan acak `0.125`), sehingga `--final` (data uji) tidak dijalankan di Sprint 2.

Catatan `data_hash`: `results/123450032/metrics.json` lokal mencatat `1150045b5a6138cdfab7328c10b42243` (berasal dari berkas lokal `data/aktual/gestur_primer.npz` dengan 332 sampel), sedangkan `data/MANIFEST.json` tim mencatat `1eb2c0788c58a99821d9b44aea1f7c48` (331 sampel).

## Keterbatasan data aktual

- Frame kandidat 658 (setelah buang 1 detik pertama); hanya 331 frame menghasilkan 21 landmark (50,3 %).
- P03 dan P07: seluruh frame blok tersebut hitam, 0 landmark. P08: tidak ada frame sama sekali. Partisipan terpakai: P01, P02, P04, P05, P06.
- Laju rekaman web ~1 frame/detik untuk gestur 3 detik; temuan tim (`reports/tim.md`) menunjukkan sinyal gestur lemah, sehingga selisih kecil antar konfigurasi tidak bermakna.
- Pemilihan konfigurasi dan pelaporan memakai lipatan yang sama, jadi skor terbaik cenderung optimistis.

Catatan teknis: `run.py` meneruskan `PYTHONIOENCODING=utf-8` ke penilai agar karakter `→` tidak gagal dicetak pada konsol Windows.