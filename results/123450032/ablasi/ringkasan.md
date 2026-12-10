# Ringkasan sweep Transformer 123450032 (2026-12-10 10:14)

Data: `data/aktual/gestur_primer.npz`, 332 sampel, partisipan P01, P02, P04, P05, P06. Tebakan acak 8 kelas = 0.125. Rerata ± simpangan baku (ddof=1) antar seed; `*` = |Δ| lebih besar dari simpangan baku kedua konfigurasi (indikasi kasar, bukan uji signifikansi).

## Ablation

| Kode | Konfigurasi | macro-F1 antar-partisipan | acc | Δ F1 vs dasar | seed | parameter | durasi/seed (s) |
|---|---|---|---|---|---|---|---|
| dasar | Konfigurasi resmi: CLS, dengan embedding posisi, 2 lapis, d_model 32 | 0.1141 ± 0.0097 | 0.1627 ± 0.0095 | — | 3 | 18280 | 18 |
| A1_mean | Ablation 1: mean pooling (tanpa token CLS) | 0.1058 ± 0.0266 | 0.1577 ± 0.0231 | -0.0083 | 3 | 18216 | 16 |
| A2_tanpa_pos | Ablation 2: tanpa embedding posisi | 0.0899 ± 0.0159 | 0.1251 ± 0.0163 | -0.0243 * | 3 | 17576 | 17 |
| A3_norm_pose | Ablation 3 (opsional): normalisasi pose (cermin, pergelangan, skala) | 0.1097 ± 0.0036 | 0.1540 ± 0.0062 | -0.0045 | 3 | 18280 | 18 |
| A4_split_acak | Ablation 4: split acak 10 % (S0), bukan per partisipan | 0.1823 ± 0.0721 | 0.2424 ± 0.0802 | — | 3 | 18280 | 4 |
| RF | Pembanding non-DL: Random Forest + sudut sendi (seed 2026) [fitur sudut sendi tim (93 fitur)] | 0.1150 ± 0.0000 | 0.1358 ± 0.0000 | +0.0008 | 1 | — | 1 |

## Pencarian hyperparameter (satu faktor per percobaan, S1)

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

## F1 per partisipan (S1, rerata ± simpangan baku antar seed)

| Model | P01 | P02 | P04 | P05 | P06 | rerata ± std antar-partisipan |
|---|---|---|---|---|---|---|
| dasar | 0.097 ± 0.043 | 0.145 ± 0.054 | 0.065 ± 0.040 | 0.110 ± 0.015 | 0.154 ± 0.052 | 0.114 ± 0.036 |
| RF | 0.076 ± 0.000 | 0.161 ± 0.000 | 0.221 ± 0.000 | 0.087 ± 0.000 | 0.030 ± 0.000 | 0.115 ± 0.075 |

Jumlah sampel uji per partisipan: P01 = 80, P02 = 84, P04 = 36, P05 = 82, P06 = 50

## Rekomendasi

Tidak ada konfigurasi penyetelan yang unggul di luar derau antar seed; pertahankan konfigurasi dasar (resmi).

Catatan: pemilihan konfigurasi dan pelaporan memakai lipatan yang sama, jadi angka terbaik cenderung optimistis; data sangat kecil, sehingga selisih kecil tidak bermakna.
