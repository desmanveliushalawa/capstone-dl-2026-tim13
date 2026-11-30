# Pemeriksaan Kebocoran Sesi Simulasi — Tim 13

Dihasilkan oleh `models/122450130/meja.py --simulasi periksa`.

- Folder sesi: `models/122450130/hasil_pemotong/sesi_simulasi`
- `hash_dataset`: `2122804488d5d5e95141e832ebed91ed`
- Jumlah sampel: **333**
- Peserta: P01, P02, P03, P04, P05

## Ringkasan split

| Mode | Latih | Validasi | Uji |
|---|---|---|---|
| beku | P01, P02, P03 (166 sampel / 105 kondisi) | P04 (83 sampel / 44 kondisi) | P05 (84 sampel / 44 kondisi) |
| lipat-P01 | P03, P04, P05 (249 sampel / 131 kondisi) | P02 (39 sampel / 30 kondisi) | P01 (45 sampel / 32 kondisi) |
| lipat-P02 | P01, P04, P05 (212 sampel / 120 kondisi) | P03 (82 sampel / 43 kondisi) | P02 (39 sampel / 30 kondisi) |
| lipat-P03 | P01, P02, P05 (168 sampel / 106 kondisi) | P04 (83 sampel / 44 kondisi) | P03 (82 sampel / 43 kondisi) |
| lipat-P04 | P01, P02, P03 (166 sampel / 105 kondisi) | P05 (84 sampel / 44 kondisi) | P04 (83 sampel / 44 kondisi) |
| lipat-P05 | P02, P03, P04 (204 sampel / 117 kondisi) | P01 (45 sampel / 32 kondisi) | P05 (84 sampel / 44 kondisi) |

## Butir pemeriksaan

**82 butir, 0 gagal — LULUS**

| No | Nama | Status | Detail |
|---:|---|---|---|
| 1 | `jumlah_peserta_minimal_3` | LULUS | ["P01", "P02", "P03", "P04", "P05"] |
| 2 | `label_0_sampai_7` | LULUS | {"min": 0, "max": 7} |
| 3 | `tidak_ada_frame_ganda` | LULUS | {"n_sampel": 333, "n_frame_unik": 333} |
| 4 | `setiap_kondisi_satu_peserta` | LULUS | "kondisi = peserta + lampu + gestur + ulangan" |
| 5 | `beku:peserta_latih_uji_terpisah` | LULUS | [] |
| 6 | `beku:peserta_latih_validasi_terpisah` | LULUS | [] |
| 7 | `beku:peserta_validasi_uji_terpisah` | LULUS | [] |
| 8 | `beku:kondisi_latih_uji_terpisah` | LULUS | [] |
| 9 | `beku:kondisi_latih_validasi_terpisah` | LULUS | [] |
| 10 | `beku:kondisi_validasi_uji_terpisah` | LULUS | [] |
| 11 | `beku:frame_latih_uji_terpisah` | LULUS | {"irisan": 0} |
| 12 | `beku:frame_latih_validasi_terpisah` | LULUS | {"irisan": 0} |
| 13 | `beku:frame_validasi_uji_terpisah` | LULUS | {"irisan": 0} |
| 14 | `beku:mean_dari_latih` | LULUS | {"maks_selisih": 3.5067100112584626e-07} |
| 15 | `beku:std_dari_latih` | LULUS | {"maks_selisih": 1.9158754982484538e-07} |
| 16 | `beku:validasi_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [83, 21, 3]} |
| 17 | `beku:uji_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [84, 21, 3]} |
| 18 | `lipat-P01:peserta_latih_uji_terpisah` | LULUS | [] |
| 19 | `lipat-P01:peserta_latih_validasi_terpisah` | LULUS | [] |
| 20 | `lipat-P01:peserta_validasi_uji_terpisah` | LULUS | [] |
| 21 | `lipat-P01:kondisi_latih_uji_terpisah` | LULUS | [] |
| 22 | `lipat-P01:kondisi_latih_validasi_terpisah` | LULUS | [] |
| 23 | `lipat-P01:kondisi_validasi_uji_terpisah` | LULUS | [] |
| 24 | `lipat-P01:frame_latih_uji_terpisah` | LULUS | {"irisan": 0} |
| 25 | `lipat-P01:frame_latih_validasi_terpisah` | LULUS | {"irisan": 0} |
| 26 | `lipat-P01:frame_validasi_uji_terpisah` | LULUS | {"irisan": 0} |
| 27 | `lipat-P01:mean_dari_latih` | LULUS | {"maks_selisih": 6.034895478901348e-07} |
| 28 | `lipat-P01:std_dari_latih` | LULUS | {"maks_selisih": 1.2574126956321763e-07} |
| 29 | `lipat-P01:validasi_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [39, 21, 3]} |
| 30 | `lipat-P01:uji_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [45, 21, 3]} |
| 31 | `lipat-P02:peserta_latih_uji_terpisah` | LULUS | [] |
| 32 | `lipat-P02:peserta_latih_validasi_terpisah` | LULUS | [] |
| 33 | `lipat-P02:peserta_validasi_uji_terpisah` | LULUS | [] |
| 34 | `lipat-P02:kondisi_latih_uji_terpisah` | LULUS | [] |
| 35 | `lipat-P02:kondisi_latih_validasi_terpisah` | LULUS | [] |
| 36 | `lipat-P02:kondisi_validasi_uji_terpisah` | LULUS | [] |
| 37 | `lipat-P02:frame_latih_uji_terpisah` | LULUS | {"irisan": 0} |
| 38 | `lipat-P02:frame_latih_validasi_terpisah` | LULUS | {"irisan": 0} |
| 39 | `lipat-P02:frame_validasi_uji_terpisah` | LULUS | {"irisan": 0} |
| 40 | `lipat-P02:mean_dari_latih` | LULUS | {"maks_selisih": 5.263905480390463e-07} |
| 41 | `lipat-P02:std_dari_latih` | LULUS | {"maks_selisih": 1.0269390993133953e-07} |
| 42 | `lipat-P02:validasi_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [82, 21, 3]} |
| 43 | `lipat-P02:uji_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [39, 21, 3]} |
| 44 | `lipat-P03:peserta_latih_uji_terpisah` | LULUS | [] |
| 45 | `lipat-P03:peserta_latih_validasi_terpisah` | LULUS | [] |
| 46 | `lipat-P03:peserta_validasi_uji_terpisah` | LULUS | [] |
| 47 | `lipat-P03:kondisi_latih_uji_terpisah` | LULUS | [] |
| 48 | `lipat-P03:kondisi_latih_validasi_terpisah` | LULUS | [] |
| 49 | `lipat-P03:kondisi_validasi_uji_terpisah` | LULUS | [] |
| 50 | `lipat-P03:frame_latih_uji_terpisah` | LULUS | {"irisan": 0} |
| 51 | `lipat-P03:frame_latih_validasi_terpisah` | LULUS | {"irisan": 0} |
| 52 | `lipat-P03:frame_validasi_uji_terpisah` | LULUS | {"irisan": 0} |
| 53 | `lipat-P03:mean_dari_latih` | LULUS | {"maks_selisih": 4.1243176740479726e-07} |
| 54 | `lipat-P03:std_dari_latih` | LULUS | {"maks_selisih": 1.1820506040649548e-07} |
| 55 | `lipat-P03:validasi_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [83, 21, 3]} |
| 56 | `lipat-P03:uji_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [82, 21, 3]} |
| 57 | `lipat-P04:peserta_latih_uji_terpisah` | LULUS | [] |
| 58 | `lipat-P04:peserta_latih_validasi_terpisah` | LULUS | [] |
| 59 | `lipat-P04:peserta_validasi_uji_terpisah` | LULUS | [] |
| 60 | `lipat-P04:kondisi_latih_uji_terpisah` | LULUS | [] |
| 61 | `lipat-P04:kondisi_latih_validasi_terpisah` | LULUS | [] |
| 62 | `lipat-P04:kondisi_validasi_uji_terpisah` | LULUS | [] |
| 63 | `lipat-P04:frame_latih_uji_terpisah` | LULUS | {"irisan": 0} |
| 64 | `lipat-P04:frame_latih_validasi_terpisah` | LULUS | {"irisan": 0} |
| 65 | `lipat-P04:frame_validasi_uji_terpisah` | LULUS | {"irisan": 0} |
| 66 | `lipat-P04:mean_dari_latih` | LULUS | {"maks_selisih": 3.5067100112584626e-07} |
| 67 | `lipat-P04:std_dari_latih` | LULUS | {"maks_selisih": 1.9158754982484538e-07} |
| 68 | `lipat-P04:validasi_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [84, 21, 3]} |
| 69 | `lipat-P04:uji_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [83, 21, 3]} |
| 70 | `lipat-P05:peserta_latih_uji_terpisah` | LULUS | [] |
| 71 | `lipat-P05:peserta_latih_validasi_terpisah` | LULUS | [] |
| 72 | `lipat-P05:peserta_validasi_uji_terpisah` | LULUS | [] |
| 73 | `lipat-P05:kondisi_latih_uji_terpisah` | LULUS | [] |
| 74 | `lipat-P05:kondisi_latih_validasi_terpisah` | LULUS | [] |
| 75 | `lipat-P05:kondisi_validasi_uji_terpisah` | LULUS | [] |
| 76 | `lipat-P05:frame_latih_uji_terpisah` | LULUS | {"irisan": 0} |
| 77 | `lipat-P05:frame_latih_validasi_terpisah` | LULUS | {"irisan": 0} |
| 78 | `lipat-P05:frame_validasi_uji_terpisah` | LULUS | {"irisan": 0} |
| 79 | `lipat-P05:mean_dari_latih` | LULUS | {"maks_selisih": 3.685480822746001e-07} |
| 80 | `lipat-P05:std_dari_latih` | LULUS | {"maks_selisih": 1.8535703816269233e-07} |
| 81 | `lipat-P05:validasi_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [45, 21, 3]} |
| 82 | `lipat-P05:uji_dinormalisasi_dengan_stat_latih` | LULUS | {"bentuk": [84, 21, 3]} |
