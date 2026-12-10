# Catatan TL 122450130 — Transfer Learning

## Posisi kode

Implementasi TL asli ada di `models/122450125/run.py` dan **tidak diubah**. Runner `models/122450130/tl/run_tl.py` adalah salinan yang hanya mengubah `NIM` dan folder keluaran, sehingga seluruh artefak TL berada di `results/122450130/tl/`. Artefak CNN di `results/122450130/metrics.json` dan `models/122450130/run.py` tetap utuh.

## Konteks Sprint 2

- **Data Sprint 1 apa adanya**: 333 sampel, 5 partisipan (P01–P05), 193/240 kondisi terisi. Tidak ada pengambilan data ulang.
- **Split beku per partisipan**: latih P01–P03 (166 sampel), validasi P04 (83 sampel), uji P05 (84 sampel) **disisihkan**. `--final` tidak dijalankan.
- **Backbone**: MobileNetV3-Small pralatih ImageNet, dibekukan; kepala MLP `576 → 128 → 64 → 8`.
- **Input konfigurasi akhir**: ROI tangan resmi Sprint 1 di `sprint/sprint-1/sesi_simulasi/roi/` (193 citra, satu per kondisi).
- **MediaPipe**: versi `1.3.0`, model `hand_landmarker.task` (float16 v1), `conf=0.1`, `num_hands=1`, mode VIDEO.

### Deteksi tangan MediaPipe

| Butir | Nilai |
|---|---|
| Frame total | 1670 |
| Frame terlihat (tidak gelap) | 1049 (62,81%) |
| Frame dengan tangan terdeteksi | 648 |
| Rasio deteksi dari frame terlihat | **61,77%** |
| Rasio deteksi dari frame total | **38,80%** |
| Sampel dataset yang berasal dari frame bertangan | 333/333 (100%, hasil seleksi pemotong) |

| Peserta | Frame terlihat | Tangan terdeteksi | Persen |
|---|---:|---:|---:|
| P01 | 240 | 97 | 40,42% |
| P02 | 200 | 65 | 32,50% |
| P03 | 193 | 163 | 84,46% |
| P04 | 214 | 158 | 73,83% |
| P05 | 202 | 165 | 81,68% |

Kegagalan deteksi paling besar pada P01/P02. Dataset hanya mengambil frame yang tangannya terdeteksi, sehingga 333 sampel tidak mewakili 1.670 frame mentah; angka 61,77% adalah batas cakupan rekaman, bukan performa model.

Cache `landmark_mentah.npz` dibuat 26 Nov 2026 dan tidak menyimpan versi MediaPipe. Verifikasi ulang seluruh 1.049 frame dengan MediaPipe 1.3.0 pada 7 Des 2026 menghasilkan **648 deteksi**, sama dengan cache (`models/122450130/tl/verifikasi_deteksi.py`).

## Alasan optimizer

Optimizer yang digunakan adalah **AdamW** dengan learning rate `0.002` dan weight decay `0.0001` (`1e-4`). AdamW dipilih karena menggunakan *adaptive learning rate* untuk menyesuaikan pembaruan parameter berdasarkan estimasi gradien. Selain itu, AdamW menerapkan *weight decay* secara terpisah dari pembaruan gradien sehingga membantu mengendalikan kompleksitas model dan mengurangi risiko *overfitting* pada data kecil (166 sampel latih).

## Regularisasi

1. **Backbone dibekukan**: seluruh bobot MobileNetV3-Small `requires_grad=False`; hanya kepala MLP yang dilatih. Ini membatasi jumlah parameter yang bisa menghafal 166 sampel.
2. **Batch Normalization (`BatchNorm1d`)**: setelah lapisan linear `128` dan `64` untuk menstabilkan distribusi aktivasi fitur ImageNet.
3. **Dropout (`0.3` dan `0.2`)**: mematikan sebagian neuron pada kepala klasifikasi.
4. **Weight Decay (`1e-4`)**: regularisasi L2 terpisah pada AdamW.
5. **Split per partisipan**: tidak ada identitas partisipan yang muncul di latih dan validasi sekaligus. Ini regularisasi paling penting pada data 5 orang (lihat ablation S0 vs S1).

## Ablation

Ablation dijalankan dengan **satu seed** pada P01–P04 saja (P05 tetap tersisih), memakai backbone dan kepala yang sama. Skrip: `models/122450130/tl/ablasi.py`; keluaran mentah: `models/122450130/tl/hasil/ablasi.json` dan `ablasi.md`.

### G — Uji geser label (G0–G3)

Fitur ROI tangan **per bingkai** (crop ulang dari 21 landmark) + StandardScaler + NearestCentroid, GroupKFold 4 lipat per partisipan. Satu langkah geser ≈ 0,998 detik (interval terukur), jadi G1–G3 adalah jendela +1/+2/+3 detik, bukan +1 bingkai video.

| Varian | Offset | Akurasi | Macro-F1 |
|---|---:|---:|---:|
| G0 | +0 | 0,1165 | 0,0989 |
| G1 | +1 | 0,1365 | 0,1355 |
| G2 | +2 | 0,1486 | 0,1389 |
| G3 | +3 | 0,1325 | 0,1245 |

**Kesimpulan:** tidak ada puncak di G0 — F1(G0) = 0,0989 justru lebih rendah dari G1–G3 (0,1245–0,1389), dan semua nilai berada di sekitar peluang acak 0,125; fitur ROI tidak membawa sinyal gestur yang selaras dengan label.

### P — Badan atas (P0) vs ROI tangan (P1)

Kepala TL dilatih dengan seed 1, GroupKFold 4 lipat pada P01–P04. P0 memakai 90% atas bingkai RGB; P1 memakai ROI tangan.

| Varian | Input | Akurasi | Macro-F1 |
|---|---|---|---|
| P0 | RGB badan atas (atas 90% bingkai) | 0,1446 | 0,1195 |
| P1 | ROI tangan resmi Sprint 1 (satu per kondisi) | **0,1647** | **0,1589** |
| P1′ | ROI tangan per bingkai (crop ulang) | 0,1245 | 0,1095 |

**Kesimpulan:** ROI tangan resmi sedikit lebih baik dari badan atas (macro-F1 0,1589 vs 0,1195), tetapi selisih 0,039 masih di dalam derau data dan kedua modalitas berada dekat peluang acak; ROI resmi dipilih karena sekaligus artefak Sprint 1 yang sudah tersedia.

### S — Split acak (S0) vs split per partisipan (S1)

Kepala TL yang sama pada fitur ROI resmi.

| Varian | Akurasi | Macro-F1 |
|---|---:|---:|
| S0 — acak per contoh | 0,7108 | 0,7009 |
| S1 — per partisipan | 0,1647 | 0,1589 |

**Kesimpulan:** split acak per contoh membesarkan macro-F1 sebesar 0,542 (0,7009 vs 0,1589), membuktikan skor tinggi pada split acak berasal dari menghafal identitas partisipan, bukan gestur; hanya S1 yang sah untuk klaim performa.

## Hasil 3 seed konfigurasi akhir

Konfigurasi: ROI resmi + MobileNetV3-Small beku + kepala MLP, split beku P01–P03/P04. Dijalankan dengan `models/122450130/tl/finalkan.py` (memanggil `run_tl.py --seed N`), tanpa `--final`.

| Seed | val_acc | val_macro_f1 | Durasi (s) |
|---:|---:|---:|---:|
| 1 | 0,120482 | 0,081938 | 10,1 |
| 2 | 0,108434 | 0,055682 | 10,0 |
| 3 | 0,072289 | 0,018293 | 10,1 |
| **Rerata ± simpangan baku** | **0,1004 ± 0,0251** | **0,0520 ± 0,0320** | **10,07** |

**Kesimpulan:** seluruh seed berada pada atau di bawah peluang acak 8 kelas (akurasi 0,125), konsisten dengan diagnostik Sprint 2 bahwa sinyal gestur hilang di tingkat akuisisi. Angka ini bukan klaim peningkatan; tiga seed dijalankan sebagai dokumentasi konfigurasi akhir.

## Batas dan catatan hash

- **Berkas resmi 331 sampel tidak ada di mesin ini.** `src.common.evaluate` menghitung `data_hash` dari salinan lokal `data/aktual/gestur_primer.npz` = `01ac48653649b59c2590962f3492e9a1`, sedangkan `data/MANIFEST.json` mencantumkan `1eb2c0788c58a99821d9b44aea1f7c48`. Sesuai DoD, `metrics.json` memakai `1eb2…`; nilai lokal dan hash sesi dicatat di `data_hash_lokal` dan `data_hash_sesi`.
- Dataset sesi yang benar-benar dipakai: `e5f6a5b0c2789053b1a2f645a5bf3859`, cocok dengan `MANIFEST.sesi_simulasi.data_hash`.
- 47/240 kondisi tanpa sampel; P06/P07/P08 tidak muncul di rekaman; laju rekaman ≈1 fps untuk kondisi 3 detik.
- P05 tidak dipakai untuk ablation, pemilihan konfigurasi, maupun evaluasi; `n_test = 0`.
- ROI resmi hanya satu per kondisi, sehingga beberapa sampel berbagi citra yang sama. Ini keterbatasan artefak Sprint 1, bukan kebocoran antar-partisipan.
- Baris TL di `reports/tim.md` dan `reports/hasil_komparasi_simulasi.md` masih memuat angka sebelum koreksi hash sesi (`2122…`); angka yang berlaku adalah tabel 3 seed di atas (hash sesi `e5f6…`).
- Metrik TL disimpan di `results/122450130/tl/metrics.json` karena `results/122450130/metrics.json` adalah artefak CNN yang tidak boleh ditimpa.

## Reproduksi

```bash
python models/122450130/tl/ablasi.py       # G0–G3, P0/P1, S0/S1 (seed 1)
python models/122450130/tl/finalkan.py     # seed 1, 2, 3 + metrics.json kanonis
```

Berkas hasil: `results/122450130/tl/metrics.json`, `metrics_seed{1,2,3}.json`, `pred_val_seed{1,2,3}.npy`, `ringkasan_3seed.json`.
