# Catatan model 122450125

## Alasan optimizer

Optimizer yang digunakan dalam model adalah **AdamW** dengan learning rate sebesar `0.002` dan weight decay sebesar `0.0001` (`1e-4`). AdamW dipilih karena menggunakan mekanisme *adaptive learning rate* untuk menyesuaikan pembaruan parameter berdasarkan estimasi gradien. Selain itu, AdamW menerapkan *weight decay* secara terpisah dari pembaruan gradien sehingga membantu mengendalikan kompleksitas model dan mengurangi risiko *overfitting*.

## Regularisasi

1. **Standarisasi fitur (dari data latih saja):** Setiap koordinat landmark $(21 \times 3)$ distandarisasi menggunakan rata-rata dan simpangan baku data latih untuk menjaga kestabilan gradien tanpa kebocoran data validasi.
2. **Batch Normalization (`BatchNorm1d`):** Diterapkan setelah lapisan linear (`128` dan `64`) untuk menstabilkan distribusi aktivasi selama pelatihan.
3. **Dropout (`0.3` dan `0.2`):** Mematikan sebagian neuron secara acak pada lapisan *backbone* (`128` $\rightarrow$ `64`) agar representasi fitur tidak bergantung pada satu jalur tertentu.
4. **Weight Decay (`1e-4`):** Regularisasi $L_2$ terpisah pada AdamW untuk membatasi besar bobot.

## Pencarian hyperparameter (tabel)

| Eksperimen | Arsitektur | LR | Weight Decay | Dropout | Val Acc | Val Macro-F1 | Durasi (s) | Keterangan |
|---|---|---|---|---|---|---|---|---|
| **TL-MLP (Sprint 1)** | **63 → 128 → 64 → 8** | **0.002** | **1e-4** | **0.3, 0.2** | **0.3333** | **0.2738** | **16.7** | **Dataset primer meja (`n_val=33`, seed 1)** |

*(Pencarian hyperparameter lanjutan dan adaptasi MobileNet pada potongan citra tangan akan dilanjutkan pada Sprint 2).*

## Ablation (>= 2)

| Varian | Sumber / Kondisi | Val Acc | Val Macro-F1 | Kesimpulan |
|---|---|---|---|---|
| **MobileNetV3-Small (ROI 224×224)** | Simulasi (`n_val=83`) | 0.1446 | 0.0983 | Setara tebakan acak (12.5%) karena laju kamera 1 fps & 38.23% frame tanpa deteksi tangan. |
| **TransferMLPGesture (63 fitur pose)** | Aktual (`n_val=33`, seed 1) | 0.3636 | 0.2807 | Representasi 21 titik MediaPipe lebih stabil daripada piksel ROI mentah pada jumlah sampel terbatas. |

## Hasil 3 seed konfigurasi akhir

| Seed | Val Acc | Val Macro-F1 |
|---|---|---|
| Seed 1 | 0.363636 | 0.280709 |
| Seed 2 | 0.303030 | 0.246398 |
| Seed 3 | 0.303030 | 0.242351 |
| **Rerata ± SB** | **0.3232 ± 0.0350** | **0.2565 ± 0.0211** |
