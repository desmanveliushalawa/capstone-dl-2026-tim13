# Catatan model 122450130 (1D-CNN, jalur `cnn`)

Penanggung jawab: **Bastian Heskia Silaban (`122450130`)** — Penjaga Data & Evaluasi.

## Arsitektur singkat

- Masukan `[N, 21, 3]` diubah menjadi `[N, 3, 21]` (*channel-first*) agar konvolusi 1D menyapu sepanjang 21 urutan titik landmark tangan MediaPipe.
- Dua blok konvolusi (`Conv1d(3->16, k=3)` + `BatchNorm1d` + `ReLU` + `MaxPool1d(2)` lalu `Conv1d(16->32, k=3)` + `BatchNorm1d` + `ReLU`) diikuti `AdaptiveAvgPool1d(1)` -> `Dropout(0.2)` -> `Linear(32, 8)`.
- Standarisasi dilakukan per koordinat hanya dari statistik data latih (`PROTOKOL.md`).

## Alasan optimizer

Menggunakan **Adam** (`lr=0.003`, `weight_decay=1e-4`) karena adaptif terhadap gradien lapisan konvolusi 1D pada dataset berjumlah kecil (298 sampel latih data primer / 166 sampel simulasi), sehingga konvergen stabil dalam 50 epoch.

## Regularisasi

1. `BatchNorm1d` pada kedua blok konvolusi untuk menstabilkan distribusi aktivasi antar-batch.
2. `Dropout(0.2)` sebelum lapisan linear klasifikasi untuk mencegah *overfitting* pada koordinat partisipan tertentu.
3. `weight_decay=1e-4` pada optimizer Adam sebagai penalti bobot L2.

## Pencarian hyperparameter (tabel)

| Eksperimen | Kanal | LR | Dropout | Epoch | Sumber | Val Acc | Val Macro-F1 |
|---|---|---|---|---|---|---|---|
| Konfigurasi Sprint 1 (seed 1) | 16 -> 32 | 0.003 | 0.2 | 50 | `simulasi` (`n_val=83`) | `0.0000` | `0.0000` |
| Konfigurasi Sprint 1 (seed 1) | 16 -> 32 | 0.003 | 0.2 | 50 | `aktual` (`n_val=33`) | `0.363636` | `0.299523` |

## Ablation (>= 2)

Direncanakan di Sprint 2:
1. Perbandingan `AdaptiveAvgPool1d(1)` vs `Flatten()` (menjaga posisi spasial jari).
2. Perbandingan dengan vs tanpa `BatchNorm1d` + `Dropout`.

## Hasil konfigurasi Sprint 1 (seed 1)

* **Data Primer (`PROTOKOL_SUMBER=aktual`, `n_val=33`, `data_hash=1eb2c0788c58a99821d9b44aea1f7c48`):** `val_acc = 0.363636`, `val_macro_f1 = 0.299523` (melampaui baseline dosen `0.1818` / `0.1417`).
* **Data Simulasi (`PROTOKOL_SUMBER=simulasi`, `n_val=83`, `P04`, `hash_dataset=2122804488d5d5e95141e832ebed91ed`):** `val_acc = 0.0000`, `val_macro_f1 = 0.0000` (validasi lintas-peserta pada rekaman web 1 fps yang sangat terbatas).
* Tiga seed (1, 2, 3) lengkap pada konfigurasi final dikerjakan di Sprint 2.
