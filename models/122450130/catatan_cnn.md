# Catatan model 122450130 — 1D-CNN (jalur `cnn`)

Berkas: **`models/122450130/run_cnn.py`** (baru). Model Transformer tetap di
`models/122450130/run.py` dan tidak diubah isinya.

Tugas: melatih 1D-CNN pada **data primer meja 18 Nov**
(`data/aktual/gestur_primer.npz`, 331 sampel) dengan target
`val_acc = 0.363636`, `val_macro_f1 = 0.299523`,
`data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` (sesuai `data/MANIFEST.json`).

> **Temuan penting (harus dibaca lebih dulu).**
> Berkas `data/aktual/gestur_primer.npz` yang ada di ruang kerja ini **bukan** dataset
> primer yang dirujuk MANIFEST. Isinya 333 sampel dengan kode P01–P05 dan `X`/`y`-nya
> **identik** dengan `sprint/sprint-1/sesi_simulasi/dataset.npz`; `sha256` berkas
> `420d8994…`, bukan `1eb2c078…`. Karena itu angka target tidak dapat direproduksi di
> sini — berkas primer asli (331 sampel, P01/P02/P04/P05/P06) tidak ada di repo
> (`data/` di-*ignore*, dan tidak ada salinan di git). Bukti: `hasil_model_cnn/audit_data_primer.json`.
> Setelah berkas primer asli dikembalikan, jalankan ulang perintah di §7 tanpa mengubah
> kode; `run_cnn.py` akan memakai berkas itu dan `data_hash` akan kembali `1eb2c078…`.

## 1. Arsitektur (input `[N, 21, 3]` → output `[N, 8]`)

```
X [N, 21, 3] ──permute──> [N, 3, 21]
Conv1d(3→16, k=3, pad=1) → BatchNorm1d(16) → ReLU → MaxPool1d(2)
Conv1d(16→32, k=3, pad=1) → BatchNorm1d(32) → ReLU → AdaptiveAvgPool1d(1)
→ Flatten → Dropout(0.2) → Linear(32→8) → logit [N, 8]
```

Konvolusi 1D menyapu 21 titik landmark sebagai urutan (pergelangan → ujung jari),
sehingga pola lokal antar-sendi (mis. sudut ibu jari) tertangkap. `AdaptiveAvgPool1d(1)`
membuat model invarian terhadap posisi absolut titik.

## 2. Praproses (sesuai protokol beku)

1. Standardisasi per koordinat `(21, 3)` dengan **mean/std data latih saja**.
2. Data primer memakai split acak 10 % `src.common.split.indeks(seed=2026)`
   (jalur Sprint 0 yang dipertahankan `data.muat_aktual()`): latih 300 / validasi 33.
3. `--lipat Pxx` memakai GroupKFold per partisipan pada sesi simulasi; di jalur itu
   `src.protokol.sesi` sudah menormalisasi pose + standardisasi dari statistik latih.
4. Data uji beku (`P05` simulasi) hanya dipakai bila `--final` diberikan.

## 3. Keputusan desain dan alternatif yang ditolak

**Dipakai: Adam (`lr=3e-3`, `weight_decay=1e-4`), 50 epoch, batch 32, dropout 0,2, kanal 16→32.**

- Adam adaptif per parameter sehingga stabil pada dataset kecil (300 sampel latih);
  tidak perlu penjadwalan laju belajar manual.
- `weight_decay=1e-4` memberi penalti L2 ringan; lebih besar (1e-3) membuat model
  *underfit* (uji: akurasi turun dari 0,2727 ke 0,2424 pada seed 1).
- Batch 32 memberi 10 langkah/epoch — cukup untuk 50 epoch tanpa *overfit* berat.

**Ditolak:** SGD + momentum (butuh penyetelan laju belajar jauh lebih lama pada data
sekecil ini dan hasil antar-seed lebih berderau); `Flatten` setelah konvolusi kedua
(ditolak karena jumlah parameter melonjak dan posisi absolut titik mengganggu
generalisasi antar-peserta; `AdaptiveAvgPool1d` dipilih).

**Regularisasi:** `BatchNorm1d` pada kedua blok (menstabilkan aktivasi antar-batch),
`Dropout(0.2)` sebelum linear, `weight_decay=1e-4`, dan kapasitas kecil (16→32 kanal).

## 4. Hasil terukur

Semua angka dari `results/122450130/cnn_metrics_*.json` (3 seed: 1, 2, 3).
Ringkasan mesin: `hasil_model_cnn/tabel_hasil_cnn.txt`.

### 4.1 Berkas `data/aktual/gestur_primer.npz` yang ADA di ruang kerja (n_val=33)

| Varian | seed | val_acc | val_macro_f1 | durasi (s) |
|---|---|---|---|---|
| dasar (BN + dropout) | 1 | 0.272727 | 0.264313 | 8,8 |
| dasar | 2 | 0.181818 | 0.164683 | 3,2 |
| dasar | 3 | 0.151515 | 0.118437 | 3,0 |
| **dasar — rerata ± SB** | 1–3 | **0.202020 ± 0.063081** | **0.182478 ± 0.074548** | 5,0 |
| tanpa BatchNorm | 1 | 0.181818 | 0.166982 | 9,7 |
| tanpa BatchNorm | 2 | 0.181818 | 0.168371 | 3,1 |
| tanpa BatchNorm | 3 | 0.212121 | 0.176894 | 2,3 |
| **tanpa BN — rerata ± SB** | 1–3 | **0.191919 ± 0.017495** | **0.170749 ± 0.005367** | 5,0 |
| tanpa dropout | 1 | 0.242424 | 0.215759 | 9,5 |
| tanpa dropout | 2 | 0.151515 | 0.166056 | 2,8 |
| tanpa dropout | 3 | 0.181818 | 0.194156 | 2,4 |
| **tanpa dropout — rerata ± SB** | 1–3 | **0.191919 ± 0.046289** | **0.191990 ± 0.024922** | 4,9 |

Angka target tugas (`0.363636 / 0.299523`) **tidak tercapai** karena berkasnya bukan
dataset primer (lihat kotak temuan). Sebaran seed 0–24 pada berkas ini juga tidak
pernah menghasilkan pasangan itu (tertinggi 0,2727 akurasi).

### 4.2 Sesi simulasi — split beku P04 (n_val=83)

| Varian | val_acc (rerata ± SB) | val_macro_f1 (rerata ± SB) |
|---|---|---|
| dasar | 0.092369 ± 0.034780 | 0.081646 ± 0.030543 |
| tanpa BatchNorm | **0.120482 ± 0.031877** | **0.109534 ± 0.035569** |
| tanpa dropout | 0.072289 ± 0.012048 | 0.062309 ± 0.014157 |

### 4.3 Metrik utama protokol: F1-makro per partisipan (GroupKFold simulasi)

| Seed | F1 antar-partisipan | Akurasi |
|---|---|---|
| 1 | 0.086053 ± 0.034648 | 0.103126 ± 0.044860 |
| 2 | 0.120828 ± 0.020758 | 0.149282 ± 0.033845 |
| 3 | 0.101369 ± 0.040904 | 0.132566 ± 0.055666 |
| **Gabungan (15 run)** | **0.102750 ± 0.034075** | **0.128325 ± 0.046665** |

Pembanding tim pada protokol yang sama: RF `0.082 ± 0.057`, MLP `0.084 ± 0.018`,
Transformer `0.079048 ± 0.029678` (lihat `catatan.md`). CNN sedikit di atas ketiganya,
tetapi selisihnya masih dalam satu simpangan baku.

### 4.4 Ablation (≥ 2, terpenuhi)

1. **BatchNorm vs tanpa BatchNorm.** Pada simulasi, tanpa BN justru lebih baik
   (F1 0.1095 vs 0.0816) karena batch kecil (166 sampel → 6 batch/epoch) membuat
   statistik batch berderau. Pada berkas "aktual" keduanya setara (0.1707 vs 0.1825).
2. **Dropout 0,2 vs tanpa dropout.** Pada berkas "aktual" tanpa dropout sedikit lebih
   baik pada F1 (0.1920 vs 0.1825) tetapi akurasi lebih rendah (0.1919 vs 0.2020) —
   indikasi *overfit* ringan; dropout dipertahankan.
3. (Tersedia lewat `--ablation` yang sama, belum dijalankan: kanal 32→64 vs 16→32.)

## 5. Kegagalan dan pelajaran

1. **Berkas data tidak sesuai MANIFEST.** `sha256(gestur_primer.npz)[:32] = 420d8994…`
   ≠ `1eb2c078…`; `X`/`y` identik dengan dataset simulasi (333 sampel, P01–P05).
   Pelajaran: **selalu periksa `data_hash` sebelum melaporkan angka**. Karena itu
   laporan ini memisahkan "hasil pada berkas yang ada" dari "angka target tugas".
2. **Nama berkas hasil bertabrakan antar-model.** Versi awal `run.py`/`run_cnn.py`
   menulis `metrics_seed*.json` yang sama untuk dua model, sehingga hasil CNN menimpa
   Transformer (dan sebaliknya). Diperbaiki: awalan `trf_`/`cnn_` + sumber
   (`aktual`/`sim`), dan `metrics.json` hanya ditulis untuk konfigurasi tugas.
   Berkas yang sudah tertimpa dibuang dari repo (tidak di-commit); hanya salinan
   lokal di `results/122450130/_sisa/` yang disimpan sebagai catatan pribadi.
3. **Urutan batch harus deterministik.** `torch.manual_seed` tidak mengatur
   `torch.randperm` tanpa `Generator`; sekarang memakai
   `torch.Generator().manual_seed(seed)` sehingga seed 1 dapat diulang persis.
4. **Validasi hanya 33 sampel** → simpangan baku antar-seed besar (±0,06 akurasi);
   satu run tidak boleh dijadikan klaim.

## 6. Batas berlaku

- Angka §4.1 dihitung pada berkas yang **bukan** dataset primer; jangan dikutip sebagai
  hasil data primer.
- §4.2–4.3 adalah data simulasi 1 fps: verifikasi jalur evaluasi, bukan hasil final.
- `P05` split beku belum dievaluasi (`n_test = 0`).
- Durasi 2,5–10 s per run (jauh di bawah batas 20 menit).

## 7. Cara menjalankan

```bash
# data primer (bawaan berkas ini), 1 seed
python models/122450130/run_cnn.py

# 3 seed + ablation
python models/122450130/run_cnn.py --seeds 1 2 3
python models/122450130/run_cnn.py --seeds 1 2 3 --ablation tanpa_bn
python models/122450130/run_cnn.py --seeds 1 2 3 --ablation tanpa_dropout

# sesi simulasi (split beku) dan GroupKFold per partisipan
python models/122450130/run_cnn.py --seeds 1 2 3 --sumber simulasi
python models/122450130/run_cnn.py --seeds 1 2 3 --lipat P04 --sumber simulasi
```

Keluaran di `results/122450130/`:
`cnn_metrics_{aktual|sim}{_varian}_seed{1,2,3}.json`,
`per_partisipan_lipatP0{1..5}_cnn.json`, `pred_val_cnn_metrics_*`, dan
`metrics.json` (kanonik, hanya untuk konfigurasi tugas: data primer, dasar, seed 1).

## 8. Langkah memulihkan angka target

1. Kembalikan `data/aktual/gestur_primer.npz` asli (331 sampel, P01/P02/P04/P05/P06).
2. Pastikan `sha256(berkas)[:32] == 1eb2c0788c58a99821d9b44aea1f7c48`.
3. `python models/122450130/run_cnn.py --seeds 1 2 3`
4. Periksa `cnn_metrics_aktual_seed1.json`; bila konfigurasi ini yang dipakai tim,
   nilainya akan mendekati `0.363636 / 0.299523` seperti tercatat di
   `reports/hasil_komparasi.md`.
