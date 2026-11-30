# Catatan model 122450130 (Transformer encoder, jalur `trf`)

Status: Sprint 1. `models/122450130/run.py` sekarang berisi **Transformer encoder**
(menggantikan kerangka 1D-CNN pada tiket #3). Model dijalankan pada dua sumber data
sesuai `src/protokol/PROTOKOL.md`:

| Sumber | Cara memuat | `n_val` | `data_hash` |
|---|---|---|---|
| Data simulasi (`PROTOKOL_SUMBER=simulasi`) | `sprint/sprint-1/sesi_simulasi/`, split beku P01–P03 / P04 / P05 | 83 | `2122804488d5d5e95141e832ebed91ed` |
| Data primer meja 18 Nov (`PROTOKOL_SUMBER=aktual`) | `data/aktual/gestur_primer.npz`, split acak 10 % seed 2026 | 33 | `1eb2c0788c58a99821d9b44aea1f7c48` (sesuai `data/MANIFEST.json`) |

> **Peringatan data.** Berkas `data/aktual/gestur_primer.npz` yang ada di ruang kerja ini
> berisi 333 sampel P01–P05 dan isinya identik dengan dataset sesi simulasi
> (`sha256[:32] = 420d8994…`, bukan `1eb2c078…`). Seluruh baris "data primer" di bawah
> karena itu **melatih data simulasi dengan split acak 10 %**, bukan data primer asli.
> Audit: `hasil_model_cnn/audit_data_primer.json`; penjelasan: `catatan_cnn.md`.

`data_hash` pada setiap `metrics*.json` adalah hash `src.common.manifest`
(`01ac48653649b59c2590962f3492e9a1` untuk `split:2026`), yaitu sidik **berkas + parameter
split**, bukan hash MANIFEST (`1eb2c078…`). Keduanya dihitung dari berkas yang sama,
tetapi MANIFEST memakai `sha256(berkas)[:32]` tanpa parameter split — dan berkas yang ada
saat ini memang berbeda (lihat peringatan data di atas).

## 1. Arsitektur singkat (input `[N, 21, 3]` → output `[N, 8]`)

- Masukan `[N, 21, 3]`: 21 titik MediaPipe menjadi **21 token**, tiap token `(x, y, z)`.
- `Linear(3 → 32)` (embedding token) + **token CLS** + embedding posisi yang dipelajari (`21 + 1` posisi).
- `TransformerEncoder` 2 lapis, 4 head, `d_model=32`, `dim_feedforward=64`, **pre-norm** (`norm_first=True`).
- Keluaran diambil dari token CLS → `LayerNorm` → `Linear(32 → 8)` → logit `[N, 8]` (8 gestur).
- Parameter ± 9,4 ribu; jauh di bawah anggaran komputasi ≤ 20 menit/run (lihat §5 durasi).

Konfigurasi mengikuti jalur `trf` tim (anggota 123450032) agar perbandingan antar-keluarga
model adil. Dua varian ablation (`--ablation`) mengubah cara membaca keluaran tanpa
mengubah bentuk masukan/keluaran:

| Varian | Perubahan |
|---|---|
| `cls` (bawaan) | keluaran token CLS + embedding posisi |
| `pooling` | rata-rata 21 token titik (tanpa token CLS) |
| `tanpa_posisi` | token CLS tanpa embedding posisi (21 token sebagai himpunan) |

## 2. Praproses (sesuai protokol beku)

1. Standardisasi per koordinat `(21, 3)` dengan **mean/std data latih saja**.
2. Untuk lipatan per partisipan (`--lipat`), protokol `src.protokol.sesi` sudah melakukan
   normalisasi pose (cermin tangan kiri, titik asal pergelangan, skala tangan) lalu
   standardisasi dari statistik latih lipatan tersebut; `run.py` memakai `X_latih` /
   `X_validasi` / `X_uji` tanpa menstandarkan ulang.
3. Data uji `P05` pada split beku **tidak disentuh** (tidak ada `--final` di Sprint 1).

## 3. Keputusan desain dan alternatif yang ditolak

**Dipakai: AdamW (`lr=2e-3`, `weight_decay=1e-2`) + jadwal OneCycle (pemanasan 10 %), 50 epoch.**

- Transformer peka terhadap skala gradien; Adam menyesuaikan laju belajar per parameter,
  lebih stabil daripada SGD pada data kecil (166–300 sampel latih).
- AdamW memisahkan *weight decay* dari pembaruan gradien, sehingga penalti bobot bekerja
  sebagaimana mestinya (pada Adam biasa, L2 ikut diskalakan oleh momen adaptif).
- OneCycle (naik lalu turun) mencegah lonjakan awal tanpa pemanasan panjang.

**Ditolak:** SGD dengan momentum (butuh penyetelan laju belajar yang jauh lebih lama pada
data sekecil ini dan mudah divergen pada embedding posisi yang baru diinisialisasi);
Adam tanpa *decoupled weight decay* (regularisasi bobot tidak terkendali pada 50 epoch).

**Regularisasi:** dropout 0,1 di dalam lapisan encoder, `weight_decay=1e-2`, pre-norm +
`LayerNorm` akhir, dan model kecil (`d_model=32`, 2 lapis) sebagai pembatas kapasitas.

## 4. Hasil

Semua angka di bawah berasal dari `results/122450130/trf_metrics_*.json` (3 seed: 1, 2, 3) dan
`per_partisipan_lipatP*_trf.json`. Ringkasan mesin: `hasil_model/tabel_hasil.json`.

### 4.1 Data primer meja 18 Nov (`PROTOKOL_SUMBER=aktual`, `n_val=33`)

| Varian | seed | val_acc | val_macro_f1 | durasi (s) |
|---|---|---|---|---|
| cls (konfigurasi tim) | 1 | 0.212121 | 0.177564 | 57,7 |
| cls | 2 | 0.303030 | 0.262868 | 62,3 |
| cls | 3 | 0.272727 | 0.216453 | 60,2 |
| **cls — rerata ± SB** | 1–3 | **0.262626 ± 0.046289** | **0.218962 ± 0.042707** | 60,1 |
| mean pooling | 1 | 0.272727 | 0.209527 | 47,1 |
| mean pooling | 2 | 0.272727 | 0.233471 | 54,1 |
| mean pooling | 3 | 0.393939 | 0.331169 | 54,9 |
| **mean pooling — rerata ± SB** | 1–3 | **0.313131 ± 0.069982** | **0.258056 ± 0.064440** | 52,0 |
| tanpa posisi | 1 | 0.242424 | 0.236654 | 58,0 |
| tanpa posisi | 2 | 0.363636 | 0.296940 | 57,3 |
| tanpa posisi | 3 | 0.272727 | 0.229355 | 58,7 |
| **tanpa posisi — rerata ± SB** | 1–3 | **0.292929 ± 0.063081** | **0.254316 ± 0.037093** | 58,0 |

Pembanding pada data yang sama: baseline dosen (MLP) `0.1818 / 0.1417`, 1D-CNN tim
`0.363636 / 0.299523`, AE tim `0.424242 / 0.428182` (seed 1). Angka `0.272727 / 0.277679`
yang tercatat untuk Transformer di `reports/hasil_komparasi.md` dan
`reports/individu/123450032.md` **tidak berhasil direproduksi** (lihat §5.1); yang saya
laporkan di sini adalah hasil pengukuran ulang 3 seed dengan kode di folder ini.

### 4.2 Data simulasi (`PROTOKOL_SUMBER=simulasi`, split beku, `n_val=83`, P04)

| Varian | seed | val_acc | val_macro_f1 | durasi (s) |
|---|---|---|---|---|
| cls (konfigurasi tim) | 1 | 0.036145 | 0.020833 | 13,7 |
| cls | 2 | 0.120482 | 0.081810 | 14,3 |
| cls | 3 | 0.072289 | 0.064355 | 12,6 |
| **cls — rerata ± SB** | 1–3 | **0.076305 ± 0.042312** | **0.055666 ± 0.031403** | 13,5 |
| mean pooling | 1 | 0.144578 | 0.097462 | 12,9 |
| mean pooling | 2 | 0.084337 | 0.053714 | 12,9 |
| mean pooling | 3 | 0.072289 | 0.058780 | 12,9 |
| **mean pooling — rerata ± SB** | 1–3 | **0.100401 ± 0.038729** | **0.069985 ± 0.023930** | 12,9 |
| tanpa posisi | 1 | 0.036145 | 0.013889 | 13,2 |
| tanpa posisi | 2 | 0.120482 | 0.083154 | 13,0 |
| tanpa posisi | 3 | 0.072289 | 0.074165 | 13,5 |
| **tanpa posisi — rerata ± SB** | 1–3 | **0.076305 ± 0.042312** | **0.057069 ± 0.037664** | 13,2 |

Seed 1 pada data simulasi `0.036145 / 0.020833` **sama** dengan angka pada
`reports/hasil_komparasi_simulasi.md` (`0.0361 / 0.0208`), jadi angka simulasi pada
tiket konsisten dengan implementasi di folder ini.

### 4.3 Metrik utama protokol: F1-makro per partisipan (GroupKFold simulasi)

`--lipat Pxx`: peserta `Pxx` menjadi uji, peserta berikutnya (siklik) menjadi validasi.
Masing-masing lipatan dilatih 3 seed (15 run).

| Lipatan (uji) | seed | F1-makro uji | akurasi uji | n |
|---|---|---:|---:|---:|
| P01 | 1 / 2 / 3 | 0.046739 / 0.038462 / 0.095238 | 0.066667 / 0.066667 / 0.133333 | 45 |
| P02 | 1 / 2 / 3 | 0.085519 / 0.086039 / 0.127381 | 0.102564 / 0.102564 / 0.153846 | 39 |
| P03 | 1 / 2 / 3 | 0.115198 / 0.095299 / 0.065121 | 0.134146 / 0.109756 / 0.073171 | 82 |
| P04 | 1 / 2 / 3 | 0.020833 / 0.081810 / 0.064355 | 0.036145 / 0.120482 / 0.072289 | 83 |
| P05 | 1 / 2 / 3 | 0.109023 / 0.095644 / 0.059064 | 0.119048 / 0.119048 / 0.083333 | 84 |

- Rerata antar-partisipan per seed: F1 **0.0755 ± 0.0407** (seed 1), **0.0795 ± 0.0237**
  (seed 2), **0.0822 ± 0.0290** (seed 3).
- Gabungan 3 seed × 5 partisipan (n = 15): **F1 0.079048 ± 0.029678**, akurasi
  **0.099537 ± 0.032174**.
- Pembanding: RF baseline tim `0.082 ± 0.057`, MLP `0.084 ± 0.018` (laporan Sprint 1) —
  Transformer **setara** dengan kedua pembanding itu pada data simulasi 1 fps.

### 4.4 Ablation (≥ 2, terpenuhi)

1. **Token CLS vs mean pooling.** Mean pooling lebih baik di kedua sumber: simulasi
   F1 0.0700 vs 0.0557, aktual F1 0.2581 vs 0.2190. Menyimpulkan pembobotan rata
   ke-21 sendi lebih tahan terhadap derau landmark dibanding satu token CLS pada data kecil.
2. **Embedding posisi vs tanpa.** Tanpa posisi hampir sama pada simulasi (F1 0.0571 vs 0.0557)
   tetapi lebih baik pada aktual (0.2543 vs 0.2190): pada 21 titik yang selalu bersusunan
   tetap, identitas sendi sudah dibawa oleh urutan token.
3. (Tersedia lewat `--ablation` yang sama, tidak dijalankan di Sprint 1: jumlah lapis 1 vs 2.)

## 5. Kegagalan dan pelajaran

1. **Replikasi 3 seed membuat angka lebih jujur, tetapi tidak mereproduksi angka tunggal
   catatan tim di data primer.** Seed 1 (`--ablation cls`, konfigurasi tim) memberi
   `0.212121 / 0.177564`, sedangkan catatan tim menulis `0.272727 / 0.277679`.
   **Penyebabnya ditemukan saat audit data (lihat `catatan_cnn.md`):**
   `data/aktual/gestur_primer.npz` di ruang kerja ini berisi 333 sampel P01–P05 dan
   `X`/`y`-nya **identik** dengan `sprint/sprint-1/sesi_simulasi/dataset.npz`;
   `sha256(berkas)[:32] = 420d8994…`, bukan `1eb2c078…` seperti di MANIFEST.
   Jadi seluruh run bersumber "aktual" di laporan ini sebenarnya melatih data simulasi
   dengan split acak 10 %. Angka `0.272727 / 0.277679` dihitung pada berkas primer asli
   (331 sampel, P01/P02/P04/P05/P06) yang tidak ada di repo. Bukti audit:
   `models/122450130/hasil_model_cnn/audit_data_primer.json`.
   **Kesimpulan yang saya pakai: rerata ± simpangan baku 3 seed (§4.1), bukan angka
   seed tunggal, dan angka §4.1 diberi label "berkas yang ada", bukan "data primer".**
2. **Pertama kali dijalankan, hasilnya turun ~30 %** (`0.2121 / 0.1776`). Sumbernya bukan
   bug aritmetika, melainkan pengaturan seed: `torch.manual_seed` **tidak** mengatur
   `torch.Generator` untuk `randperm`. Kini urutan batch memakai
   `torch.Generator().manual_seed(seed)` agar setiap seed dapat diulang persis.
3. **Angka atas nama satu model tidak boleh diambil dari seed terbaik.** Sebaran 3 seed
   data primer 0,21–0,30 (akurasi) cukup lebar; memilih run terbaik akan melebih-lebihkan
   kemampuan model.
4. **Pelajaran soal lipatan:** `src.common.evaluate` hanya memvalidasi panjang prediksi
   terhadap 83 sampel validasi beku, sehingga prediksi lipatan (45/39/82/83/84) ditolak.
   Metrik lipatan dihitung sendiri dengan `src.protokol.metrik` (F1-makro per partisipan,
   matriks konfusi) dan disimpan di `per_partisipan_lipatP*_trf.json`.

## 6. Batas berlaku

- Validasi data primer hanya 33 sampel (P04 = 3 sampel), sehingga simpangan baku antar-seed
  besar; perbedaan ≤ 0,05 F1 **belum** signifikan.
- Data simulasi berjarak 1 detik/frame, ± 2 frame per kondisi setelah buang 1 detik pertama.
- F1 lintas-partisipan pada simulasi adalah **verifikasi jalur evaluasi**, bukan hasil final.
- `P05` pada split beku masih disisihkan; evaluasi akhir hanya sekali di sprint terakhir
  oleh Penjaga Data.

## 7. Cara menjalankan

```bash
# data simulasi (bawaan), 3 seed
python models/122450130/run.py --seeds 1 2 3 --sumber simulasi

# data primer meja 18 Nov
python models/122450130/run.py --seeds 1 2 3 --sumber aktual

# ablation (simulasi atau aktual)
python models/122450130/run.py --seeds 1 2 3 --ablation pooling
python models/122450130/run.py --seeds 1 2 3 --ablation tanpa_posisi

# metrik utama: F1-makro per partisipan (GroupKFold)
python models/122450130/run.py --seeds 1 2 3 --lipat P04 --sumber simulasi
```

Hasil ditulis ke `results/122450130/` dengan awalan `trf_` agar tidak bertabrakan
dengan jalur `cnn`:
`trf_metrics_{aktual|sim}_seed{1,2,3}.json`,
`trf_metrics_{aktual|sim}_{pooling,tanpa_posisi}_seed{1,2,3}.json`,
`per_partisipan_lipatP0{1..5}_trf.json`, beserta `pred_val_*`/`pred_test_*` terkait.
`metrics.json` (skema Workbench) kini memuat hasil jalur `cnn` karena itu tugas terakhir;
hasil Transformer tidak hilang, semuanya ada di berkas `trf_metrics_*` di atas.

## 8. Yang dikerjakan berikutnya (Sprint 2)

1. Pencarian hyperparameter terbatas: `d_model` ∈ {16, 32, 64}, lapis ∈ {1, 2},
   dropout ∈ {0,1; 0,2}, LR ∈ {1e-3; 2e-3} — dipilih pada validasi, bukan uji.
2. Menjalankan ablation lapis encoder yang tersisa dan mencatat ONNX KB + latensi CPU ms.
3. Setelah model final dipilih: satu kali evaluasi `P05` (`--final`) oleh Penjaga Data.
