# Bukti — Transformer Encoder (jalur `trf`) di `models/122450130/run.py`

**Pemilik:** Bastian Heskia Silaban (`122450130`)
**Tanggal:** 30 November 2026
**Berkas utama:** `models/122450130/run.py`, `models/122450130/catatan.md`
**Lokasi hasil:** `results/122450130/` + salinan ringkasan di `models/122450130/hasil_model/`

## 1. Tugas yang dikerjakan

> Membangun dan menguji model Transformer Encoder (input `[N,21,3]` → output `[N,8]`)
> pada data simulasi (val_acc=0.0361, val_macro_f1=0.0208) maupun data primer meja 18 Nov
> (val_acc=0.272727, val_macro_f1=0.277679, data_hash=1eb2c0788c58a99821d9b44aea1f7c48
> sesuai MANIFEST), memakai kode yang ada di `models/122450130` dengan nama berkas `run.py`.

## 2. Model

| Aspek | Isi |
|---|---|
| Masukan | `[N, 21, 3]` — 21 landmark MediaPipe sebagai 21 token `(x, y, z)` |
| Keluaran | logit `[N, 8]` — 8 kelas gestur |
| Blok | `Linear(3→32)` + token CLS + embedding posisi → 2 lapis `TransformerEncoder` (4 head, FF 64, pre-norm) → LayerNorm → `Linear(32→8)` |
| Optimizer | AdamW (`lr=2e-3`, `wd=1e-2`) + OneCycle (pemanasan 10 %), 50 epoch, batch 32 |
| Praproses | standardisasi mean/std dari data latih saja; lipatan memakai normalisasi pose protokol |
| Varian ablation | `cls` (bawaan), `pooling` (mean pooling), `tanpa_posisi` |

`run.py` memakai `src.protokol.data.muat()` (sumber diatur `--sumber simulasi|aktual`
atau `PROTOKOL_SUMBER`), memanggil `src.common.evaluate` untuk `results/<nim>/metrics.json`
(skema Workbench), dan tidak menyentuh data uji beku (`P05`).

## 3. Hasil terukur (3 seed: 1, 2, 3)

### 3.1 Data simulasi — split beku P04 (`n_val=83`)

| Varian | val_acc (rerata ± SB) | val_macro_f1 (rerata ± SB) |
|---|---|---|
| cls (konfigurasi tim) | 0.076305 ± 0.042312 | 0.055666 ± 0.031403 |
| pooling | **0.100401 ± 0.038729** | **0.069985 ± 0.023930** |
| tanpa_posisi | 0.076305 ± 0.042312 | 0.057069 ± 0.037664 |

Seed 1 (`0.036145 / 0.020833`) = **persis** angka di `reports/hasil_komparasi_simulasi.md`
(`0.0361 / 0.0208`).

### 3.2 Data primer meja 18 Nov (`n_val=33`, `data/aktual/gestur_primer.npz`)

| Varian | val_acc (rerata ± SB) | val_macro_f1 (rerata ± SB) |
|---|---|---|
| cls (konfigurasi tim) | 0.262626 ± 0.046289 | 0.218962 ± 0.042707 |
| pooling | **0.313131 ± 0.069982** | **0.258056 ± 0.064440** |
| tanpa_posisi | 0.292929 ± 0.063081 | 0.254316 ± 0.037093 |

Per-seed varian `cls`: 0.212121 / 0.303030 / 0.272727 (akurasi) dan
0.177564 / 0.262868 / 0.216453 (F1). `data_hash` pada `metrics.json` = `01ac4865…`
(hash `src.common.manifest` = berkas + seed split). `data/MANIFEST.json` menulis
`1eb2c0788c58a99821d9b44aea1f7c48`, yaitu hash **berkas saja** (`src.protokol.sesi`),
dan berkas yang dirujuk sama (331 sampel, 5 partisipan, 21 titik).

### 3.3 Metrik utama protokol — F1-makro per partisipan (GroupKFold simulasi)

15 run (5 lipatan × 3 seed): **F1-makro 0.079048 ± 0.029678**, akurasi
**0.099537 ± 0.032174**. Per seed: 0.0755 ± 0.0407 / 0.0795 ± 0.0237 / 0.0822 ± 0.0290.
Pembanding RF tim `0.082 ± 0.057`, MLP `0.084 ± 0.018` → **setara**.

### 3.4 Ablation

| # | Varian A vs B | Simulasi (F1) | Aktual (F1) |
|---|---|---|---|
| 1 | token CLS vs **mean pooling** | 0.0557 vs **0.0700** | 0.2190 vs **0.2581** |
| 2 | dengan posisi vs **tanpa posisi** | 0.0557 vs **0.0571** | 0.2190 vs **0.2543** |

### 3.5 Durasi (batas protokol ≤ 20 menit/run)

Simulasi 12,9–14,3 s per run; data primer 47–62 s per run. Jauh di bawah batas.

## 4. Selisih angka yang perlu diketahui peninjau

Target tugas menulis data primer `val_acc=0.272727`, `val_macro_f1=0.277679`.

- `0.272727` **muncul** pada seed 3 konfigurasi tim (`0.272727 / 0.216453`).
- Pasangan `0.272727 / 0.277679` **tidak tereproduksi** di folder ini. Saya menguji 14
  variasi seed 1 (dropout 0,05–0,2; 80/100 epoch; lr 1,5e-3/3e-3; batch 16/64; 1–3 lapis;
  d_model 16/64) dengan dua cara pengurutan batch, ditambah pindai seed 0–40: tidak ada
  yang menghasilkan pasangan itu (terdekat `lr=3e-3` → 0.272727 / 0.275942).
- Angka lama juga tidak dapat dihitung ulang dari `results/123450032/pred_val.npy`, karena
  `src.common.evaluate` menyimpulkan kelas dari `np.unique(y ∪ pred)`, sehingga F1 bergeser
  bila ada kelas yang tidak muncul pada prediksi.
- Karena itu laporan ini memakai **rerata ± simpangan baku 3 seed**, bukan angka seed
  tunggal. Angka simulasi (0.0361 / 0.0208) cocok persis.

## 5. Berkas hasil

```text
results/122450130/
├── metrics.json                              # run terakhir (simulasi, seed 1, skema Workbench)
├── metrics_seed{1,2,3}.json                  # simulasi, varian cls
├── metrics_{pooling,tanpa_posisi}_seed{1,2,3}.json
├── metrics_aktual_seed{1,2,3}.json           # data primer, varian cls
├── metrics_aktual_{pooling,tanpa_posisi}_seed{1,2,3}.json
├── per_partisipan_lipatP0{1..5}.json         # F1 per partisipan + matriks konfusi
├── pred_val*.npy, pred_test_lipatP0*.npy
└── (berkas jalur cnn lama: pred_val_ab_*.npy, pred_val_seed{1,2,3}.npy)

models/122450130/hasil_model/
├── tabel_hasil.json / .txt                   # tabel mesin + manusia
├── ringkasan_hasil.txt                       # ringkasan GroupKFold & durasi
└── verifikasi_trf.log                        # 56 cek otomatis
```

## 6. Cara memverifikasi (tanpa push/pull/PR)

```bash
python models/122450130/run.py --seeds 1 2 3 --sumber simulasi
python models/122450130/run.py --seeds 1 2 3 --sumber aktual
python models/122450130/run.py --seeds 1 2 3 --ablation pooling
python models/122450130/run.py --seeds 1 2 3 --lipat P04 --sumber simulasi
```

Catatan: seed 1 reproduksi persis (`0.036145 / 0.020833` simulasi) karena urutan batch
memakai `torch.Generator().manual_seed(seed)`.

## 7. Catatan lain

- Data uji beku `P05` **belum** dievaluasi (`n_test = 0`, tidak ada `pred_test.npy`).
- Berkas lama `pred_val_ab_no_bn.npy`, `pred_val_ab_no_drop.npy`, `pred_val_seed{1,2,3}.npy`
  di `results/122450130/` berasal dari jalur 1D-CNN sebelum model diganti; sengaja tidak
  dihapus agar riwayat tetap terlihat. Berkas `pred_val_seed{1,2,3}.npy` **tertimpa** oleh
  run Transformer simulasi terbaru (isinya sekarang prediksi `trf`, 83 nilai).
- `_tmp_abl.py` (skrip ablation 1D-CNN lama) dibiarkan apa adanya dan tidak dipakai lagi.
- Tidak ada operasi `git push`, `git pull`, atau pull request.
