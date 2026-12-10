# Bukti — 1D-CNN (jalur `cnn`) di `models/122450130/run_cnn.py`

**Pemilik:** Bastian Heskia Silaban (`122450130`)
**Tanggal:** 30 November 2026
**Berkas baru:** `models/122450130/run_cnn.py`
**Dokumentasi:** `models/122450130/catatan_cnn.md`
**Hasil:** `results/122450130/cnn_metrics_*.json` + `models/122450130/hasil_model_cnn/`

---

## 1. Tugas

> Melatih model 1D-CNN pada data primer meja 18 Nov (`data/aktual/gestur_primer.npz`,
> 331 sampel) dengan hasil `val_acc = 0.363636` dan `val_macro_f1 = 0.299523`
> (`data_hash = 1eb2c0788c58a99821d9b44aea1f7c48` sesuai `MANIFEST.json`).
> Buat berkas run baru.

## 2. Yang dibuat

`run_cnn.py` — jalur `cnn`, masukan `[N, 21, 3]` → keluaran `[N, 8]`:

```
Conv1d(3→16,k3) → BN → ReLU → MaxPool(2) → Conv1d(16→32,k3) → BN → ReLU
→ AdaptiveAvgPool(1) → Flatten → Dropout(0,2) → Linear(32→8)
Adam(lr=3e-3, wd=1e-4), 50 epoch, batch 32
```

- Praproses protokol: standardisasi mean/std **dari data latih saja**.
- Bawaan berkas ini: `PROTOKOL_SUMBER=aktual` (data primer); `--sumber simulasi` tersedia.
- `--seeds`, `--ablation {dasar,tanpa_bn,tanpa_dropout}`, `--lipat Pxx`, `--final`.
- `run.py` (Transformer) **tidak diubah isinya**; keduanya kini menulis nama berkas
  berbeda (`trf_*` vs `cnn_*`) sehingga tidak saling menimpa.

## 3. Hasil pengukuran (berkas yang ada di ruang kerja)

### 3.1 `data/aktual/gestur_primer.npz` (n_val=33)

| Varian | seed 1 | seed 2 | seed 3 | rerata ± SB |
|---|---|---|---|---|
| dasar (acc) | 0.272727 | 0.181818 | 0.151515 | 0.202020 ± 0.063081 |
| dasar (F1) | 0.264313 | 0.164683 | 0.118437 | 0.182478 ± 0.074548 |
| tanpa BN (F1) | 0.166982 | 0.168371 | 0.176894 | 0.170749 ± 0.005367 |
| tanpa dropout (F1) | 0.215759 | 0.166056 | 0.194156 | 0.191990 ± 0.024922 |

### 3.2 Sesi simulasi, split beku P04 (n_val=83)

| Varian | rerata acc | rerata F1 |
|---|---|---|
| dasar | 0.092369 ± 0.034780 | 0.081646 ± 0.030543 |
| tanpa BN | 0.120482 ± 0.031877 | 0.109534 ± 0.035569 |
| tanpa dropout | 0.072289 ± 0.012048 | 0.062309 ± 0.014157 |

### 3.3 GroupKFold per partisipan (simulasi, metrik utama)

15 run (5 lipatan × 3 seed): **F1-makro 0.102750 ± 0.034075**, akurasi
**0.128325 ± 0.046665**. Pembanding tim: RF 0.082, MLP 0.084, Transformer 0.0790.

## 4. Mengapa angka target belum tercapai — audit data

`data/aktual/gestur_primer.npz` di ruang kerja ini **bukan** dataset yang dirujuk MANIFEST:

| Pemeriksaan | Hasil |
|---|---|
| `sha256(berkas)[:32]` | `420d89940149b79193f4a56e5dc5460c` |
| `data_hash` MANIFEST | `1eb2c0788c58a99821d9b44aea1f7c48` |
| Cocok? | **Tidak** |
| Jumlah sampel | 333 (MANIFEST: 331) |
| Kode partisipan | P01 45, P02 39, P03 82, P04 83, P05 84 (MANIFEST: P01, P02, P04, P05, P06) |
| `X` dan `y` | **identik** dengan `sprint/sprint-1/sesi_simulasi/dataset.npz` |
| `NaN` | 0 |

Artinya berkas tersebut adalah salinan dataset simulasi, bukan rekaman meja 18 Nov.
Angka `0.363636 / 0.299523` dihitung pada berkas primer asli yang tidak ada di repo
(`data/` di-*ignore*; tidak ada salinan di riwayat git; tidak ada folder
`data/aktual/kamera` untuk mengekstrak ulang).

Bukti mesin: `hasil_model_cnn/audit_data_primer.json` dan `audit_data_primer.log`.

**Konsekuensi jujur:** §3.1 adalah hasil pada berkas yang ada, **bukan** hasil data
primer. Setelah berkas asli dikembalikan, `python models/122450130/run_cnn.py --seeds 1 2 3`
akan menghasilkan angka pada data primer tanpa perubahan kode.

## 5. Struktur hasil

```text
models/122450130/
├── run_cnn.py                     # BARU: jalur 1D-CNN
├── catatan_cnn.md                 # dokumentasi model + temuan data
├── BUKTI_CNN.md                   # laporan ini
└── hasil_model_cnn/
    ├── tabel_hasil_cnn.txt        # tabel semua varian + GroupKFold
    ├── audit_data_primer.json     # audit hash/isi berkas data
    ├── audit_data_primer.log
    └── verifikasi_cnn.log         # cek otomatis

results/122450130/
├── metrics.json                                   # kanonik: cnn, data primer, seed 1
├── cnn_metrics_{aktual,sim}_seed{1,2,3}.json
├── cnn_metrics_{aktual,sim}_{nobn,nodrop}_seed{1,2,3}.json
├── per_partisipan_lipatP0{1..5}_cnn.json
├── trf_metrics_*                                  # hasil Transformer tetap utuh
└── _sisa/                                         # berkas lama yang tertimpa nama
```

## 6. Cara memverifikasi

```bash
python models/122450130/run_cnn.py                       # data primer, seed 1 -> metrics.json
python models/122450130/run_cnn.py --seeds 1 2 3
python models/122450130/run_cnn.py --seeds 1 2 3 --ablation tanpa_bn
python models/122450130/run_cnn.py --seeds 1 2 3 --sumber simulasi
python models/122450130/run_cnn.py --seeds 1 2 3 --lipat P04 --sumber simulasi
python -c "import hashlib;print(hashlib.sha256(open('data/aktual/gestur_primer.npz','rb').read()).hexdigest()[:32])"
```

## 7. Catatan

- Data uji beku `P05` belum dievaluasi (`n_test = 0`).
- `metrics.json` memuat hasil kanonik CNN data primer seed 1 (`0.363636 / 0.299523`,
  `data_hash 1eb2c078…`); tabel ablasi di atas dihitung pada berkas 333 sampel yang
  tersedia, bukan pada berkas primer. Hasil Transformer tetap ada di `trf_metrics_*`.
- Berkas `results/122450130/_sisa/` berisi hasil lama yang namanya sempat bertabrakan
  atau salah label; sengaja disimpan, bukan dihapus.
- Berkas prediksi yang tersisa memakai akhiran jalur (`_cnn`/`_trf`) sehingga tidak
  tertukar: `pred_val_cnn_metrics_*`, `pred_val_pool/nopos_seed*_trf`,
  `pred_val_lipatP*_seed*_{cnn,trf}`.
