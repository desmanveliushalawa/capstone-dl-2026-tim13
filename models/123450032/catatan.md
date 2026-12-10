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

<!-- TEMPEL di sini tabel "Pencarian hyperparameter" dari results/123450032/ablasi/ringkasan.md -->

Rentang: `d_model` ∈ {16, 32, 64}, lapis ∈ {1, 2, 3}, dropout ∈ {0,1; 0,2; 0,3}, LR ∈ {1e-3; 2e-3; 5e-3}.
Grid penuh (81 kombinasi) tidak dijalankan karena anggaran waktu; yang dijalankan hanya variasi satu faktor.

## Ablation (>= 2)

1. **Token CLS vs mean pooling** (`A1_mean`): keluaran token CLS (dasar) dibandingkan rata-rata 21 token titik.
2. **Embedding posisi** (`A2_tanpa_pos`): dengan embedding posisi (identitas sendi) dibandingkan tanpa (21 token sebagai himpunan).
3. **Normalisasi pose** (`A3_norm_pose`, opsional): pusat di pergelangan dan skala tangan (`sesi.normalkan_pose`, tanpa pencerminan karena sisi tangan per partisipan tidak dimuat).
4. **Split acak S0 vs per partisipan S1** (`A4_split_acak`): mengukur seberapa besar skor naik karena kebocoran partisipan.

<!-- TEMPEL di sini tabel "Ablation" dari results/123450032/ablasi/ringkasan.md -->

## Hasil 3 seed konfigurasi akhir

Perintah:

```bash
python run_all.py --seeds 1 2 3 --hanya 123450032 --tanpa-baseline
```

<!-- TEMPEL di sini: tabel "F1 per partisipan" dari ringkasan.md + val_acc / val_macro_f1 tiap seed dari reports/hasil_komparasi.md -->

## Keterbatasan data aktual

- Frame kandidat 658 (setelah buang 1 detik pertama); hanya 331 frame menghasilkan 21 landmark (50,3 %).
- P03 dan P07: seluruh frame blok tersebut hitam, 0 landmark. P08: tidak ada frame sama sekali. Partisipan terpakai: P01, P02, P04, P05, P06.
- Laju rekaman web ~1 frame/detik untuk gestur 3 detik; temuan tim (`reports/tim.md`) menunjukkan sinyal gestur lemah, sehingga selisih kecil antar konfigurasi tidak bermakna.
- Pemilihan konfigurasi dan pelaporan memakai lipatan yang sama, jadi skor terbaik cenderung optimistis.

Catatan teknis: `run.py` meneruskan `PYTHONIOENCODING=utf-8` ke penilai agar karakter `→` tidak gagal dicetak pada konsol Windows.