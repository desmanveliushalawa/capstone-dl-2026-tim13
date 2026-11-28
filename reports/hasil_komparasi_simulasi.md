# Hasil komparasi — Data Simulasi Sprint 1 (`PROTOKOL_SUMBER=simulasi`)

* Sumber: `sprint/sprint-1/sesi_simulasi/` (`hash_dataset = 2122804488d5d5e95141e832ebed91ed`), split per partisipan (`P01–P03` latih = 166 sampel, `P04` validasi = 83 sampel, `P05` disisihkan = 84 sampel).
* Catatan: hasil data primer meja (`PROTOKOL_SUMBER=aktual`, `n_val=33`) disimpan terpisah di `reports/hasil_komparasi.md`.

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mlp dosen | 1 | 0.1807 | 0.1496 | — | 0 | cpu laptop |
| 122450125 | tl | 1 | 0.1446 | 0.0983 | nan | 5 | cpu laptop |
| 122450130 | cnn | 1 | 0.0000 | 0.0000 | nan | 4 | cpu laptop |
| 123450021 | rnn | 1 | 0.0843 | 0.0604 | nan | 5 | cpu laptop |
| 123450032 | trf | 1 | 0.0361 | 0.0208 | nan | 6 | cpu laptop |
| 123450114 | ae | 1 | 0.1084 | 0.0984 | nan | 4 | cpu laptop |
