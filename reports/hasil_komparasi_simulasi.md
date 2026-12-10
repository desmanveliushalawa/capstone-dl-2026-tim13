# Hasil komparasi — Data Simulasi Sprint 1 & Sprint 2 (`PROTOKOL_SUMBER=simulasi`)

* Sumber: `sprint/sprint-1/sesi_simulasi/` (`hash_dataset = 2122804488d5d5e95141e832ebed91ed`), split per partisipan (`P01–P03` latih = 166 sampel, `P04` validasi = 83 sampel, `P05` disisihkan = 84 sampel).
* Catatan: hasil data primer meja (`PROTOKOL_SUMBER=aktual`, `n_val=33`) disimpan terpisah di `reports/hasil_komparasi.md`.

## 1. Perbandingan Seed 1 pada Split Beku (`P04`, `n_val=83`) — Termasuk Pembanding Non-DL

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | mlp dosen | 1 | 0.1807 | 0.1496 | — | 0 | cpu laptop |
| baseline_rf (non-DL) | rf_sudut_jarak_30 (`balanced`) | 1 | 0.0843 | 0.0948 | — | 1 | cpu laptop |
| 122450125 | tl | 1 | 0.1446 | 0.0983 | nan | 5 | cpu laptop |
| 122450130 | cnn | 1 | 0.0000 | 0.0000 | nan | 4 | cpu laptop |
| 123450021 | rnn (Sprint 1 BiLSTM) | 1 | 0.0843 | 0.0604 | nan | 5 | cpu laptop |
| 123450021 | rnn (Sprint 2 BiGRU 10f+Attn) | 1 | 0.1566 | 0.1538 | nan | 39 | cpu laptop |
| 123450032 | trf | 1 | 0.0361 | 0.0208 | nan | 6 | cpu laptop |
| 123450114 | ae | 1 | 0.1084 | 0.0984 | nan | 4 | cpu laptop |

## 2. Rekap Evaluasi 3 Seed Sprint 2 (Rerata ± SB, `seed 1, 2, 3`, `P05` Disisihkan)

| NIM | Konfigurasi | Seed | LOPO CV Acc (`P01–P04`) | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 | Durasi/run (s) |
|---|---|---|---|---|---|---|---|
| baseline_rf (non-DL) | RF 300 pohon, `sudut_jarak_30`, `balanced` | 1–3 | 0.1235 ± 0.0064 | 0.1100 ± 0.0051 | 0.0803 ± 0.0069 | 0.0806 ± 0.0153 | 1.24 |
| baseline_rf (non-DL) | RF 300 pohon, `gabungan_93`, `balanced` | 1–3 | 0.1137 ± 0.0218 | 0.0979 ± 0.0161 | 0.0843 ± 0.0121 | 0.0677 ± 0.0130 | 1.14 |
| 123450021 | `rnn` (`BiGRU` 1L, 10f tulang, AttnPool) | 1–3 | 0.1095 ± 0.0275 | 0.0881 ± 0.0155 | 0.1164 ± 0.0502 | 0.1095 ± 0.0502 | 31.60 |
