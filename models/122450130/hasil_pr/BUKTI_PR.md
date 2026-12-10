# Bukti Pull Request per tugas — 122450130

**Diperbarui:** 2026-11-30 · akun GitHub `Bastiansilabantio` · repo
`desmanveliushalawa/capstone-dl-2026-tim13`

Tiga tugas dikirim sebagai **tiga pull request terpisah**, masing-masing dari branch
sendiri ke `main`. Diverifikasi lewat GitHub API (HTTP 200 untuk ketiga URL).

| # | Tugas | Branch | Status | Berkas | +/- | Mergeable |
|---|---|---|---|---|---|---|
| [#20](https://github.com/desmanveliushalawa/capstone-dl-2026-tim13/pull/20) | Pemotong sesi simulasi + finalisasi PROTOKOL.md (82 butir, 0 gagal) | `122450130/tiket4-pemotong` | **merged** ke `main` | 20 | +3313/−0 | sudah tergabung |
| [#21](https://github.com/desmanveliushalawa/capstone-dl-2026-tim13/pull/21) | Model Transformer Encoder (`trf`) | `122450130/trf-transformer` | **open** | 69 | +2705/−105 | clean |
| [#22](https://github.com/desmanveliushalawa/capstone-dl-2026-tim13/pull/22) | Model 1D-CNN (`cnn`) data primer | `122450130/cnn-primer` | **open** | 80 | +2533/−4 | clean |

URL langsung:

- https://github.com/desmanveliushalawa/capstone-dl-2026-tim13/pull/20
- https://github.com/desmanveliushalawa/capstone-dl-2026-tim13/pull/21
- https://github.com/desmanveliushalawa/capstone-dl-2026-tim13/pull/22

## Bukti pemisahan tugas

Tidak ada satu berkas pun yang muncul di dua PR (irisan = 0 untuk ketiga pasangan).
Skrip `verifikasi_pr.log` memeriksa pola berkas per PR:

| PR | Harus ada | Harus tidak ada |
|---|---|---|
| #20 | `meja.py`, `pemotong/`, `PROTOKOL.md`, `BUKTI_TIKET4.md`, `hasil_pemotong/` | `run.py`, `run_cnn`, `trf_metrics`, `cnn_metrics`, `BUKTI_CNN`, `BUKTI_TRANSFORMER` |
| #21 | `run.py`, `catatan.md`, `BUKTI_TRANSFORMER.md`, `hasil_model/`, `trf_metrics_*`, `per_partisipan_*_trf` | `run_cnn`, `cnn_metrics`, `BUKTI_CNN`, `hasil_model_cnn`, `hasil_pemotong`, `*_cnn.npy` |
| #22 | `run_cnn.py`, `catatan_cnn.md`, `BUKTI_CNN.md`, `hasil_model_cnn/`, `cnn_metrics_*`, `*_cnn.npy`, `metrics.json` | `trf_metrics`, `BUKTI_TRANSFORMER`, `hasil_pemotong`, `meja.py`, `_trf.npy` |

## Kronologi singkat

1. Tiga branch dibuat dari `origin/main` (`9c65826`) di *worktree* terpisah
   (`%TEMP%\opencode\pr\{tiket4,trf,cnn}`) agar ruang kerja Anda tidak tersentuh.
2. Commit dipisah per tugas, lalu di-`push` sebagai branch tersendiri.
3. PR dibuka satu per satu. **PR #20 sempat dibuat (auto-merged) oleh proses lain
   pada akun yang sama**, sehingga saat saya membuka PR untuk branch itu, GitHub
   menjawab `422 No commits between main and 122450130/tiket4-pemotong` — artinya
   isi branch sudah tergabung di `main`. PR #21 dan #22 saya buat langsung.
4. PR #22 dibereskan: berkas sisa berlabel `_trf` dikeluarkan supaya PR hanya berisi
   artefak jalur `cnn` (69 → 80 berkas akhir, head `5802d52`).

## Cara memeriksa ulang

```bash
# branch di remote
git ls-remote origin 'refs/heads/122450130/*'

# isi tiap PR (butuh token gh dari kredensial git)
#   https://api.github.com/repos/desmanveliushalawa/capstone-dl-2026-tim13/pulls/20/files
#   .../pulls/21/files   .../pulls/22/files

# bukti terstruktur
cat models/122450130/hasil_pr/daftar_pr.json
cat models/122450130/hasil_pr/verifikasi_pr.log
```

## Catatan

- `daftar_pr.json` menyimpan status mentah dari API (state, merged, sha, jumlah
  berkas, compare ahead/behind).
- Branch `122450130/kerja` (branch kerja Anda) **tidak** diubah oleh proses ini;
  perubahan lokal Anda tetap seperti sebelumnya.
