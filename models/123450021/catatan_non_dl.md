# Catatan Analis Utama (Non-DL) — Khoirul Muttoharoh (`123450021`, Tiket #26)

**Skrip:** `scripts/baseline_rf.py` | **Folder Hasil:** `results/baseline_rf/`  
**Audit Mesin:** `results/baseline_rf/rf_ablation_sprint2.json` | **Konfigurasi Akhir:** `RandomForestClassifier` (300 pohon, `max_depth=12`, `class_weight="balanced"`, `fitur="sudut_jarak_30"`)

> **Audit Integritas Data (`data/MANIFEST.json`):**  
> 1. Berkas kanonik `results/baseline_rf/metrics.json` (`val_acc = 0.424242`, `val_macro_f1 = 0.346861`, `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48`, `n_val = 33`, `n_test = 0`) tetap dipertahankan agar cocok dengan `data/MANIFEST.json` karena `data/aktual/gestur_primer.npz` tidak tersimpan di git.  
> 2. Seluruh eksperimen ablation dan 3 seed Sprint 2 di bawah ini dijalankan pada protokol yang benar (`sprint/sprint-1/sesi_simulasi/`, `data_hash = 2122804488d5d5e95141e832ebed91ed`, **`P05` tetap disisihkan / tanpa `--final`**).

---

## 1. Perbaikan Ekstraksi Fitur Geometri dari Sprint 1

Pada `scripts/baseline_rf.py` Sprint 1, ditemukan dua kekurangan teknis yang diperbaiki pada Sprint 2:
1. **Perbaikan Indeks Rantai Sendi Jari Manis & Kelingking:** Sebelumnya rantai sudut jari manis `(14, 15, 16), (15, 16, 17)` salah menghubungkan ujung jari manis (`16`) ke pangkal kelingking (`17`), sedangkan kelingking memakai `(19, 20, 20)` bervektor nol. Diperbaiki menjadi rantai anatomis benar: `(0,13,14), (13,14,15), (14,15,16)` dan `(0,17,18), (17,18,19), (18,19,20)`.
2. **Konsistensi Normalisasi Pose (`sesi.normalkan_pose`):** Menghitung sudut sendi dan jarak langsung dari pose ternormalisasi (cermin tangan kiri, pusat pergelangan `0`, skala jarak pangkal jari tengah `9`), bukan dari koordinat z-score per titik yang mendistorsi sudut `arccos`.

---

## 2. Ablation Fitur & Bobot Kelas (Seed 1, Protokol Sprint 2)

### Ablation A: Variasi Fitur Masukan (`RF`, 300 pohon, `class_weight="balanced"`)

| Varian Fitur | Jumlah Fitur | LOPO CV Acc (`P01–P04`) | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 | Durasi Total (s) |
|---|---|---|---|---|---|---|
| `jarak_berpasangan_210` (Sprint 1) | 210 | 0.0929 | 0.0763 | 0.0843 | 0.0717 | 6.47 |
| `koordinat_63` (tanpa geometri) | 63 | 0.1181 | 0.0990 | 0.0964 | 0.0762 | 4.19 |
| **`sudut_jarak_30`** (sudut & jarak murni) | **30** | **0.1260** | **0.1146** | **0.0843** | **0.0948** | **8.11** |
| `gabungan_93` (koordinat + sudut/jarak) | 93 | 0.1366 | 0.1153 | 0.0964 | 0.0773 | 7.02 |

**Kesimpulan:** Fitur geometris 30 dimensi (`sudut_jarak_30`) dan 93 dimensi (`gabungan_93`) mengungguli jarak berpasangan 210 dimensi (`+3.31%` s.d. `+4.37%` akurasi LOPO) karena sudut sendi antar-ruas lebih tahan terhadap perbedaan proporsi tangan antar-partisipan.

### Ablation B: Pembobotan Kelas (`class_weight`, `RF`, Seed 1)

| Fitur | `class_weight` | LOPO CV Acc | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 |
|---|---|---|---|---|---|
| `sudut_jarak_30` | `none` | 0.1199 | 0.0981 | 0.0723 | 0.0777 |
| **`sudut_jarak_30`** | **`balanced`** | **0.1260** | **0.1146** | **0.0843** | **0.0948** |
| `sudut_jarak_30` | `balanced_subsample` | 0.1279 | 0.1141 | 0.0482 | 0.0592 |
| `gabungan_93` | `none` | 0.1093 | 0.0938 | 0.0964 | 0.0761 |
| **`gabungan_93`** | **`balanced`** | **0.1366** | **0.1153** | **0.0964** | **0.0773** |
| `gabungan_93` | `balanced_subsample` | 0.1187 | 0.1040 | 0.0964 | 0.0801 |

**Kesimpulan:** Penerapan `class_weight="balanced"` secara konsisten meningkatkan F1-makro lintas-partisipan dibandingkan tanpa pembobotan (`none`), naik `+0.0165` pada `sudut_jarak_30` dan `+0.0215` pada `gabungan_93`.

### Ablation C: Perbandingan Klasifier Non-DL (`class_weight="balanced"`, Seed 1)

| Klasifier | Fitur | LOPO CV Acc | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 | Latensi 1 Sampel (ms) |
|---|---|---|---|---|---|---|
| `RandomForestClassifier` | `sudut_jarak_30` | 0.1260 | **0.1146** | 0.0843 | 0.0948 | 73.65 |
| `RandomForestClassifier` | `gabungan_93` | **0.1366** | **0.1153** | 0.0964 | 0.0773 | 71.81 |
| `ExtraTreesClassifier` | `sudut_jarak_30` | 0.1062 | 0.0917 | 0.0482 | 0.0481 | 72.23 |
| `LogisticRegression` | `sudut_jarak_30` | 0.1339 | 0.1053 | 0.1205 | 0.1235 | **0.69** |

**Kesimpulan:** `RandomForestClassifier` memberi F1-makro LOPO tertinggi (`0.1146–0.1153`), sedangkan `LogisticRegression` memiliki latensi inferensi tercepat (`< 1 ms`) sebagai batas bawah linear paling ringan.

---

## 3. Hasil 3 Seed Konfigurasi Akhir Non-DL & Kelayakan Purwarupa

Dipilih **`RF (300 pohon, class_weight="balanced", sudut_jarak_30)`** sebagai konfigurasi akhir pembanding non-DL karena pada pengujian 3 seed memiliki **F1-makro LOPO tertinggi sekaligus simpangan baku paling stabil** (`0.1100 ± 0.0051` dibanding `0.0979 ± 0.0161` pada `gabungan_93`):

| Konfigurasi Non-DL | Seed | LOPO CV Acc (`P01–P04`) | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 | Durasi Run (s) |
|---|---|---|---|---|---|---|
| **`RF sudut_jarak_30`** | 1 | 0.1260 | 0.1146 | 0.0843 | 0.0948 | 1.26 |
| **`RF sudut_jarak_30`** | 2 | 0.1162 | 0.1046 | 0.0723 | 0.0644 | 1.08 |
| **`RF sudut_jarak_30`** | 3 | 0.1283 | 0.1109 | 0.0843 | 0.0826 | 1.39 |
| **Rerata ± SB (`sudut_jarak_30`)** | **1–3** | **0.1235 ± 0.0064** | **0.1100 ± 0.0051** | **0.0803 ± 0.0069** | **0.0806 ± 0.0153** | **1.24** |
| `RF gabungan_93` (Rerata ± SB) | 1–3 | 0.1137 ± 0.0218 | 0.0979 ± 0.0161 | 0.0843 ± 0.0121 | 0.0677 ± 0.0130 | 1.14 (per run) |

### Penilaian Kelayakan sebagai Jalur Purwarupa
Walaupun `Random Forest (sudut_jarak_30)` sangat ringan (pelatihan `~1.2 detik` dan latensi inferensi tunggal `~72–88 ms` pada CPU laptop), **akurasi dan F1 lintas-partisipannya masih berada di sekitar tebakan acak ($12{,}5\%$)** karena batas kualitas dataset Sprint 1 (laju kamera 1 fps, gagal deteksi MediaPipe `38.23%`, serta ketiadaan `label.csv` host). Oleh karena itu, model non-DL ini berfungsi objektif sebagai **batas bawah pembanding adil tim** pada tabel komparasi (`reports/hasil_komparasi.md` & `reports/hasil_komparasi_simulasi.md`), dan **belum cukup akurat** untuk dijadikan pengendali purwarupa meja fisik sebelum data laju tinggi (10–30 Hz) tersedia.
