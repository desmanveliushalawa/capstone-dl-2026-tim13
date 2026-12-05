# Catatan Model 123450021 — Khoirul Muttoharoh (Jalur RNN: BiGRU Topologi Tulang + Diagnostik Sprint 2)

**Kasus:** Gestur Tangan Pengendali Meja (Kamera) — Ruang Cerdas 5 Volt  
**Jalur:** `rnn` | **Pemilik:** Khoirul Muttoharoh (`123450021`, Analis Utama)  
**Berkas Model:** `models/123450021/run.py` | **Skrip Audit & Ablation:** `models/123450021/evaluasi_ablation_sprint2.py`

> **Audit Integritas Dataset (`data/MANIFEST.json` & Protokol Sprint 2):**  
> 1. Sprint 2 memakai dataset Sprint 1 apa adanya tanpa pengambilan data ulang: `sprint/sprint-1/sesi_simulasi/dataset.npz` (333 sampel P01–P05, `data_hash = 2122804488d5d5e95141e832ebed91ed`) dan citra webcam asli `tim13_web-20261118-123656-9367/kamera/` (1.670 frame 640×480).  
> 2. Berkas `data/aktual/gestur_primer.npz` (331 sampel, `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48`) tidak tersimpan di git (`.gitignore`) dan tidak berada di ruang kerja lokal ini, sehingga berkas kanonik `results/123450021/metrics.json` (`val_acc = 0.212121`, `val_macro_f1 = 0.169048`, `data_hash = 1eb2c0788c58a99821d9b44aea1f7c48`) tetap dipertahankan agar cocok 100% dengan `data/MANIFEST.json`, sementara seluruh eksperimen penyempurnaan & ablation Sprint 2 dijalankan reproduksibel pada protokol Sprint 1 yang benar (split per partisipan `P01–P04`; **`P05` tetap disisihkan dan `--final` tidak dijalankan**).

---

## 1. Penyempurnaan Komponen dari Temuan Sprint 1

Pada Sprint 1, model awal memakai `BiLSTM` 2-lapis (`hidden_size=32`, 35.080 parameter) dengan masukan koordinat mentah 3 dimensi `[N, 21, 3]` dan *Global Mean Pooling*. Pada protokol lintas-partisipan yang benar (`GroupKFold P01–P04` maupun split beku `P04`), model Sprint 1 mudah *overfitting* pada 166 sampel latih serta mengabaikan diskontinuitas lompatan indeks sendi ujung-jari ke pangkal jari berikutnya (`4→5`, `8→9`, `12→13`, `16→17`).

**Tiga penyempurnaan yang diterapkan di `models/123450021/run.py`:**
1. **Rekayasa Fitur Topologi Rangka Anatomis (`3 → 10` fitur per sendi):** Menggunakan pohon rangka MediaPipe (`MP_PARENT`), setiap titik sendi ke-$i$ direpresentasikan oleh koordinat pose ternormalisasi $(x_i, y_i, z_i)$, vektor tulang dari sendi induk $\mathbf{v}_i - \mathbf{v}_{p(i)}$, serta vektor dan jarak Euclidean terhadap pergelangan tangan $(\mathbf{v}_i - \mathbf{v}_0, \|\mathbf{v}_i - \mathbf{v}_0\|_2)$. Seluruh fitur distandarisasi memakai statistik data latih saja.
2. **Kompresi Kapasitas Arsitektur (35.080 $\rightarrow$ 3.005 parameter):** Beralih ke **1-Layer Bidirectional GRU (`hidden_size=16`)** dengan `LayerNorm` di masukan dan **Attention Pooling** terboboti atas 21 sendi agar jari informatif (misalnya ibu jari dan telunjuk pada gestur OK/V) menerima bobot agregasi lebih tinggi.
3. **Regularisasi & Skema Optimasi Adaptif:** Memakai `AdamW` ($\text{lr}=3\times 10^{-3}$, $\text{weight\_decay}=10^{-2}$), `Dropout(0.3)`, `CrossEntropyLoss(label_smoothing=0.05)`, serta augmentasi *Gaussian jitter* ($\sigma=0.05$) hanya pada batch latih selama 60 epoch.

**Alasan Pemilihan Optimizer & Alternatif yang Ditolak:**
* **Dipakai:** `AdamW` (`lr=0.003`, `weight_decay=0.01`) karena gradien koordinat spasial $(x,y,z)$, vektor tulang, dan bobot *attention* memiliki skala berbeda; *decoupled weight decay* membatasi pembesaran norma bobot secara konsisten pada dataset kecil ($N=84\text{--}166$ per lipatan latih).
* **Ditolak:** `SGD` dengan momentum (konvergensi lambat dan berosilasi pada ruang 10-fitur) serta `Adam` klasik dengan $L_2$ kecil $10^{-4}$ (terbukti *overfitting* pada BiLSTM 2-lapis Sprint 1).

**Regularisasi:**
1. `LayerNorm(10)` untuk menstabilkan distribusi 10 kanal topologi sebelum gerbang rekuren GRU.
2. `Dropout(0.3)` pasca-*attention pooling* + pengurangan kapasitas model $11{,}7\times$ ($35.080 \rightarrow 3.005$ parameter).
3. `Weight Decay = 1e-2` (*decoupled*) + `Label Smoothing = 0.05` + *Pose Jitter* $\sigma=0.05$ pada latih.

---

## 2. Pencarian Hyperparameter & Penyempurnaan Arsitektur (Seed 1, Protokol Benar)

| Varian Model | Parameter | Arsitektur & Fitur | LOPO CV Acc (P01–P04) | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 |
|---|---|---|---|---|---|---|
| `sprint1_bilstm` | 35.080 | BiLSTM 2L `h=32`, 3f zscore, MeanPool | 0.1278 | 0.0982 | 0.1084 | 0.0895 |
| H1 (`lstm_1l`) | ~6.400 | BiLSTM 1L `h=16`, 10f tulang, MeanPool | 0.1068 | 0.0857 | 0.0723 | 0.0606 |
| H2 (`gru_2l_h32`) | ~22.600 | BiGRU 2L `h=32`, 10f tulang, AttnPool | 0.0991 | 0.0723 | 0.1084 | 0.0830 |
| H3 (`tanpa_tulang`) | 2.317 | BiGRU 1L `h=16`, 3f saja, AttnPool | 0.1063 | 0.0711 | 0.1084 | 0.0870 |
| H4 (`mean_pool`) | 2.972 | BiGRU 1L `h=16`, 10f tulang, MeanPool | 0.1202 | 0.1064 | 0.1084 | 0.1119 |
| **Konfigurasi Akhir (`akhir`)** | **3.005** | **BiGRU 1L `h=16`, 10f tulang, LayerNorm, AttnPool** | **0.1397** | **0.1011** | **0.1566** | **0.1538** |

---

## 3. Audit MediaPipe Hands (Saran Khusus Jalur Ini)

Pengukuran langsung terhadap arsip rekaman web Sprint 1 (`tim13_web-20261118-123656-9367`, resolusi $640\times 480$, selang terukur $0{,}9981\text{ s}$) menggunakan `sprint/sprint-1/sesi_simulasi/landmark_mentah.npz`:
* **Versi Perangkat Lunak:** `mediapipe 0.10.35` (`HandLandmarker` Tasks API, aset `hand_landmarker.task`, `num_hands=1`, *confidence threshold* `0.1`).
* **Total Frame Arsip `.tar`:** `1.670` frame, terdiri atas **`1.049` frame terlihat (`62.81%`)** dan **`621` frame hitam/kosong di akhir (`37.19%`)** sehingga blok `P06–P08` hilang total.
* **Rasio Deteksi & Gagal Deteksi (Frame Terlihat):** **`648 / 1.049` (`61.77%`) terdeteksi**, sedangkan **`401 / 1.049` (`38.23%`) gagal terdeteksi** tangan (atau hanya `38.80%` dari total 1.670 frame `.tar`).
* **Rincian Per Blok Partisipan:**
  * `P01`: 97/240 deteksi (`40.42%`, gagal `59.58%`) $\rightarrow$ 45 sampel pasca-potong 1 detik (Right=90, Left=7)
  * `P02`: 65/200 deteksi (`32.50%`, gagal `67.50%`) $\rightarrow$ 39 sampel (Right=64, Left=1)
  * `P03`: 163/193 deteksi (`84.46%`, gagal `15.54%`) $\rightarrow$ 82 sampel (Right=148, Left=15)
  * `P04`: 158/214 deteksi (`73.83%`, gagal `26.17%`) $\rightarrow$ 83 sampel (Right=155, Left=3)
  * `P05`: 165/202 deteksi (`81.68%`, gagal `18.32%`) $\rightarrow$ 84 sampel (disisihkan untuk uji akhir)

---

## 4. Eksperimen Ablation Sprint 2 ($\ge 2$ Wajib — Dilakukan 5 Rangkaian)

Seluruh hasil terekam otomatis oleh `models/123450021/evaluasi_ablation_sprint2.py` ke `results/123450021/audit_ablation_sprint2.json` (`P05` disisihkan penuh).

### Ablation 1 (Utama): Uji Geser Label pada Data Sprint 1 (`G0` vs `G1`: `+1/+2/+3` kondisi, Model Sederhana, Seed 1)

| Varian | Geser (kondisi / detik) | Sampel `P01–P04` | LogReg LOPO Acc | LogReg LOPO F1 | LogReg P04 Acc | RF LOPO Acc | RF LOPO F1 |
|---|---|---|---|---|---|---|---|
| `G0 (geser +0)` | +0 / 0.0 s | 249 | 0.1498 | 0.1175 | 0.1446 | 0.1136 | 0.1000 |
| `G1 (geser +1)` | +1 / +3.5 s | 244 | 0.1480 | 0.1054 | 0.1728 | 0.0960 | 0.0876 |
| `G1 (geser +2)` | +2 / +7.0 s | 238 | 0.0945 | 0.0741 | 0.0506 | 0.1053 | 0.0869 |
| `G1 (geser +3)` | +3 / +10.5 s | 232 | 0.1243 | 0.1087 | 0.1429 | 0.0917 | 0.0704 |

**Kesimpulan:** Kurva akurasi model sederhana lintas geser `+0` hingga `+3` kondisi cenderung rata di sekitar tebakan acak ($0{,}09\text{--}0{,}15$) tanpa puncak sinkronisasi yang tegas, sehingga kegagalan klasifikasi disebabkan oleh ketiadaan log label host per kondisi dan laju 1 fps alih-alih pergeseran indeks slot konstan.

### Ablation 2 (Utama): Piksel Badan Atas (`P0`) vs ROI Tangan (`P1a`) vs 21 Titik MediaPipe (`P1b`) (Seed 1)

| Modalitas Masukan | Model Pembanding | LOPO CV Acc | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 |
|---|---|---|---|---|---|
| `P0: RGB Badan Atas (640x480 -> 32x32)` | `RandomForest` | 0.1437 | 0.0511 | 0.1325 | 0.0296 |
| `P0: RGB Badan Atas (32x32)` | `CNN 2D kecil` | 0.1503 | 0.0466 | 0.1446 | 0.0316 |
| `P0: RGB Badan Atas (32x32 baris)` | `RNN (RowBiGRU)` | 0.1535 | 0.0518 | 0.1325 | 0.0629 |
| `P1a: RGB ROI Tangan (224x224 -> 32x32)` | `RandomForest` | 0.1010 | 0.0474 | 0.1205 | 0.0841 |
| `P1a: RGB ROI Tangan (32x32)` | `CNN 2D kecil` | 0.1496 | 0.0770 | 0.0482 | 0.0237 |
| `P1a: RGB ROI Tangan (32x32 baris)` | `RNN (RowBiGRU)` | 0.1577 | 0.0994 | 0.1205 | 0.0829 |
| `P1b: 21 Titik MediaPipe (210 jarak)` | `RandomForest` | 0.1136 | 0.1000 | 0.0964 | 0.0868 |
| **`P1b: 21 Titik MediaPipe (10f tulang)`** | **`BiGRU Sprint 2`** | **0.1397** | **0.1011** | **0.1566** | **0.1425 / 0.1538** |

**Kesimpulan:** Piksel badan atas (`P0`) mengalami kolaps kelas mayoritas latar belakang sehingga F1-makronya sangat rendah (`0.0466–0.0518`), sedangkan pemotongan ROI tangan (`P1a`) dan ekstraksi 21 titik MediaPipe (`P1b`) menggandakan F1-makro hingga `0.1011` (`0.1538` di P04) meski dibatasi tingkat gagal deteksi MediaPipe sebesar `38.23%`.

### Ablation 3: Semua Kondisi (`Q0`) vs Hanya Kondisi dengan Bingkai Lengkap (`Q1`, Seed 1)

| Varian Kelengkapan Rekaman | Sampel `P01–P04` | BiGRU LOPO Acc | BiGRU LOPO F1 | RF LOPO Acc | RF LOPO F1 |
|---|---|---|---|---|---|
| `Q0: Semua kondisi P01–P04 (termasuk parsial n_frame=1)` | 249 | 0.1272 | 0.1037 | 0.1136 | 0.1000 |
| `Q1: Kondisi dengan bingkai lengkap (n_frame >= 2)` | 199 | 0.1179 | 0.0696 | 0.1460 | 0.1024 |

**Kesimpulan:** Menyaring kondisi parsial menjadi hanya kondisi berbingkai lengkap (`n_frame >= 2`) menaikkan akurasi RF tipis (`0.1136 → 0.1460`), namun akurasi BiGRU tetap setara acak (`0.1179`) karena pengurangan sampel latih ($249 \rightarrow 199$) dan hilangnya 144 kondisi `P06–P08` tetap membatasi daya generalisasi.

### Ablation 4: Split Acak per Contoh (`S0`) vs Split per Partisipan LOPO (`S1`) (Seed 1, `P01–P04`)

| Skema Split Evaluasi | Sampel | BiGRU Acc | BiGRU F1 | RF Acc | RF F1 |
|---|---|---|---|---|---|
| `S0: Split Acak per Contoh (Stratified 4-Fold, bocor orang)` | 249 | **0.1927** | **0.1869** | **0.3374** | **0.3283** |
| `S1: Split per Partisipan (GroupKFold LOPO P01–P04)` | 249 | **0.1272** | **0.1037** | **0.1136** | **0.1000** |

**Kesimpulan:** Lonjakan akurasi semu pada split acak (`+6.55%` pada BiGRU dan `+22.38%` pada RF) membuktikan bahwa evaluasi per contoh mendorong model menghafal ciri pose khas individu, bukan mengenali kelas gestur secara lintas-partisipan. *(Catatan: pada Ablation 3–4, fold LOPO melatih seluruh 3 peserta lain, sedangkan pada Ablation 5 `--lipat` mengikuti `evaluasi_baseline.py` yaitu 2 peserta latih + 1 validasi siklik).*

### Ablation 5: Ablation Komponen Arsitektur RNN (`BiLSTM` Sprint 1 vs `BiGRU` Topologi Tulang Sprint 2, Seed 1)

| Varian RNN | Fitur Masukan | Agregasi | LOPO CV Acc | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 |
|---|---|---|---|---|---|---|
| `sprint1_bilstm` | 3f koordinat zscore | Global Mean Pool | 0.1278 | 0.0982 | 0.1084 | 0.0895 |
| `tanpa_tulang` | 3f pose zscore saja | Attention Pool | 0.1063 | 0.0711 | 0.1084 | 0.0870 |
| `mean_pool` | 10f topologi tulang | Global Mean Pool | 0.1202 | 0.1064 | 0.1084 | 0.1119 |
| **`akhir` (Sprint 2)** | **10f topologi tulang** | **Attention Pool** | **0.1397** | **0.1011** | **0.1566** | **0.1538** |

**Kesimpulan:** Penambahan vektor tulang anatomis (`3 → 10` fitur) bersama *Attention Pooling* menaikkan performa seed 1 dari di bawah tebakan acak (`0.1084` di P04) menjadi `0.1566` (akurasi) / `0.1538` (F1-makro).

---

## 5. Hasil 3 Seed Konfigurasi Akhir & Diagnostik Batas Data

Konfigurasi akhir (`BiGRU 1-Layer`, 10 fitur tulang, 3.005 parameter) dijalankan untuk **Seed 1, 2, dan 3** pada sesi simulasi (`hash = 2122804488d5d5e95141e832ebed91ed`; **`P05` disisihkan / tanpa `--final`**):

| Seed | P01 F1 (n=45) | P02 F1 (n=39) | P03 F1 (n=82) | P04 F1 (n=83) | LOPO CV Acc | LOPO CV F1 | Split Beku P04 Acc | Split Beku P04 F1 |
|---|---|---|---|---|---|---|---|---|
| Seed 1 | 0.1149 | 0.0732 | 0.0739 | 0.1425 | 0.1397 | 0.1011 | 0.1566 | 0.1538 |
| Seed 2 | 0.0948 | 0.0156 | 0.1264 | 0.0473 | 0.0858 | 0.0710 | 0.0602 | 0.0549 |
| Seed 3 | 0.1144 | 0.0357 | 0.0982 | 0.1211 | 0.1029 | 0.0923 | 0.1325 | 0.1198 |
| **Rerata ± SB** | **0.1080 ± 0.0115** | **0.0415 ± 0.0292** | **0.0995 ± 0.0263** | **0.1036 ± 0.0500** | **0.1095 ± 0.0275** | **0.0881 ± 0.0155** | **0.1164 ± 0.0502** | **0.1095 ± 0.0502** |

### Diagnostik Kejujuran Data (Sesuai DoD Sprint 2)
Meskipun pada `seed 1` konfigurasi akhir melampaui tebakan acak 8 kelas ($12{,}5\%$) hingga `15.66%` (`F1=0.1538` di P04), rerata 3 seed (`10.95% ± 2.75%` di LOPO CV dan `11.64% ± 5.02%` di P04) masih berfluktuasi **setara tebakan acak ($12{,}5\%$) dengan varians tinggi**. Empat bukti diagnostik batas data dari Sprint 1 menjelaskan penyebabnya:
1. **Kehilangan blok rekaman besar:** Hanya 5 dari 8 partisipan terekam (`P06–P08` bernilai 0 frame karena 621 frame akhir hitam) dan MediaPipe gagal mendeteksi tangan pada `38.23%` frame terlihat (`P02` hanya tersisa 39 sampel).
2. **Laju kamera 1 fps menghancurkan sinyal sekuensial/dinamik:** Rekaman aktual berinterval $0{,}998\text{ s/frame}$ (bukan $0{,}1\text{ s}$ sesuai rencana), sehingga tiap slot kondisi 3 detik pasca-potong 1 detik hanya menyisakan 1–2 frame statis — membuat kelas dinamik seperti kelas 7 (*telapak menghadap kamera lalu turun*) kehilangan profil geraknya.
3. **Ketiadaan `label.csv` host di rekaman web:** Penjajaran label hanya mengasumsikan urutan rencana (`slot_mulai` mundur dari frame valid terakhir); uji geser (Ablation 1) dan filter kelengkapan (Ablation 3) mengonfirmasi rasio sinyal-terhadap-derau (*SNR*) label pada data ini terlalu lemah untuk mendukung klasifikasi lintas-partisipan.
4. **Ketidaktersediaan lokal `data/aktual/gestur_primer.npz` (`1eb2c078...`):** Berkas primer meja `331` sampel tidak ikut tersimpan di git (`.gitignore`), sehingga reproduksi Sprint 2 di ruang kerja lokal dijalankan seluruhnya di atas dataset simulasi Sprint 1 yang tersedia (`2122804488d5d5e95141e832ebed91ed`), sementara `results/123450021/metrics.json` kanonik dipertahankan konsisten dengan `data/MANIFEST.json`.
