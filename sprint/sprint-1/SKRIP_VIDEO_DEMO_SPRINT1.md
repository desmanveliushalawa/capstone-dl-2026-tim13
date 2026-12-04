# Naskah & Panduan Lengkap Rekaman Video Demo Sprint 1 — Tim 13
**Proyek:** Ruang Cerdas 5 Volt — Gestur Tangan Pengendali Meja (Kamera)  
**Target Tiket:** `#10` (*Rekaman Demo Sprint 1*) & `#3` (*Sprint Goal, Log Sprint, dan Demo Sprint 1*)  
**Estimasi Durasi Video:** 6 – 8 Menit (Maksimal 10 Menit)

---

## ⚙️ BAGIAN 0: PERSIAPAN SEBELUM KLIK *RECORD*

1. **Aplikasi Perekam Layar:** Gunakan **OBS Studio**, **Microsoft Clipchamp**, atau **Xbox Game Bar** (`Win + Alt + R`). Pastikan mikrofon aktif dan suara terdengar jelas.
2. **Posisi Kerja:** Buka **VS Code** pada folder repositori `capstone-dl-2026-starter` (pastikan berada di branch `main` atau `123450114/kerja` yang sudah di-merge).
3. **Buka Tab Berikut di VS Code Secara Berurutan** (agar saat merekam tinggal klik tab, tidak perlu mencari-cari folder):
   - Tab 1: `README.md` (scroll ke bagian bawah: *Reproduksi Pipeline Tim 13*)
   - Tab 2: `data/MANIFEST.json`
   - Tab 3: `models/123450114/run.py`
   - Tab 4: `src/protokol/PROTOKOL.md`
   - Tab 5: `models/122450130/run.py`
   - Tab 6: `models/122450125/run.py`
   - Tab 7: `run_all.py`
   - Tab 8: `models/123450021/run.py`
   - Tab 9: `scripts/baseline_rf.py`
   - Tab 10: `models/123450032/run.py`
   - Tab 11: `reports/hasil_komparasi.md`
   - Tab 12: `reports/hasil_komparasi_simulasi.md`
4. **Siapkan Terminal PowerShell** di bagian bawah VS Code (`Ctrl + ~`), lalu jalankan dulu perintah encoding agar tampilan rapi:
   ```powershell
   $env:PYTHONIOENCODING="utf-8"
   cls
   ```

---

## 🎬 BAGIAN 1: PEMBUKA, DATA MEJA & JALUR AUTOENCODER (0:00 – 1:30)
**Pembicara:** **Desman Velius Halawa** (`123450114` — Koordinator & Penanggung Jawab AE)

### 📍 Yang Ditampilkan di Layar & Letaknya
1. Mulai dengan menampilkan **Tab 1 (`README.md`)** pada bagian *Reproduksi Pipeline Tim 13*.
2. Klik *Explorer* di panel kiri VS Code $\rightarrow$ buka folder **`data/aktual/`** (tunjukkan ada folder `kamera/`, folder `sesi-20261118-123649/label.csv`, dan berkas `gestur_primer.npz`).
3. Pindah ke **Tab 2 (`data/MANIFEST.json`)** (di dalam folder `data/`).
4. Pindah ke **Tab 3 (`models/123450114/run.py`)** (di dalam folder `models/123450114/`).

### 🎙️ Naskah Lengkap untuk Dibaca Desman
> "Assalamualaikum warahmatullahi wabarakatuh, salam sejahtera untuk kita semua.  
> Perkenalkan, kami dari **Tim 13** mata kuliah Capstone Deep Learning ITERA, dengan studi kasus **Gestur Tangan Pengendali Meja Berbasis Kamera pada Ruang Cerdas 5 Volt**.  
> Saya **Desman Velius Halawa**, NIM `123450114`, selaku Koordinator Tim sekaligus penanggung jawab jalur **Autoencoder**, bersama keempat rekan saya: **Bastian**, **Nasywa**, **Khoirul**, dan **Aditya**.
>
> Pada video demo Sprint 1 ini, kami akan mendemonstrasikan alur kerja proyek dari hulu ke hilir — mulai dari **data meja**, **pemotong jendela & protokol evaluasi**, **eksekusi kelima jalur model Deep Learning dan pembanding non-DL**, hingga **tabel komparasi akhir** — menggunakan perintah reproduksi yang sudah kami dokumentasikan di berkas **`README.md`** di layar ini, sehingga dapat diulang secara konsisten oleh siapa pun.
>
> *[Arahkan kursor ke Explorer sebelah kiri -> folder `data/aktual/`]*  
> Pertama, mari kita lihat bagian **Data Meja**. Data primer kami berasal dari rekaman sesi fisik Meja 5 Volt pada tanggal **18 November 2026**, yang terdiri atas citra kamera di folder `data/aktual/kamera/` dan berkas `label.csv` berisi **384 kondisi eksperimen** (8 gestur, 2 taraf lampu, dan 3 ulangan).  
> Dari rekaman tersebut, skrip `scripts/ekstrak_landmark_aktual.py` menyaring frame setelah membuang 1 detik pertama fase transisi tangan, dan menghasilkan **658 frame kandidat**. Setelah diekstraksi menggunakan MediaPipe Hands, terkumpul **331 sampel valid** berdimensi 21 titik koordinat 3D `(x, y, z)` di berkas **`data/aktual/gestur_primer.npz`**, yang mencakup 5 partisipan aktif yaitu `P01`, `P02`, `P04`, `P05`, dan `P06`.
>
> *[Pindah ke Tab 2: `data/MANIFEST.json`]*  
> Seluruh integritas data ini dikunci di **`data/MANIFEST.json`** dengan sidik jari **`data_hash` `1eb2c0788c58a99821d9b44aea1f7c48`**, sehingga setiap anggota tim dipastikan melatih model pada dataset yang persis sama.
>
> *[Pindah ke Tab 3: `models/123450114/run.py`]*  
> Sebelum masuk ke demo eksekusi, saya jelaskan singkat model saya pada jalur **Autoencoder** di **`models/123450114/run.py`**. Data `[N, 21, 3]` terlebih dahulu distandarisasi hanya menggunakan statistik data latih, lalu diratakan menjadi vektor **63 fitur**. Arsitekturnya terdiri dari **Encoder (`63 -> 32 -> 16`)**, **Decoder (`16 -> 32 -> 63`)**, dan **Classifier Head (`16 -> 8`)**.  
> Pelatihan dilakukan dua tahap dengan optimizer **AdamW**: pertama *pre-training* rekonstruksi MSE selama 40 epoch agar representasi laten 16 dimensi menangkap struktur geometri tangan, lalu dilanjutkan *fine-tuning* klasifikasi menggunakan *joint loss* (`CrossEntropy + 0.1 * MSE`).  
> Selanjutnya, bagian pemotong jendela, protokol evaluasi, dan jalur CNN akan dijelaskan oleh **Bastian**."

---

## 🎬 BAGIAN 2: PEMOTONG JENDELA, PROTOKOL & JALUR CNN (1:30 – 2:45)
**Pembicara:** **Bastian Heskia Silaban** (`122450130` — Penjaga Data & Penanggung Jawab CNN)

### 📍 Yang Ditampilkan di Layar & Letaknya
1. Pindah ke **Tab 4 (`src/protokol/PROTOKOL.md`)** (di folder `src/protokol/`).
2. Buka folder **`sprint/sprint-1/sesi_simulasi/`** di *Explorer* sebelah kiri (tunjukkan `dataset.npz`, `label.csv`, `sesi.json`).
3. Arahkan ke **Terminal PowerShell** di bawah VS Code dan jalankan:
   ```powershell
   python sprint/sprint-1/meja.py --simulasi periksa sprint/sprint-1/sesi_simulasi
   ```
4. Pindah ke **Tab 5 (`models/122450130/run.py`)** (di folder `models/122450130/`).

### 🎙️ Naskah Lengkap untuk Dibaca Bastian
> "Terima kasih Desman. Saya **Bastian Heskia Silaban**, NIM `122450130`, selaku **Penjaga Data & Evaluasi** serta penanggung jawab jalur **CNN**.
>
> *[Tunjukkan Tab 4: `src/protokol/PROTOKOL.md`]*  
> Di layar ini adalah **`src/protokol/PROTOKOL.md`**, dokumen aturan baku tim yang dijalankan langsung oleh kode di `src/protokol/data.py`. Ada empat aturan utama yang kami terapkan:  
> Pertama, **membuang 1 detik pertama** pada setiap kondisi berdurasi 3 detik untuk menghilangkan fase transisi tangan naik.  
> Kedua, **pemisahan split berdasarkan partisipan**, agar satu orang yang sama tidak pernah muncul di data latih dan data uji sekaligus.  
> Ketiga, **normalisasi pose dan standardisasi mean/std** hanya dihitung dari data latih.  
> Keempat, metrik utama komparasi adalah **F1-makro dan akurasi**.
>
> *[Arahkan ke Terminal PowerShell, jalankan perintah pemeriksaan]*  
> Untuk membuktikan bahwa pemotong jendela pada **`sprint/sprint-1/meja.py`** berjalan bersih tanpa kebocoran data, saya jalankan perintah:  
> `python sprint/sprint-1/meja.py --simulasi periksa sprint/sprint-1/sesi_simulasi`.  
> Dapat kita lihat hasilnya: **`Pemeriksaan: 82 butir, 0 gagal — LULUS`**. Artinya irisan peserta, kondisi, frame, hingga kecocokan statistik normalisasi pada data simulasi telah terverifikasi aman.
>
> *[Pindah ke Tab 5: `models/122450130/run.py`]*  
> Selanjutnya pada jalur model saya di **`models/122450130/run.py`**, saya mengimplementasikan **1D-Convolutional Neural Network (1D-CNN)**. Koordinat masukan `[N, 21, 3]` diubah menjadi format *channel-first* **`[N, 3, 21]`** agar filter konvolusi 1D menyapu sepanjang 21 titik sendi tangan. Arsitekturnya memiliki dua blok `Conv1d` (`3 -> 16 -> 32` kanal) yang dilengkapi `BatchNorm1d`, aktivasi `ReLU`, `MaxPool1d`, `AdaptiveAvgPool1d`, serta regularisasi `Dropout(0.2)` sebelum lapisan klasifikasi 8 kelas dengan optimizer Adam.  
> Selanjutnya, bagian jalur Transfer Learning dan integrasi tim akan dijelaskan oleh **Nasywa**."

---

## 🎬 BAGIAN 3: JALUR TRANSFER LEARNING & INTEGRASI `run_all.py` (2:45 – 3:45)
**Pembicara:** **Nasywa Nur Afifah** (`122450125` — Integrator & Penanggung Jawab TL)

### 📍 Yang Ditampilkan di Layar & Letaknya
1. Di *Explorer* kiri, klik folder **`sprint/sprint-1/sesi_simulasi/roi/P01/`** dan klik salah satu file `.jpg` untuk menampilkan gambar potongan tangan.
2. Pindah ke **Tab 6 (`models/122450125/run.py`)** (di folder `models/122450125/`).
3. Pindah ke **Tab 7 (`run_all.py`)** (di root repositori).

### 🎙️ Naskah Lengkap untuk Dibaca Nasywa
> "Terima kasih Bastian. Saya **Nasywa Nur Afifah**, NIM `122450125`, selaku **Integrator** tim dan penanggung jawab jalur **Transfer Learning (TL)**.
>
> *[Tunjukkan gambar ROI di `sprint/sprint-1/sesi_simulasi/roi/P01/`]*  
> Di sini kita dapat melihat contoh potongan citra tangan atau *Region of Interest* (ROI) berukuran `224x224` piksel yang dihasilkan oleh pemotong jendela tim pada mode simulasi.
>
> *[Pindah ke Tab 6: `models/122450125/run.py`]*  
> Pada **`models/122450125/run.py`**, rancangan Transfer Learning kami adaptif terhadap sumber data:  
> Ketika dijalankan pada sumber **`simulasi`** yang memiliki potongan citra ROI, model memuat *backbone* konvolusional **MobileNetV3-Small** pralatih ImageNet dalam keadaan dibekukan (*frozen*) untuk mengekstrak representasi fitur berdimensi **576**, lalu melatih *classifier head* (`576 -> 128 -> 64 -> 8`) dengan `BatchNorm1d` dan `Dropout(0.3, 0.2)`.  
> Sedangkan ketika dijalankan pada sumber **`aktual`** (`gestur_primer.npz`) yang hanya menyimpan vektor landmark `21x3`, model otomatis beralih menggunakan `TransferMLPGesture` pada 63 fitur pose dengan standardisasi statistik data latih dan optimizer AdamW.
>
> *[Pindah ke Tab 7: `run_all.py`]*  
> Sebagai Integrator, saya juga menjaga skrip **`run_all.py`** di root repositori. Skrip ini menjadi **satu perintah reproduksi utama** yang mengeksekusi baseline starter dosen (`src.common.baseline`) diikuti seluruh lima model anggota di folder `models/`, memverifikasi hasil melalui `src.common.evaluate`, lalu merangkumnya ke tabel perbandingan di `reports/hasil_komparasi.md`.  
> Selanjutnya, bagian jalur RNN dan pembanding non-DL akan dijelaskan oleh **Khoirul**."

---

## 🎬 BAGIAN 4: JALUR RNN (BiLSTM) & PEMBANDING NON-DL (3:45 – 4:45)
**Pembicara:** **Khoirul Muttoharoh** (`123450021` — Analis Utama & Penanggung Jawab RNN)

### 📍 Yang Ditampilkan di Layar & Letaknya
1. Pindah ke **Tab 8 (`models/123450021/run.py`)** (di folder `models/123450021/`).
2. Pindah ke **Tab 9 (`scripts/baseline_rf.py`)** (di folder `scripts/`).

### 🎙️ Naskah Lengkap untuk Dibaca Khoirul
> "Terima kasih Nasywa. Saya **Khoirul Muttoharoh**, NIM `123450021`, selaku **Analis Utama** dan penanggung jawab jalur **RNN** serta model **pembanding non-Deep Learning**.
>
> *[Pindah ke Tab 8: `models/123450021/run.py`]*  
> Pada **`models/123450021/run.py`**, saya memodelkan 21 titik koordinat sendi tangan sebagai sebuah sekuens topologis berurutan dengan masukan **`[N, 21, 3]`**. Setelah dilakukan standardisasi dari data latih, data masuk ke arsitektur **Bidirectional LSTM 2-layer** (`hidden_size=32`) untuk menangkap dependensi dua arah antar-ruas jari. Keluaran sekuens kemudian diagregasi menggunakan *global mean pooling* dan regularisasi *dropout* ganda (`0.2`) sebelum klasifikasi 8 kelas gestur.
>
> *[Pindah ke Tab 9: `scripts/baseline_rf.py`]*  
> Untuk mengukur apakah arsitektur Deep Learning tim benar-benar memberikan nilai tambah, kami juga menyiapkan pembanding non-Deep Learning pada **`scripts/baseline_rf.py`** menggunakan **Random Forest Classifier** (100 pohon, `seed=2026`) dengan **93 fitur geometri fisik tangan**, yaitu: 63 koordinat ternormalisasi, 15 fitur sudut sendi antar-ruas pada 5 rantai jari, 5 jarak ujung jari ke pergelangan tangan, 4 jarak antar-ujung jari untuk mengenali gestur presisi seperti tanda OK, serta 6 statistik rentang dan rata-rata koordinat.  
> Selanjutnya, jalur Transformer, eksekusi live perintah reproduksi, dan pembacaan tabel komparasi akan disampaikan oleh **Aditya**."

---

## 🎬 BAGIAN 5: JALUR TRANSFORMER, DEMO LIVE & TABEL KOMPARASI (4:45 – 6:30)
**Pembicara:** **Aditya Taufiqurrohman** (`123450032` — Reproduksi, Demo & Penanggung Jawab Transformer)

### 📍 Yang Ditampilkan di Layar & Letaknya
1. Pindah ke **Tab 10 (`models/123450032/run.py`)** (di folder `models/123450032/`).
2. Arahkan ke **Terminal PowerShell** di bawah VS Code, ketik dan jalankan kedua perintah berikut:
   ```powershell
   $env:PYTHONIOENCODING="utf-8"; $env:PROTOKOL_SUMBER="aktual"; python run_all.py --seeds 1
   ```
   *(Tunggu hingga selesai mencetak seluruh 5 model dan `tabel komparasi -> reports\hasil_komparasi.md`, lalu jalankan):*
   ```powershell
   python scripts/baseline_rf.py --seed 2026
   ```
3. Pindah ke **Tab 11 (`reports/hasil_komparasi.md`)** (di folder `reports/`).
4. Pindah sebentar ke **Tab 12 (`reports/hasil_komparasi_simulasi.md`)** (di folder `reports/`).

### 🎙️ Naskah Lengkap untuk Dibaca Aditya
> "Terima kasih Khoirul. Saya **Aditya Taufiqurrohman**, NIM `123450032`, selaku penanggung jawab **Reproduksi & Demo** serta jalur **Transformer**.
>
> *[Tunjukkan Tab 10: `models/123450032/run.py`]*  
> Pada **`models/123450032/run.py`**, saya membangun **Transformer Encoder** kecil (`2` layer, `4` attention head, `d_model=32`, `pre-norm`) yang memperlakukan 21 titik sendi tangan sebagai 21 token spasial dengan *learned positional embedding* dan token `CLS`. Pelatihan menggunakan optimizer **AdamW** dan penjadwalan *learning rate* **OneCycleLR**.
>
> *[Arahkan ke Terminal PowerShell, jalankan `run_all.py`]*  
> Sekarang, mari kita jalankan demo reproduksi lengkapnya di terminal pada dataset primer meja dengan perintah:  
> `$env:PROTOKOL_SUMBER="aktual"; python run_all.py --seeds 1`.  
> *(Tunggu ~25 detik sambil menjelaskan apa yang muncul di terminal)*  
> Dapat dilihat di terminal: sistem menjalankan baseline starter dosen terlebih dahulu, lalu berurutan mengeksekusi model **TL (`122450125`)**, **CNN (`122450130`)**, **RNN (`123450021`)**, **Transformer (`123450032`)**, dan **Autoencoder (`123450114`)**. Setiap model mencetak ukuran masukan dan keluarannya dengan jelas, lalu otomatis dinilai lewat `src.common.evaluate` dan disimpan ke `results/<nim>/metrics.json`.
>
> *[Jalankan `python scripts/baseline_rf.py --seed 2026` di Terminal]*  
> Kita jalankan juga pembanding non-DL-nya: `python scripts/baseline_rf.py --seed 2026`. Terlihat Random Forest menghasilkan **akurasi validasi `42.42%` (`0.4242`)** dan **Macro-F1 `0.3469`**, dengan **`data_hash = 1eb2c0788c58a99821d9b44aea1f7c48`** yang cocok 100% dengan `data/MANIFEST.json`.
>
> *[Pindah ke Tab 11: `reports/hasil_komparasi.md`]*  
> Sekarang mari kita lihat hasil akhirnya di **`reports/hasil_komparasi.md`**. Pada data primer meja (`n_val = 33`), seluruh lima model Deep Learning tim telah berhasil melampaui baseline dosen (`val_acc = 0.1818`, `val_macro_f1 = 0.1417`):  
> - **Autoencoder (`123450114`):** `val_acc = 0.4242`, `val_macro_f1 = 0.4282`  
> - **Transfer Learning (`122450125`):** `val_acc = 0.3939`, `val_macro_f1 = 0.3336`  
> - **1D-CNN (`122450130`):** `val_acc = 0.3636`, `val_macro_f1 = 0.2995`  
> - **Transformer (`123450032`):** `val_acc = 0.2727`, `val_macro_f1 = 0.2777`  
> - **BiLSTM / RNN (`123450021`):** `val_acc = 0.2121`, `val_macro_f1 = 0.1690`  
>
> *[Pindah ke Tab 12: `reports/hasil_komparasi_simulasi.md`]*  
> Kami juga memisahkan dengan jelas hasil pengujian pada data simulasi (`n_val = 83`) di **`reports/hasil_komparasi_simulasi.md`** agar tidak bercampur dengan data primer meja. Untuk penutup, saya kembalikan ke Desman."

---

## 🎬 BAGIAN 6: PENUTUP & RENCANA SPRINT 2 (6:30 – 7:00)
**Pembicara:** **Desman Velius Halawa** (`123450114`)

### 📍 Yang Ditampilkan di Layar & Letaknya
* Tetap tampilkan **`reports/hasil_komparasi.md`** atau **`README.md`**.

### 🎙️ Naskah Lengkap untuk Dibaca Desman
> "Terima kasih Aditya. Sebagai kesimpulan Sprint 1, seluruh komponen tim — mulai dari pengambilan data meja, pemotong jendela, validasi anti-kebocoran, kelima keluarga model Deep Learning, pembanding non-DL, hingga skrip reproduksi `run_all.py` — telah berjalan dengan valid dan terdokumentasi di `README.md`.  
> Pada **Sprint 2** berikutnya, tim kami akan memfokuskan penyetelan *hyperparameter*, minimal dua studi *ablation* per model, evaluasi lengkap 3 seed pada konfigurasi terbaik, serta demonstrasi langsung purwarupa pada Meja 5 Volt.  
> Demikian demonstrasi dari Tim 13. Terima kasih atas perhatian Bapak Pembimbing dan Bapak Pengelola Meja. Wassalamualaikum warahmatullahi wabarakatuh."

---

## ✅ BAGIAN 7: SETELAH REKAMAN SELESAI
1. **Upload Video:** Unggah video ke **YouTube (*Unlisted* / Tidak Publik)** atau **Google Drive** (set akses: *"Siapa saja yang memiliki link dapat melihat"*).
2. **Merge PR `README.md`:** Pastikan PR `123450114/kerja` $\rightarrow$ `main` di GitHub sudah di-**Merge** sehingga `README.md` terbaru ada di `main`.
3. **Kirim di Papan Tim (`+ Kirim demo`):** Klik tombol biru **`+ Kirim demo`** di tab Papan DSWorkbench dan tempel link video.
4. **Tutup Tiket `#10` (Aditya):**
   - Tempel **link video** + **link `https://github.com/desmanveliushalawa/capstone-dl-2026-tim13/blob/main/README.md`** di kolom **`Tautan`** (tekan **`Enter`** setelah masing-masing link!).
   - Kirim komentar konfirmasi, lalu ubah **`Status`** $\rightarrow$ **`Review`**.
