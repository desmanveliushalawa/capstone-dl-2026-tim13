# Diagnostik Mutu Data Sprint 2 — Tim 13

**Dibuat:** 2026-12-07  
**Data:** Sprint 1 apa adanya (tanpa pengambilan data ulang)  
**Status tim:** L3 — data Sprint 1 belum menjawab pertanyaan kasus

## Kesimpulan

- Uji geser label: F1(offset 0)=0.1256; puncak di offset 4 (0.1666); rerata 0.1221 ± 0.0243. Tidak ada puncak di offset 0; kurva geser label datar seperti acak.
- Uji acak label: F1 observasi 0.1256 vs null 0.1080 ± 0.0167; p=0.1386. F1 label asli tidak berbeda dari sebaran label acak (p >= 0,05).
- Sidik blok: akurasi identitas partisipan 0.6817 vs peluang 0.2000; silhouette partisipan -0.0396 vs gestur -0.0922. Identitas partisipan jauh lebih mudah diprediksi daripada peluang acak; fitur membawa sidik blok/orang.
- Rekaman: 1670 frame, 1049 terlihat (62.81%), interval 0.9981 s; 47/240 kondisi tanpa sampel, 101/240 kondisi ≤ 1 sampel. P08 ada di data: False.
- Modalitas hilang di berkas aktual lokal: kondisi, frame, t_host, bbox, tangan, lampu, ulangan, versi; ROI citra: ada (193 citra di sesi simulasi).
- Hash: semua 7 metrics.json memakai 1eb2c0788c58a99821d9b44aea1f7c48 (cocok=True); tetapi hash kanonik berkas lokal = 01ac48653649b59c2590962f3492e9a1 (cocok manifest=False). Dataset sesi = e5f6a5b0c2789053b1a2f645a5bf3859, manifest sesi = e5f6a5b0c2789053b1a2f645a5bf3859 (cocok=True).
- Pemasangan: 333/333 baris aktual identik dengan sesi simulasi; Berkas aktual lokal identik baris-per-baris dengan dataset sesi simulasi; bukan dataset primer 331 sampel yang dirujuk MANIFEST.

## 1. Integritas data dan hash

| Butir | Nilai |
|---|---|
| `data_hash` tertulis di MANIFEST | `1eb2c0788c58a99821d9b44aea1f7c48` |
| `data_hash` hitung ulang dari berkas lokal | `01ac48653649b59c2590962f3492e9a1` |
| Cocok? | **False** |
| SHA-256 mentah `gestur_primer.npz` | `420d89940149b79193f4a56e5dc5460c` |
| SHA-256 mentah `dataset.npz` sesi | `e5f6a5b0c2789053b1a2f645a5bf3859` |
| `hash_dataset` di `sesi.json` | `e5f6a5b0c2789053b1a2f645a5bf3859` |
| `data_hash` sesi di MANIFEST | `e5f6a5b0c2789053b1a2f645a5bf3859` |
| Cocok dengan berkas sesi? | **True** |
| Metrics anggota | 7 berkas; nilai unik ['1eb2c0788c58a99821d9b44aea1f7c48'] |
| Semua metrics cocok MANIFEST? | **True** |
| Data uji `--final` belum disentuh? | **True** |

Pemasangan data:

| Butir | Nilai |
|---|---|
| Baris aktual identik dengan sesi | 333/333 |
| Jarak tetangga terdekat maks | 1.0323827126512697e-07 |
| `y` identik | True |

## 2. Mutu rekaman

| Butir | Nilai |
|---|---|
| Frame total / terlihat | 1670 / 1049 |
| Fraksi terlihat | 62.81% |
| Interval terukur | 0.9981 s |
| Durasi kondisi / buang awal | 3.0 s / 1.0 s |
| Peserta rencana / terdeteksi | 8 / 5 |
| Peserta hilang | P06, P07, P08 |
| Kondisi terisi | 193/240 |
| Kondisi tanpa sampel | 47 |
| Kondisi ≤ 1 sampel | 101 |
| Histogram sampel/kondisi | {'0': 47, '1': 54, '2': 138, '3': 1} |

Frame tanpa tangan per taraf lampu:

| Lampu | Frame slot | Frame bertangan | Tanpa tangan | Kondisi tanpa frame |
|---|---:|---:|---:|---:|
| 128 | 240 | 170 | 29.17% | 0 |
| 255 | 240 | 163 | 32.08% | 0 |

## 3. Modalitas yang hilang

- Kunci aktual: `X, y, partisipan`
- Kunci sesi: `X, y, peserta, kondisi, frame, t_host, bbox, gestur, lampu, ulangan, tangan, versi`
- Metadata hilang di aktual: `kondisi, frame, t_host, bbox, tangan, lampu, ulangan, versi`
- ROI: 193 citra; ada = True
- Sensor: suhu kosong 0, lux kosong 0, pintu kosong 384/384
- Sensor terhubung ke sampel: False

## 4. Uji geser label

Probe: StandardScaler + NearestCentroid, GroupKFold per partisipan. Lebar offset ±12.

| Offset | F1-makro | Akurasi |
|---:|---:|---:|
| -12 | 0.1048 | 0.1201 |
| -11 | 0.1027 | 0.1201 |
| -10 | 0.1315 | 0.1502 |
| -9 | 0.1314 | 0.1652 |
| -8 | 0.1293 | 0.1682 |
| -7 | 0.1551 | 0.1832 |
| -6 | 0.1202 | 0.1321 |
| -5 | 0.1043 | 0.1081 |
| -4 | 0.1571 | 0.1622 |
| -3 | 0.1498 | 0.1622 |
| -2 | 0.1289 | 0.1351 |
| -1 | 0.1308 | 0.1321 |
| 0 | 0.1256 | 0.1231 **<— 0** |
| 1 | 0.1386 | 0.1502 |
| 2 | 0.1423 | 0.1592 |
| 3 | 0.1283 | 0.1562 |
| 4 | 0.1666 | 0.1712 |
| 5 | 0.1443 | 0.1562 |
| 6 | 0.0996 | 0.1171 |
| 7 | 0.0988 | 0.1171 |
| 8 | 0.0824 | 0.0931 |
| 9 | 0.0725 | 0.0841 |
| 10 | 0.0906 | 0.1051 |
| 11 | 0.1025 | 0.1351 |
| 12 | 0.1152 | 0.1141 |

- F1 pada offset 0: **0.1256**
- Puncak: offset 4 = 0.1666
- Rerata ± simpangan: 0.1221 ± 0.0243
- Puncak di offset 0: **False**
- Korelasi |offset| vs F1: -0.5239

## 5. Uji acak label

| Butir | Nilai |
|---|---|
| Permutasi | 100 |
| F1 observasi | 0.1256 |
| Null rerata ± sb | 0.1080 ± 0.0167 |
| Null min / maks | 0.0577 / 0.1413 |
| p-value | 0.1386 |
| Berbeda dari acak (α=0,05) | **False** |

## 6. Sidik blok / pemasangan

| Butir | Nilai |
|---|---|
| Akurasi klasifikasi partisipan | 0.6817 |
| Peluang acak | 0.2000 |
| Rasio terhadap acak | 3.4084 |
| Silhouette partisipan | -0.0396 |
| Silhouette gestur | -0.0922 |
| Rerata F partisipan / gestur | 4.5639 / 1.259 |

## 7. Batas dan tindakan

- Data Sprint 1 dipakai apa adanya; tidak ada pengambilan data ulang.
- Tidak ada `--final`; data uji belum disentuh.
- Sprint 2 tidak menjalankan tuning/seed baru; bila tiga seed dipakai, hanya pada satu jalur (CNN).
- Wajah pada citra repo sudah disamarkan manual (satu citra contoh); README/reports tidak merujuk gambar. Skrip tidak memverifikasi blur secara otomatis.
- Bila berkas resmi 331 sampel tersedia, ulangi diagnostik dan perbarui hash.

