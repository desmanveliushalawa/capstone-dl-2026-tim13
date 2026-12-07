# Ablation Transfer Learning Sprint 2 — 122450125

**Dibuat:** 2026-12-07  
**Data:** Sprint 1 apa adanya, 333 sampel / 5 partisipan; ablation hanya P01–P04.  
**Backbone:** MobileNetV3-Small pralatih ImageNet (dibekukan), kepala MLP 576→128→64→8.  
**Seed ablation:** 1 (satu seed); P05 tidak disentuh.

## Ringkasan

- Tidak ada puncak di G0: F1(G0)=0.0989 dan rentang G1–G3 0.1245–0.1389; geser label tidak menurunkan skor secara berarti, jadi fitur ROI tidak membawa sinyal gestur yang selaras dengan label.
- P1_roi_resmi tertinggi (macro-F1 0.1589) dibanding P1_roi_bingkai (0.1095); selisih sekecil ini belum cukup untuk mengunggulkan satu modalitas.
- S0 (acak per contoh) macro-F1 0.7009 vs S1 (per partisipan) 0.1589; selisih 0.5420 menunjukkan split acak membesarkan skor lewat identitas partisipan.

## Deteksi tangan MediaPipe

- MediaPipe: `1.3.0`; model `hand_landmarker.task float16 v1`.
- Frame total / terlihat: 1670 / 1049 (62.81%).
- Frame dengan tangan terdeteksi: 648 (61.77% dari yang terlihat, 38.80% dari total).

| Peserta | Frame terlihat | Tangan terdeteksi | Persen |
|---|---:|---:|---:|
| P01 | 240 | 97 | 40.42% |
| P02 | 200 | 65 | 32.50% |
| P03 | 193 | 163 | 84.46% |
| P04 | 214 | 158 | 73.83% |
| P05 | 202 | 165 | 81.68% |

## G — Geser label (fitur ROI tangan per bingkai)

Probe: StandardScaler + NearestCentroid, GroupKFold 4 lipat (P01–P04). Peluang acak 8 kelas = 0,1250.

| Varian | Offset | Akurasi | Macro-F1 |
|---|---:|---:|---:|
| G0 | +0 | 0.1165 | 0.0989 |
| G1 | +1 | 0.1365 | 0.1355 |
| G2 | +2 | 0.1486 | 0.1389 |
| G3 | +3 | 0.1325 | 0.1245 |

- Tidak ada puncak di G0: F1(G0)=0.0989 dan rentang G1–G3 0.1245–0.1389; geser label tidak menurunkan skor secara berarti, jadi fitur ROI tidak membawa sinyal gestur yang selaras dengan label.

## P — Badan atas vs ROI tangan (kepala TL, seed 1)

| Varian | Input | Akurasi | Macro-F1 |
|---|---|---:|---:|
| P0_badan_atas | RGB badan atas (atas 90% bingkai) | 0.1446 | 0.1195 |
| P1_roi_resmi | ROI tangan resmi Sprint 1 (satu per kondisi) | 0.1647 | 0.1589 |
| P1_roi_bingkai | ROI tangan per bingkai (crop ulang, 21 landmark) | 0.1245 | 0.1095 |

- P1_roi_resmi tertinggi (macro-F1 0.1589) dibanding P1_roi_bingkai (0.1095); selisih sekecil ini belum cukup untuk mengunggulkan satu modalitas.

## S — Split acak vs split per partisipan (kepala TL, seed 1)

| Varian | Akurasi | Macro-F1 |
|---|---:|---:|
| S0_acak_per_contoh | 0.7108 | 0.7009 |
| S1_per_partisipan | 0.1647 | 0.1589 |

- S0 (acak per contoh) macro-F1 0.7009 vs S1 (per partisipan) 0.1589; selisih 0.5420 menunjukkan split acak membesarkan skor lewat identitas partisipan.

## Batas

- Data Sprint 1 dipakai apa adanya; tidak ada pengambilan data ulang.
- Ablation hanya memakai P01–P04; P05 (uji beku) tidak dievaluasi dan --final tidak dijalankan.
- Satu seed untuk ablation; tiga seed hanya untuk konfigurasi akhir.
- ROI resmi hanya satu per kondisi (193 citra), sehingga beberapa sampel berbagi citra yang sama; ROI per bingkai dipakai untuk uji geser label.
- Interval antar bingkai ≈0,998 detik; satu langkah geser ≈1 detik, bukan satu bingkai video 30 fps.
- Semua skor berada di dekat peluang acak 0,125; konfigurasi akhir tetap dijalankan tiga seed sebagai dokumentasi, bukan klaim peningkatan.

