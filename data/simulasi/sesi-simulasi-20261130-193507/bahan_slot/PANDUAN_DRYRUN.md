# Panduan Dryrun Tanpa Meja - Tim 13

Latihan ini dilakukan **tanpa meja, kamera, ESP32, atau lampu**. Tujuannya melatih urutan, timing, dan pembacaan gestur.

## Langkah

1. Siapkan 8 gestur dan timer.
2. Operator membacakan urutan 48 kondisi untuk satu partisipan.
3. Partisipan menahan gestur 3 detik, lalu menurunkan tangan 0,5 detik.
4. Operator mencatat tangan dominan dan kendala di lembar sesi.
5. Ulangi untuk seluruh partisipan; lakukan minimal 2 putaran.
6. Setelah lancar, jalankan gladi dengan kamera di meja uji.

## Contoh urutan 48 kondisi - P01

| No | Gestur | Lampu | Ulangan | Tahan | Jeda |
|---|---|---|---|---|---|
| 1 | Tangan terbuka | PWM 128 | 1 | 3 detik | 0,5 detik |
| 2 | Tangan terbuka | PWM 128 | 2 | 3 detik | 0,5 detik |
| 3 | Tangan terbuka | PWM 128 | 3 | 3 detik | 0,5 detik |
| 4 | Tangan terbuka | PWM 255 | 1 | 3 detik | 0,5 detik |
| 5 | Tangan terbuka | PWM 255 | 2 | 3 detik | 0,5 detik |
| 6 | Tangan terbuka | PWM 255 | 3 | 3 detik | 0,5 detik |
| 7 | Kepalan | PWM 128 | 1 | 3 detik | 0,5 detik |
| 8 | Kepalan | PWM 128 | 2 | 3 detik | 0,5 detik |
| 9 | Kepalan | PWM 128 | 3 | 3 detik | 0,5 detik |
| 10 | Kepalan | PWM 255 | 1 | 3 detik | 0,5 detik |
| 11 | Kepalan | PWM 255 | 2 | 3 detik | 0,5 detik |
| 12 | Kepalan | PWM 255 | 3 | 3 detik | 0,5 detik |
| 13 | Jempol ke atas | PWM 128 | 1 | 3 detik | 0,5 detik |
| 14 | Jempol ke atas | PWM 128 | 2 | 3 detik | 0,5 detik |
| 15 | Jempol ke atas | PWM 128 | 3 | 3 detik | 0,5 detik |
| 16 | Jempol ke atas | PWM 255 | 1 | 3 detik | 0,5 detik |
| 17 | Jempol ke atas | PWM 255 | 2 | 3 detik | 0,5 detik |
| 18 | Jempol ke atas | PWM 255 | 3 | 3 detik | 0,5 detik |
| 19 | Jempol ke bawah | PWM 128 | 1 | 3 detik | 0,5 detik |
| 20 | Jempol ke bawah | PWM 128 | 2 | 3 detik | 0,5 detik |
| 21 | Jempol ke bawah | PWM 128 | 3 | 3 detik | 0,5 detik |
| 22 | Jempol ke bawah | PWM 255 | 1 | 3 detik | 0,5 detik |
| 23 | Jempol ke bawah | PWM 255 | 2 | 3 detik | 0,5 detik |
| 24 | Jempol ke bawah | PWM 255 | 3 | 3 detik | 0,5 detik |
| 25 | Telunjuk ke atas | PWM 128 | 1 | 3 detik | 0,5 detik |
| 26 | Telunjuk ke atas | PWM 128 | 2 | 3 detik | 0,5 detik |
| 27 | Telunjuk ke atas | PWM 128 | 3 | 3 detik | 0,5 detik |
| 28 | Telunjuk ke atas | PWM 255 | 1 | 3 detik | 0,5 detik |
| 29 | Telunjuk ke atas | PWM 255 | 2 | 3 detik | 0,5 detik |
| 30 | Telunjuk ke atas | PWM 255 | 3 | 3 detik | 0,5 detik |
| 31 | Dua jari (V) | PWM 128 | 1 | 3 detik | 0,5 detik |
| 32 | Dua jari (V) | PWM 128 | 2 | 3 detik | 0,5 detik |
| 33 | Dua jari (V) | PWM 128 | 3 | 3 detik | 0,5 detik |
| 34 | Dua jari (V) | PWM 255 | 1 | 3 detik | 0,5 detik |
| 35 | Dua jari (V) | PWM 255 | 2 | 3 detik | 0,5 detik |
| 36 | Dua jari (V) | PWM 255 | 3 | 3 detik | 0,5 detik |
| 37 | Tanda OK | PWM 128 | 1 | 3 detik | 0,5 detik |
| 38 | Tanda OK | PWM 128 | 2 | 3 detik | 0,5 detik |
| 39 | Tanda OK | PWM 128 | 3 | 3 detik | 0,5 detik |
| 40 | Tanda OK | PWM 255 | 1 | 3 detik | 0,5 detik |
| 41 | Tanda OK | PWM 255 | 2 | 3 detik | 0,5 detik |
| 42 | Tanda OK | PWM 255 | 3 | 3 detik | 0,5 detik |
| 43 | Telapak menghadap kamera lalu turun | PWM 128 | 1 | 3 detik | 0,5 detik |
| 44 | Telapak menghadap kamera lalu turun | PWM 128 | 2 | 3 detik | 0,5 detik |
| 45 | Telapak menghadap kamera lalu turun | PWM 128 | 3 | 3 detik | 0,5 detik |
| 46 | Telapak menghadap kamera lalu turun | PWM 255 | 1 | 3 detik | 0,5 detik |
| 47 | Telapak menghadap kamera lalu turun | PWM 255 | 2 | 3 detik | 0,5 detik |
| 48 | Telapak menghadap kamera lalu turun | PWM 255 | 3 | 3 detik | 0,5 detik |

## Kriteria lulus

- [ ] Semua 48 kondisi dibacakan tanpa terlewat.
- [ ] Timing 3 detik tahan + 0,5 detik turun konsisten.
- [ ] gestur mudah dikenali partisipan.
- [ ] Tangan dominan tercatat.
- [ ] Tidak ada gestur yang tumpang tindih.
