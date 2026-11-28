
# Eksperimen RNN — Muhammad Aqil Ramadhan

**NIM:** 123450066

## 1. Deskripsi Kasus

Pengenalan aktivitas manusia di depan meja menggunakan data sensor IMU
(akselerometer + giroskop) dari meja pintar DSWorkbench. Data berasal dari
sesi `sesi-20261116-142449` (Eksperimen · tim 1) dengan 8 partisipan dan
6 kelas aktivitas. Tiap kondisi berdurasi 10 detik dengan 2 ulangan per
aktivitas per partisipan → total 96 kondisi.

## 2. Partisipan

Delapan partisipan: P01, P02, P03, P04, P05, P06, P07, P08.

Urutan blok eksperimen: P03 → P06 → P05 → P04 → P08 → P02 → P07 → P01.

Split per partisipan (seed 2026):
- Latih: P03, P04, P05, P06, P07, P08 (72 sampel)
- Validasi: P01 (12 sampel)
- Uji: P02 (12 sampel)

## 3. Kelas Aktivitas

Enam aktivitas ditampilkan melalui isyarat pada layar selama 10 detik:

1. Duduk diam
2. Mengetik
3. Menulis
4. Berdiri
5. Berjalan melintas
6. Mengambil barang dari kotak

Tiap kelas memiliki 2 sampel per partisipan → 12 sampel latih per kelas
(seimbang sempurna).

## 4. Praproses Data

- Sensor: IMU 6-axis (ax, ay, az, gx, gy, gz)
- Sampling asli: ~380 Hz
- Resample ke 10 fps × 10 detik = 100 frame per kondisi
- Bentuk masukan model: [N, 100, 6]
- Normalisasi z-score per fitur (mean & std dari data latih)
- Baris rusak (log ESP32 tercampur) di-skip saat parsing

## 5. Arsitektur Model

Model utama: **LSTM Bidirectional 2-layer**

| Parameter       | Nilai            |
|-----------------|------------------|
| Hidden size     | 64               |
| Jumlah layer    | 2                |
| Bidirectional   | True             |
| Dropout         | 0.3              |
| Optimizer       | Adam             |
| Learning rate   | 0.001            |
| Weight decay    | 1e-4             |
| Loss            | CrossEntropyLoss (class weighted) |
| Gradient clip   | max_norm = 1.0   |
| Batch size      | 16               |
| Epoch maks      | 40               |
| Early stopping  | patience = 8     |

## 6. Hasil Eksperimen

### Konfigurasi utama (LSTM Bidirectional)

| seed | val_acc  | val_macro_f1 | durasi (s) |
|------|----------|--------------|------------|
| 1    | 0.166667 | 0.055556     | 6.7        |
| 2    | 0.166667 | 0.051282     | ~7         |
| 3    | 0.166667 | 0.083333     | ~7         |
| **rata-rata** | **0.166667** | **0.0634 ± 0.0163** | **~7** |

### Baseline (MLP, seed 2026)

| val_acc  | val_macro_f1 |
|----------|--------------|
| 0.166667 | 0.047619     |

### Analisis

Performa model saat ini setara dengan tebakan acak (1/6 ≈ 16.67%).
Hal ini kemungkinan disebabkan oleh:

1. **Dataset sangat kecil**: hanya 72 sampel latih, 12 validasi
2. **Variabilitas antar partisipan tinggi**: sinyal IMU tiap orang berbeda
   signifikan, model sulit generalisasi ke partisipan baru (P01)
3. **Fitur IMU mentah kurang diskriminatif**: mean per kelas hampir identik
   (terutama kelas mengetik, menulis, berjalan yang serupa)
4. **Model terlalu kompleks** untuk data sebanyak ini (LSTM 2-layer bidirectional
   dengan hidden=64 memiliki >100K parameter vs 72 sampel)

## 7. Pekerjaan Selanjutnya

1. Ekstraksi fitur statistik (mean, std, FFT) dari jendela waktu
2. Eksplorasi model lebih sederhana (1-layer, unidirectional, hidden lebih kecil)
3. Augmentasi data (jitter, scaling, time warping)
4. Pertimbangkan menggunakan data pose dari webcam (rekaman web 2 s)
5. Cross-validation leave-one-participant-out untuk evaluasi lebih robust
