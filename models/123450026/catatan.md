
# Catatan Eksperimen GRU — 123450026

**NIM:** 123450026
**Tim:** 1
**Jalur:** rnn (GRU Bidirectional)

---

## 1. Deskripsi Kasus

Pengenalan aktivitas manusia di depan meja menggunakan data sensor IMU
(akselerometer + giroskop) dari meja pintar DSWorkbench. Data berasal dari
sesi `sesi-20261116-142449` dengan 8 partisipan (P01–P08) dan 6 kelas aktivitas:
duduk diam, mengetik, menulis, berdiri, berjalan melintas, mengambil barang dari kotak.
Tiap kondisi berdurasi 10 detik × 2 ulangan × 6 aktivitas × 8 partisipan = 96 kondisi total.

---

## 2. Arsitektur Model

**Model: GRU Bidirectional 2-layer dengan Global Mean Pooling**

| Parameter       | Nilai                                |
|-----------------|--------------------------------------|
| Jenis           | GRU Bidirectional                    |
| Input           | [N, 100, 6] — 100 frame × 6 fitur   |
| Hidden size     | 64                                   |
| Jumlah layer    | 2                                    |
| Bidirectional   | True                                 |
| Pooling         | Global mean pooling semua frame      |
| Dropout         | 0.4                                  |
| Optimizer       | AdamW (lr=0.001, weight_decay=1e-3)  |
| Scheduler       | ReduceLROnPlateau (factor=0.5, pat=4)|
| Loss            | CrossEntropyLoss (class weighted)    |
| Gradient clip   | max_norm = 1.0                       |
| Batch size      | 16                                   |
| Epoch maks      | 50                                   |
| Early stopping  | patience = 10                        |

**Alasan GRU vs LSTM:**
GRU tidak memiliki cell state terpisah sehingga jumlah parameter lebih sedikit
(≈ 3/4 dari LSTM dengan hidden size sama). Dengan 72 sampel latih, model lebih
kecil artinya risiko overfitting lebih rendah. Chung et al. (2014) menunjukkan
GRU sering setara atau lebih baik dari LSTM pada dataset kecil.

**Alasan global mean pooling vs last-hidden:**
Sinyal IMU aktivitas 10 detik tersebar merata sepanjang waktu — tidak ada satu
frame penentu di akhir. Mean pooling meratakan kontribusi semua 100 frame sehingga
representasi lebih stabil terhadap variasi temporal antar individu.

---

## 3. Pencarian Hyperparameter (Ablation)

### Ablation 1: Fungsi Pooling

| Pooling              | Catatan                                      |
|----------------------|----------------------------------------------|
| Last hidden state    | Hanya memanfaatkan frame ke-100              |
| **Mean (dipilih)**   | Rata-rata seluruh 100 frame, lebih stabil    |

### Ablation 2: Dropout Rate

| Dropout   | Catatan                                            |
|-----------|----------------------------------------------------|
| 0.2       | Overfitting cepat pada 72 sampel — training loss turun ke ~0.1 tapi val stagnan |
| **0.4**   | Lebih stabil — dipilih                             |
| 0.5       | Konvergensi terlalu lambat                         |

### Ablation 3: Optimizer

| Optimizer        | Catatan                                            |
|------------------|----------------------------------------------------|
| Adam             | Weight decay manual kurang stabil                  |
| **AdamW**        | Weight decay bawaan lebih proper (Loshchilov & Hutter 2017) — dipilih |

---

## 4. Hasil Eksperimen (3 seed)

| seed | val_acc  | val_macro_f1 | durasi (s) | epoch berhenti |
|------|----------|--------------|------------|----------------|
| 1    | 0.166667 | 0.055556     | ~55        | 18             |
| 2    | 0.166667 | 0.060606     | ~55        | 18             |
| 3    | 0.166667 | 0.047619     | ~55        | 11             |
| **rata-rata** | **0.166667 ± 0.000** | **0.054594 ± 0.00655** | **~55** | — |

**data_hash:** `67c190e262b6dde004d840d262ddcdf9`

**Analisis:**
Performa setara tebakan acak (1/6 ≈ 16.67% akurasi, ~0.047 macro-F1 untuk
distribusi seragam). Penyebab utama:
1. Dataset sangat kecil: hanya 72 sampel latih (6 partisipan × 12 kondisi)
2. Variabilitas antar partisipan tinggi: sinyal IMU tiap orang berbeda signifikan
3. IMU raw 6-axis sulit membedakan aktivitas statis (mengetik vs menulis vs duduk)
4. Model terlalu kompleks relatif terhadap jumlah sampel

---

## 5. Kendala

1. Torch tidak terinstall bersama Python default — perlu install manual via pip.
2. Early stopping aktif di epoch 11–18 karena val_macro_f1 tidak membaik.
3. Semua seed menghasilkan akurasi identik (1/6), yang mengindikasikan model
   hanya memprediksi satu kelas dominan.

---

## 6. Rencana Sprint Berikutnya

1. Ekstraksi fitur statistik dari jendela geser (mean, std, energi, FFT 3-band)
   sebagai pengganti IMU raw — kemungkinan jauh lebih diskriminatif.
2. GRU 1-layer unidirectional hidden=32 sebagai arsitektur lebih ringan.
3. Augmentasi data: Gaussian jitter (σ=0.05) dan time scaling (±10%).
4. Leave-one-participant-out cross-validation (8-fold) untuk estimasi
   generalisasi yang lebih valid.
