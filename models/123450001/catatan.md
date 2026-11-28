# Catatan Model — Transformer Encoder (NIM: 123450001)

Nama: Rafi Diva Efangga | Jalur: `trf`

## Alasan optimizer

**AdamW** (lr 1e-3, weight decay 1e-3) + CosineAnnealingLR (ke 1e-5). AdamW memisahkan
weight decay dari update gradien adaptif sehingga regularisasi bobot Transformer lebih
konsisten dibanding Adam+L2. Ditolak: SGD (lambat & sensitif LR pada data kecil), Adam biasa.

## Arsitektur

```
Input [N,100,6] -> Linear(6->64) -> prepend CLS -> Sinusoidal PE
 -> TransformerEncoder(2 layer, 4 head, FFN 128, dropout 0.1, pre-norm)
 -> CLS -> LayerNorm -> Dropout -> Linear(64->6)
```

Normalisasi z-score per fitur dari data latih. Pre-norm untuk stabilitas tanpa warm-up.

## Regularisasi

| Teknik | Nilai |
|---|---|
| Dropout | 0.1 (hasil grid) |
| Weight decay | 1e-3 |
| Gradient clipping | max_norm 1.0 |
| Class weight | otomatis dari frekuensi kelas |
| Early stopping | patience 10 (Macro-F1 val) |

## Pencarian hyperparameter (data asli, validasi P01, seed 1)

Skrip: `models/123450001/experimen.py grid`; mentah di `results/123450001/experimen_grid.json`.
Basis: d_model 64, 2 layer, 4 head, wd 1e-3.

| Konfigurasi | val_acc | val_macro_f1 |
|---|---|---|
| lr 1e-4, dropout 0.1 / 0.2 / 0.3 | 0.250 / 0.250 / 0.250 | 0.132 / 0.125 / 0.132 |
| lr 3e-4, dropout 0.1 / 0.2 / 0.3 | 0.250 / 0.333 / 0.167 | 0.132 / 0.194 / 0.120 |
| **lr 1e-3, dropout 0.1** | **0.500** | **0.556** |
| lr 1e-3, dropout 0.2 / 0.3 | 0.167 / 0.167 | 0.100 / 0.095 |
| d_model 32 (FFN 64) | 0.167 | 0.048 |
| d_model 128 (FFN 256) | 0.250 | 0.244 |
| 1 layer / 3 layer | 0.167 / 0.083 | 0.074 / 0.083 |
| 2 head | 0.250 | 0.122 |
| weight decay 1e-2 | 0.333 | 0.194 |

Karena grid hanya 1 seed dan validasi cuma 12 sampel, dua kandidat teratas diverifikasi 3 seed
(`experimen_verifikasi.json`):

| Kandidat | F1 seed 1/2/3 | F1 rata-rata ± SD | acc rata-rata |
|---|---|---|---|
| A: lr 1e-3, dropout 0.1 | 0.556 / 0.162 / 0.303 | **0.340 ± 0.199** | 0.361 |
| B: A + d_model 128 | 0.048 / 0.194 / 0.389 | 0.210 ± 0.171 | 0.250 |
| Lama: lr 3e-4, dropout 0.2 | 0.194 / 0.178 / 0.162 | 0.178 ± 0.016 | 0.306 |

Konfigurasi akhir = **A**. Peringatan: dipilih berdasarkan validasi 12 sampel dan SD antar seed
besar (0.199), jadi keunggulan atas konfigurasi lama belum pasti.

## Ablation (data asli, 3 seed, validasi P01)

Dijalankan dengan konfigurasi sebelum grid (lr 3e-4, dropout 0.2), `experimen_ablation.json`.

| Varian | val_acc rata-rata | val_macro_f1 (seed 1/2/3) | F1 rata-rata ± SD |
|---|---|---|---|
| Penuh (CLS + PE + dropout 0.2) | 0.306 | 0.194 / 0.178 / 0.162 | 0.178 ± 0.016 |
| Tanpa positional encoding | 0.250 | 0.185 / 0.278 / 0.172 | 0.212 ± 0.058 |
| Mean pooling (tanpa CLS) | 0.167 | 0.167 / 0.148 / 0.089 | 0.135 ± 0.041 |
| Tanpa dropout | 0.222 | 0.132 / 0.167 / 0.141 | 0.147 ± 0.018 |

Temuan: CLS lebih baik dari mean pooling dan dropout membantu (keduanya konsisten di 3 seed).
Tanpa positional encoding justru sedikit lebih tinggi pada F1 (0.212 vs 0.178) tetapi selisihnya
di dalam SD, jadi tidak ada bukti PE membantu pada data ini; kemungkinan sinyal IMU 100 frame ini
lebih ditentukan statistik global (rata-rata/varians) daripada urutan waktu.

## Hasil 3 seed konfigurasi akhir (data asli sesi-20261116-142449)

`data_hash` 67c190e262b6dde004d840d262ddcdf9 (sama dengan tim). Validasi P01 (12 sampel).

| Seed | val_acc | val_macro_f1 | Durasi (s) |
|---|---|---|---|
| 1 | 0.500000 | 0.555556 | 15.8 |
| 2 | 0.250000 | 0.162393 | 6.8 |
| 3 | 0.333333 | 0.302778 | 12.4 |
| **Rata-rata ± SD** | **0.3611 ± 0.1273** | **0.3402 ± 0.1993** | **~11.7** |

Acak 6 kelas = 0.1667. Hasil di atas acak namun sangat bervariasi antar seed.
Ukuran ONNX dan latensi inferensi belum diukur. Perangkat: CPU laptop.
