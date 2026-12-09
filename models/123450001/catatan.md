# Catatan Model — Transformer Encoder (NIM: 123450001)

Nama: Rafi Diva Efangga | Jalur: `trf`

## Alasan optimizer

**AdamW** (lr 1e-3, weight decay 1e-3) + CosineAnnealingLR (ke 1e-5). AdamW memisahkan
weight decay dari update gradien adaptif sehingga regularisasi bobot Transformer lebih
konsisten dibanding Adam+L2. Ditolak: SGD (lambat & sensitif LR pada data kecil), Adam biasa.

## Arsitektur (Sprint 2 — Temporal Patch Embedding)

```
Input [N,100,6] -> Conv1d(6->64, kernel=5, stride=5) -> [N,20,64]
 -> prepend CLS -> Sinusoidal PE
 -> TransformerEncoder(2 layer, 4 head, FFN 128, dropout 0.1, pre-norm)
 -> CLS -> LayerNorm -> Dropout(0.1) -> Linear(64->6)
```

Normalisasi z-score per fitur dari data latih. Pre-norm untuk stabilitas tanpa warm-up.
Perubahan utama Sprint 2: mengganti proyeksi frame-wise (`100` token) menjadi **Temporal Patch
Embedding** (`patch_size=5` → `20` token berdurasi 0,5 s/token) agar matriks atensi lebih ringkas
(`21×21` vs `101×101`) dan tidak mudah overfit pada 72 sampel latih.

## Regularisasi

| Teknik | Nilai |
|---|---|
| Dropout | 0.1 (hasil grid Sprint 1) |
| Weight decay | 1e-3 |
| Gradient clipping | max_norm 1.0 |
| Class weight | otomatis dari frekuensi kelas |
| Early stopping | patience 10 (Macro-F1 val) |

## Pencarian hyperparameter (Sprint 1, data asli, validasi P01, seed 1)

Skrip: `models/123450001/experimen.py grid`; mentah di `results/123450001/experimen_grid.json`.
Basis: d_model 64, 2 layer, 4 head, wd 1e-3, `patch_size=1`.
Hasil grid memilih **lr 1e-3, dropout 0.1** (verifikasi 3 seed: F1 `0.340 ± 0.199` vs `0.178 ± 0.016`).

## Ablation (Sprint 1 & Sprint 2, data asli, validasi P01, 3 seed)

### 1. Ablation Sprint 2: Temporal Patch Embedding vs Frame-wise (`experimen_sprint2.json`)

| Varian | `val_acc` rata-rata ± SD | `val_macro_f1` (seed 1/2/3) | F1 rata-rata ± SD | Durasi 3 seed |
|---|---|---|---|---|
| `patch_size=1` (frame-wise, 100 token) | 0.361 ± 0.127 | 0.556 / 0.162 / 0.303 | 0.340 ± 0.199 | 38.8 s |
| **`patch_size=5` (20 token, 0,5 s)** | **0.500 ± 0.083** | 0.372 / 0.495 / 0.600 | **0.489 ± 0.114** | **14.6 s** |
| `patch_size=10` (10 token, 1,0 s) | 0.361 ± 0.127 | 0.245 / 0.204 / 0.423 | 0.291 ± 0.116 | 9.9 s |

**Kesimpulan:** *Temporal patch* ukuran 5 (0,5 s) menaikkan F1-makro dari `0.340` menjadi `0.489`,
menurunkan simpangan baku antar-seed hampir setengahnya, dan mempercepat pelatihan 2,6× dibanding *frame-wise*.

### 2. Ablation Sprint 2: Fitur Turunan IMU & Augmentasi (`experimen_sprint2.json`)

| Varian | `val_acc` rata-rata ± SD | `val_macro_f1` (seed 1/2/3) | F1 rata-rata ± SD |
|---|---|---|---|
| Dasar (`patch=1`, 6 fitur, tanpa aug) | 0.361 ± 0.127 | 0.556 / 0.162 / 0.303 | 0.340 ± 0.199 |
| + Fitur turunan 14 kanal (`\|a\|, \|g\|, diff`) | 0.278 ± 0.048 | 0.122 / 0.317 / 0.162 | 0.200 ± 0.103 |
| + Augmentasi jitter+scale (`std=0.05`) | 0.306 ± 0.173 | 0.411 / 0.144 / 0.051 | 0.202 ± 0.187 |
| + Augmentasi jitter+scale (`std=0.10`) | 0.278 ± 0.127 | 0.409 / 0.097 / 0.219 | 0.242 ± 0.157 |
| Gabungan `patch=5` + 14 fitur | 0.278 ± 0.048 | 0.244 / 0.127 / 0.262 | 0.211 ± 0.073 |
| Gabungan `patch=5` + 14 fitur + `aug=0.05` | 0.278 ± 0.048 | 0.289 / 0.122 / 0.206 | 0.206 ± 0.083 |

**Kesimpulan:** Penambahan fitur turunan (14 kanal) dan augmentasi jitter/scale justru menurunkan
F1-makro pada 72 sampel latih karena menambah dimensi/noise yang merusak perbedaan halus aktivitas statis.

### 3. Ablation Sprint 1: Komponen Encoder (`experimen_ablation.json`, basis `lr 3e-4, dropout 0.2`)

| Varian | `val_acc` rata-rata | `val_macro_f1` (seed 1/2/3) | F1 rata-rata ± SD |
|---|---|---|---|
| Penuh (CLS + PE + dropout 0.2) | 0.306 | 0.194 / 0.178 / 0.162 | 0.178 ± 0.016 |
| Tanpa positional encoding | 0.250 | 0.185 / 0.278 / 0.172 | 0.212 ± 0.058 |
| Mean pooling (tanpa CLS) | 0.167 | 0.167 / 0.148 / 0.089 | 0.135 ± 0.041 |
| Tanpa dropout | 0.222 | 0.132 / 0.167 / 0.141 | 0.147 ± 0.018 |

**Kesimpulan:** Token CLS dan dropout 0.2 konsisten meningkatkan F1-makro dibanding *mean pooling* dan tanpa dropout.

## Diagnostik Kelas Sulit (Validasi P01, 12 sampel, seed 3)

| Kelas | TP | FP | FN | F1 | Keterangan kebingungan |
|---|---:|---:|---:|---:|---|
| 0: duduk diam | 1 | 2 | 1 | 0.400 | 1 tertukar ke `berdiri` |
| 1: mengetik | 2 | 1 | 0 | 0.800 | Terdeteksi penuh; 1 `menulis` masuk ke sini |
| 2: menulis | 1 | 0 | 1 | 0.667 | 1 tertukar ke `mengetik` |
| 3: berdiri | 1 | 2 | 1 | 0.400 | 1 tertukar ke `duduk diam` |
| 4: berjalan melintas | 1 | 0 | 1 | 0.667 | 1 tertukar ke `berdiri` |
| 5: mengambil barang dari kotak | 1 | 0 | 1 | 0.667 | 1 tertukar ke `duduk diam` |

Kelas statis (`duduk diam` vs `berdiri`) dan kelas gerak tangan di meja (`menulis` vs `mengetik`)
menjadi sumber kesalahan utama karena sinyal IMU 6-axis di meja memiliki profil percepatan yang mirip.

## Hasil 3 seed konfigurasi akhir (Sprint 2, data asli `sesi-20261116-142449`)

`data_hash` `67c190e262b6dde004d840d262ddcdf9` (sama dengan MANIFEST tim). Validasi P01 (12 sampel). Tanpa `--final`.

| Seed | `val_acc` | `val_macro_f1` | Durasi (s) |
|---|---:|---:|---:|
| 1 | 0.416667 | 0.372222 | 4.6 |
| 2 | 0.500000 | 0.495238 | 5.7 |
| 3 | 0.583333 | 0.600000 | 5.0 |
| **Rata-rata ± SD** | **0.5000 ± 0.0833** | **0.4892 ± 0.1140** | **~5.1** |

Efisiensi model (CPU laptop): **69.510 parameter**, ukuran bobot PyTorch `332,1 KB`, latensi inferensi
`1,09 ms` (batch=1) / `2,19 ms` (batch=12). (Ekspor ONNX tidak dijalankan karena paket `onnx` belum terpasang.)
