# Catatan Model RNN (`Patch-BiLSTM`) — Muhammad Aqil Ramadhan (`123450066`)

**Jalur:** `rnn` (Recurrent Neural Network)  
**Sprint:** 1 → 2 (`sesi-20261116-142449`, `data_hash = 67c190e262b6dde004d840d262ddcdf9`)

---

## 1. Alasan Optimizer

**Dipilih:** `AdamW` (`lr = 1e-3`, `weight_decay = 1e-3`) + penjadwal `CosineAnnealingLR` (turun ke `1e-5` selama 60 epoch), *gradient clipping* (`max_norm = 1.0`), dan `CrossEntropyLoss` berbobot kelas (*inverse-frequency*).

- **Alasan:** `AdamW` memisahkan *weight decay* dari pembaruan gradien adaptif sehingga regularisasi parameter `Conv1d` dan gerbang LSTM tetap konsisten tanpa mengganggu skala gradien antar-layer. *Cosine annealing* membantu konvergensi halus pada dataset kecil (`72` sampel latih).
- **Alternatif ditolak:** `SGD` (lambat konvergen dan sensitif terhadap laju belajar pada sekuens IMU) dan `Adam` standar dengan *weight decay* rendah `1e-4` (Sprint 1: cepat jenuh di `Macro-F1 ~0.06`).

---

## 2. Arsitektur Sprint 2 (`ModelPatchRNN`)

```text
Input [N, 100, 6]
  -> tambah magnitudo ||a||, ||g|| + turunan pertama dx/dt -> [N, 100, 14]
  -> normalisasi Z-score (mean & std hanya dari data latih)
  -> Patch Stem: Conv1d(14 -> 32, kernel=4, stride=4) + GELU + Dropout(0.2) -> [N, 25, 32]
  -> BiLSTM 2 layer (hidden=32, bidirectional=True, dropout=0.2) -> [N, 25, 64]
  -> LayerNorm(64)
  -> Global Mean + Max Pooling -> [N, 128]
  -> Dropout(0.2) -> Linear(128 -> 6)
```

- **Total parameter:** `44.710` (`181,28 KB` *state dict*, turun `3,07×` dari `137.222` di Sprint 1)
- **Latensi inferensi CPU (`batch=1`):** `1,097 ms/sampel`

---

## 3. Regularisasi

| Teknik | Nilai | Tujuan |
|---|---|---|
| Pengurangan kapasitas | `hidden_size = 32`, `patch = 4` | Menekan rasio parameter vs `72` sampel latih |
| *Dropout* | `0.2` (stem, antar-layer LSTM, head) | Mencegah ketergantungan pada fitur noise |
| *Weight decay* (`AdamW`) | `1e-3` | Mengendalikan besar bobot gerbang rekursif & proyeksi |
| *Gradient clipping* | `max_norm = 1.0` | Menstabilkan gradien BPTT |
| *Early stopping* | `patience = 15` (memantau `val_macro_f1`) | Menghentikan pelatihan sebelum *overfitting* |

---

## 4. Pencarian Hyperparameter (3 Seed, Validasi `P01`)

| Konfigurasi Uji (`use_deriv_feat=False`, `patch` / `h` / `drop` / `lr`) | `val_acc` (rata-rata ± SD) | `val_macro_f1` (rata-rata ± SD) |
|---|---|---|
| `h=32, L1, patch=1, BiGRU, meanmax` | `0.250 ± 0.083` | `0.191 ± 0.085` |
| `h=32, L2, patch=5, BiLSTM, drop=0.1, lr=1e-3` | `0.333 ± 0.000` | `0.300 ± 0.028` |
| `h=32, L2, patch=5, BiLSTM, drop=0.2, lr=1e-3` | `0.333 ± 0.083` | `0.290 ± 0.056` |
| `h=32, L2, patch=5, BiLSTM, drop=0.3, lr=1e-3` | `0.250 ± 0.000` | `0.197 ± 0.037` |
| `h=32, L2, patch=10, BiLSTM, drop=0.2, lr=1e-3` | `0.278 ± 0.048` | `0.194 ± 0.073` |
| `h=32, L2, patch=5, BiLSTM, drop=0.2, lr=5e-4` | `0.250 ± 0.000` | `0.171 ± 0.034` |
| `h=32, L2, patch=5, BiLSTM, drop=0.2, lr=2e-3` | `0.306 ± 0.048` | `0.290 ± 0.042` |
| **`h=32, L2, patch=4, BiLSTM, drop=0.2, lr=1e-3` (`A0`)** | **`0.389 ± 0.048`** | **`0.333 ± 0.087`** |
| **`h=32, L2, patch=4, BiLSTM, 14 kanal (`S2-final`)`** | **`0.417 ± 0.083`** | **`0.359 ± 0.106`** |

---

## 5. Eksperimen Ablation (`models/123450066/sprint2_experimen.py`, 3 Seed)

Seluruh angka mentah tersimpan di `results/123450066/experimen_sprint2.json`.

| Kelompok | Varian | Params | `val_acc` (mean ± SD) | `val_macro_f1` (mean ± SD) | Durasi/run (s) |
|---|---|---:|---|---|---:|
| Evolusi | `S1-ref`: BiLSTM `h=64`, 6 kanal, `patch=1`, `pool=last`, `drop=0.3` | 137.222 | `0.2778 ± 0.0481` | `0.2278 ± 0.0585` | 7.89 |
| **Akhir** | **`S2-final`: Patch-4 + BiLSTM L2 `h=32` + 14 kanal + `meanmax` + `drop=0.2`** | **44.710** | **`0.4167 ± 0.0833`** | **`0.3593 ± 0.1063`** | **3.92** |
| Arsitektur | `A0`: 6 kanal dasar saja (tanpa magnitudo & turunan) | 43.686 | `0.3889 ± 0.0481` | `0.3333 ± 0.0868` | 6.19 |
| Arsitektur | `A1`: Tanpa patch (`patch=1`) + BiLSTM `h=32` + 14 kanal | 38.278 | `0.2778 ± 0.0481` | `0.1866 ± 0.0547` | 12.51 |
| Arsitektur | `A2`: `patch=5` (20 token) + BiLSTM `h=32` + 14 kanal | 45.158 | `0.2778 ± 0.1273` | `0.2015 ± 0.0769` | 22.45 |
| Arsitektur | `A3`: `BiGRU` L2 `h=32` (`patch=4`, 14 kanal) | 34.214 | `0.3056 ± 0.0481` | `0.2854 ± 0.0376` | 22.53 |
| Arsitektur | `A4`: BiLSTM **1-layer** (`patch=4`, 14 kanal) | 19.622 | `0.3056 ± 0.1735` | `0.2741 ± 0.1326` | 3.28 |
| Arsitektur | `A5`: LSTM **Unidirectional** (`patch=4`, 14 kanal) | 19.174 | `0.3333 ± 0.0000` | `0.2854 ± 0.0211` | 4.19 |
| Arsitektur | `A6`: `pool=last` (ganti `meanmax`, `patch=4`, 14 kanal) | 44.326 | `0.3056 ± 0.0962` | `0.2529 ± 0.1070` | 3.41 |
| Reg & Aug | `R0`: Tanpa dropout (`dropout=0.0`) | 44.710 | `0.3889 ± 0.0481` | `0.3733 ± 0.0422` | 3.89 |
| Reg & Aug | `C1`: Augmentasi jitter + scaling (`aug_std=0.05`) | 44.710 | `0.4167 ± 0.0833` | `0.3746 ± 0.0766` | 4.25 |
| Protokol | `K1`: Sakelar `geser_label=2` (`60` latih / `10` val) | 44.710 | `0.3333 ± 0.0577` | `0.1840 ± 0.0301` | 2.66 |
| Protokol | `K2`: Sakelar `koreksi=True` (buang 3 kondisi `0`-IMU → `69/12`) | 44.710 | `0.3889 ± 0.1273` | `0.3569 ± 0.1267` | 3.69 |

### Ringkasan Temuan & Kesimpulan 1 Kalimat per Ablation
1. **Ablation 1 — Koreksi geser label `+2` vs baku (`K1` vs `S2-final`):** Pergeseran label `+2` (`K1`) menjatuhkan `val_macro_f1` dari `0.3593 ± 0.1063` ke `0.1840 ± 0.0301`, membuktikan jendela waktu `imu.csv` sudah selaras dengan `label.csv` tanpa keterlambatan `+2` kondisi seperti kamera web.
2. **Ablation 2 — Fitur gerak (`dx/dt` & magnitudo, `A0` vs `S2-final`):** Penambahan magnitudo dan turunan pertama gerak (`14` kanal) menaikkan `val_macro_f1` dari `0.3333 ± 0.0868` ke `0.3593 ± 0.1063` dan mengaktifkan pemisahan kelas statis (`menulis` naik dari `0.0000` ke `0.3889`).
3. **Ablation 3 — Kompresi temporal & urutan klip (`A1, A2, A6` vs `S2-final`):** Urutan *frame* `t = 0..99` dipertahankan sekuensial tanpa pengacakan internal; memadatkan 100 *frame* ke *patch* `0,4 s` (`patch=4`, 25 langkah) dan mengganti `pool=last` menjadi `meanmax` meningkatkan `val_macro_f1` secara konsisten (`0.1866` tanpa patch / `0.2529` `pool=last` → `0.3593`).
4. **Ablation 4 — Kapasitas & arsitektur RNN (`A3, A4, A5` vs `S2-final`):** `BiLSTM` 2-layer `hidden=32` (`0.3593`) mengungguli `BiGRU` (`0.2854`), 1-layer (`0.2741`), dan *Unidirectional* (`0.2854`).
5. **Ablation 5 — Augmentasi & sakelar filter `0`-IMU (`C1, K2`):** Augmentasi ringan jitter+scale (`C1`, `0.3746 ± 0.0766`) lebih stabil pada 14 kanal dan menjadi kandidat kuat Sprint 3 setelah diuji LOPO, sedangkan penyaringan 3 kondisi `0`-IMU (`K2`, `0.3569 ± 0.1267`) sebanding dengan data baku.
6. **Diagnostik kelas sulit (`P01`):** F1 per kelas pada konfigurasi akhir `S2-final` adalah `mengetik = 0.5556`, `berjalan melintas = 0.4111`, `duduk diam = 0.3889`, `menulis = 0.3889`, `mengambil barang dari kotak = 0.2778`, dan `berdiri = 0.1333` (sering tertukar ke `berjalan melintas` pada 3/6 prediksi across 3 seed).

---

## 6. Hasil 3 Seed Resmi Konfigurasi Akhir (`models/123450066/run.py`)

`data_hash = 67c190e262b6dde004d840d262ddcdf9`, `n_val = 12` (`P01`), `n_test = 0` (`--final` belum dijalankan).

| Konfigurasi | seed | `val_acc` | `val_macro_f1` | durasi CLI (s) |
|---|---:|---:|---:|---:|
| Patch-BiLSTM 14 kanal (Sprint 2) | 1 | 0.416667 | 0.344444 | 16.0 |
| Patch-BiLSTM 14 kanal (Sprint 2) | 2 | 0.500000 | 0.472222 | 7.9 |
| Patch-BiLSTM 14 kanal (Sprint 2) | 3 | 0.333333 | 0.261111 | 7.3 |
| **Rata-rata ± SD (Sprint 2)** | **1–3** | **0.4167 ± 0.0833** | **0.3593 ± 0.1063** | **10.4 (CLI) / 3.92 (`experimen`)** |
| BiLSTM 2-layer `h=64` (Sprint 1 lama) | 1–3 | `0.1667 ± 0.0000` | `0.0634 ± 0.0163` | ~6.8 |
| Baseline Starter (MLP) | 2026 | `0.166667` | `0.047619` | 2.0 |
