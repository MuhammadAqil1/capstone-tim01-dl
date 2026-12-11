# Catatan Model — CNN 1D Multi-Scale Dilated Residual (NIM: 122450102)

Nama: Daris Samudra | Jalur: `cnn` | Sprint: 2 (2026-12-11)

---

## Alasan Optimizer

**AdamW** (`lr=1e-3`, `weight_decay=5e-3`) + **CosineAnnealingLR** (`eta_min=1e-5`, `T_max=50`). AdamW memisahkan *weight decay* dari pembaruan adaptif gradien sehingga regularisasi L2 pada filter konvolusi bekerja konsisten pada dataset kecil (72 sampel latih), sedangkan jadwal kosinus menurunkan learning rate secara halus tanpa menunggu plateau yang bising pada validasi 12 sampel. Ditolak: Adam + ReduceLROnPlateau (Sprint 1: varians antar-seed lebih tinggi `±0.113`).

---

## Arsitektur (Sprint 2 — Penyempurnaan dari Temuan Sprint 1)

```
Input [N, 100, 6]  →  permute  →  [N, 6, 100]
│
├─ Multi-Scale Dilated Stem (paralel):
│   ├─ Conv1d(6→24, k=3, pad=1)              # pola mikro 0,3 s (ketukan mengetik)
│   ├─ Conv1d(6→24, k=5, pad=2)              # pola menengah 0,5 s
│   └─ Conv1d(6→24, k=5, pad=4, dilation=2)  # medan reseptif efektif 0,9 s
│   → Concat(72) → BatchNorm1d(72) → GELU → MaxPool1d(2) → Dropout(0.20)  # [N, 72, 50]
│
├─ Residual Dilated Block:
│   ├─ Conv1d(72→64, k=3, pad=1) → BN → GELU → Dropout(0.20)
│   └─ Conv1d(64→64, k=3, pad=2, dilation=2) → BN + SkipConv1x1(72→64) → GELU
│
└─ Global Pooling Head:
    Concat([GAP, GMP]) [N, 128] → Dropout(0.20) → Linear(128→6)
```

**Perubahan utama dari Sprint 1:**
1. Mengganti `Flatten(64×25=1600) → Linear(1600→128)` (`213.094` parameter) dengan **Global Average + Max Pooling (`GAP+GMP`)**, memangkas total parameter **6,3×** menjadi **`34.030` parameter** untuk menekan overfitting pada 72 sampel latih.
2. Menambahkan *multi-scale dilated stem* dan *residual dilated block* untuk menangkap pola getaran cepat (0,3 s) sekaligus dinamika gerak makro (~1,5 s).

---

## Regularisasi

| Teknik | Nilai | Peran |
|---|---|---|
| Dropout seragam | `0.20` (stem, residual, head) | Regularisasi ringan agar fitur halus tidak hilang (Sprint 1 FC `0.50` terlalu agresif setelah pooling ringkas) |
| Weight decay | `5e-3` (AdamW) | Menahan skala bobot tanpa memperbanyak parameter bebas |
| Gradient clipping | `max_norm = 1.0` | Stabilisasi gradien dengan *class weight* |
| Class weight | Inverse-frequency otomatis | Menjaga proporsi perhatian ke seluruh 6 kelas |
| Early stopping | `patience = 12` (Macro-F1 val) | Menghentikan latih saat validasi mulai turun |

---

## Ablation Sprint 2 (`results/122450102/experimen_sprint2.json`)

Semua eksperimen dijalankan dengan `models/122450102/sprint2_experimen.py` pada data asli Sprint 1 `sesi-20261116-142449` (tanpa pengambilan data ulang).

### 1. Ablation 1 (Utama): Sebelum vs Sesudah Koreksi Label (+2) pada Data IMU

Menguji apakah pergeseran isyarat `+2 kondisi` (temuan kamera web pada kunci Sprint 1) berlaku juga pada sinyal IMU yang dipotong dengan `t_mulai_host`/`t_selesai_host`.

| Varian | Seed | `n_train / n_val` | `val_acc` | `val_macro_f1` | Epoch terbaik |
|---|---|---|---|---|---|
| `A0`: Label apa adanya (`shift=0`) — 1 seed | 1 | 72 / 12 | 0.2500 | **0.2278** | 11 |
| `A1`: Koreksi label `k → kondisi k+2` — 1 seed | 1 | 60 / 10 | 0.2000 | 0.0606 | 4 |
| `A0-3seed`: Label apa adanya (`shift=0`) | 1, 2, 3 | 72 / 12 | **0.3611 ± 0.0962** | **0.3161 ± 0.0780** | 11, 21, 20 |
| `A1-3seed`: Koreksi label `+2` | 1, 2, 3 | 60 / 10 | 0.2333 ± 0.0577 | 0.1165 ± 0.0487 | 4, 7, 9 |

**Kesimpulan:** Pergeseran label `+2` justru menjatuhkan F1-makro IMU dari `0.3161` menjadi `0.1165` (di bawah acak `0.1667`), membuktikan bahwa pada jalur IMU `label.csv` sudah selaras dengan jendela waktu sensor sehingga tidak boleh digeser `+2`. (Sakelar protokol `data.muat(koreksi=True)` yang menyaring 3 kondisi `0`-IMU `#13, #18, #29` menjadi `69/12/12` juga diuji 3 seed dan menghasilkan F1 `0.3037` `[0.3889, 0.3556, 0.1667]` vs `0.3161` tanpa filter.)

### 2. Ablation 2 (Khusus Jalur CNN — C0 vs C1): Masukan DL Tanpa vs Dengan Augmentasi Ringan

Memantau epoch terbaik, `val_macro_f1`, serta **F1 per kelas** khususnya `berdiri`, `mengetik`, dan `berjalan melintas` pada 3 seed.

| Varian | `val_acc` rata ± SD | `val_macro_f1` rata ± SD | Epoch terbaik | F1 `duduk diam` | F1 `mengetik` | F1 `berdiri` | F1 `berjalan` |
|---|---|---|---|---:|---:|---:|---:|
| **`C0`: Tanpa augmentasi (akhir)** | **0.3611 ± 0.0962** | **0.3161 ± 0.0780** | 11, 21, 20 | **0.3889** | 0.3571 | 0.0952 | **0.5000** |
| `C1a`: Time-shift `≤ 8` frame (≤8%) | 0.3333 ± 0.0833 | 0.2611 ± 0.1148 | 24, 5, 10 | 0.2222 | **0.6111** | **0.1333** | 0.3000 |
| `C1b`: Jitter Gaussian (`std=0.02`) | 0.3056 ± 0.0481 | 0.2675 ± 0.0190 | 11, 19, 16 | 0.0000 | 0.5556 | **0.1333** | 0.3606 |
| `C1c`: Random scaling (`std=0.05`) | 0.2222 ± 0.0481 | 0.1665 ± 0.0207 | 11, 5, 8 | 0.0000 | 0.1766 | **0.1333** | 0.3333 |
| `C1d`: Gabungan (`shift+noise+scale`) | 0.2222 ± 0.0481 | 0.1688 ± 0.0254 | 11, 14, 14 | 0.0000 | 0.2619 | 0.0952 | 0.1333 |

**Kesimpulan:** Augmentasi time-shift (`0.6111`) dan jitter (`0.5556`) menaikkan F1 kelas `mengetik` serta sedikit membantu `berdiri` (`0.1333`), tetapi merusak F1 kelas `duduk diam` (`0.0000–0.2222`) dan `berjalan melintas` sehingga F1-makro global turun; konfigurasi tanpa augmentasi (`C0`) dipertahankan.

### 3. Ablation 3: Penyempurnaan Arsitektur & Regularisasi CNN

| Varian | Parameter | `val_acc` rata ± SD | `val_macro_f1` (seed 1/2/3) | F1 rata ± SD |
|---|---:|---|---|---|
| `S1`: CNN Sprint 1 (`Flatten`, `drop=0.3/0.5`, Adam) | 213.094 | 0.3056 ± 0.1273 | 0.1667 / 0.2828 / 0.3921 | 0.2805 ± 0.1127 |
| `R0`: `DilatedMS` tanpa regularisasi (`drop=0, wd=0`) | 34.030 | 0.2500 ± 0.0000 | 0.2315 / 0.1778 / 0.2315 | 0.2136 ± 0.0310 |
| `R1`: `DilatedMS` (`drop=0.20, wd=5e-4`) | 34.030 | 0.3333 ± 0.0833 | 0.2148 / 0.3444 / 0.3532 | 0.3041 ± 0.0775 |
| **`R2`: `DilatedMS` akhir (`drop=0.20, wd=5e-3`)** | **34.030** | **0.3611 ± 0.0962** | 0.2278 / 0.3452 / 0.3754 | **0.3161 ± 0.0780** |

**Kesimpulan:** Penggantian `Flatten` menjadi `GAP+GMP` pada `DilatedMS` dengan regularisasi `dropout=0.20` dan `weight_decay=5e-3` menaikkan F1-makro dari `0.2805` ke `0.3161`, menekan simpangan baku antar-seed 31%, dan memangkas parameter 6,3×.

### 4. Diagnostik Kelas Sulit (`duduk diam / mengetik / menulis` & Matriks Kebingungan)

Matriks kebingungan akumulasi 3 seed konfigurasi akhir (`R2`) pada validasi `P01` (`3 × 12 = 36` prediksi; baris = label asli, kolom = prediksi):

| Asli \ Prediksi | duduk diam | mengetik | menulis | berdiri | berjalan | mengambil | F1 rata-rata |
|---|---:|---:|---:|---:|---:|---:|---:|
| `duduk diam` | **2** | 1 | 0 | 1 | 2 | 0 | 0.3889 |
| `mengetik` | 0 | **3** | 0 | 1 | 1 | 1 | 0.3571 |
| `menulis` | 0 | 1 | **1** | 1 | 2 | 1 | 0.2222 |
| `berdiri` | 0 | 1 | 0 | **1** | 3 | 1 | 0.0952 |
| `berjalan melintas` | 0 | 0 | 1 | 0 | **4** | 1 | 0.5000 |
| `mengambil barang` | 1 | 1 | 0 | 1 | 1 | **2** | 0.3333 |

Uji diagnostik khusus 3 kelas tangan meja (`only_classes=[0,1,2]`, 36 latih / 6 validasi, peluang acak 3 kelas = `0.333`):

| Varian Diagnostik | `val_acc` rata ± SD | `val_macro_f1` (seed 1/2/3) | F1 rata ± SD | F1 `duduk diam` / `mengetik` / `menulis` |
|---|---|---|---|---|
| `D0`: 3 kelas tangan tanpa aug | **0.6667 ± 0.1667** | 0.8222 / 0.4127 / 0.6667 | **0.6339 ± 0.2067** | 0.7778 / 0.6794 / 0.4445 |
| `D1`: 3 kelas tangan + `shift<=8` | 0.5000 ± 0.1667 | 0.4127 / 0.1905 / 0.6556 | 0.4196 ± 0.2326 | 0.4445 / 0.4571 / 0.3571 |

**Kesimpulan diagnostik:** Pada ruang 3 kelas tangan saja, CNN membedakan `duduk diam` dan `mengetik` dengan F1 `0.68–0.78` (`macro-F1 = 0.6339`), sedangkan pada 6 kelas penuh `berdiri` paling sering tertukar ke `berjalan melintas` (3/6 prediksi) karena kemiripan profil akselerasi vertikal tanpa konteks visual/pose.

---

## Hasil 3 Seed Konfigurasi Akhir (Sprint 2)

`data_hash`: **`67c190e262b6dde004d840d262ddcdf9`** (sama dengan `data/MANIFEST.json`). Validasi `P01` (12 sampel). Tanpa `--final`.

| Seed | `val_acc` | `val_macro_f1` | Epoch terbaik | Durasi (s) |
|---|---:|---:|---:|---:|
| 1 | 0.250000 | 0.227778 | 11 | 5.2 |
| 2 | 0.416667 | 0.345238 | 21 | 6.5 |
| 3 | 0.416667 | **0.375397** | 20 | 6.4 |
| **Rata-rata ± SD** | **0.3611 ± 0.0962** | **0.3161 ± 0.0780** | — | **~6.0** |

**Efisiensi & koordinasi B-min (CPU laptop):**
- **Parameter:** `34.030` | **State dict:** `143,14 KB` | **Ekspor TorchScript (`results/122450102/model_cnn_s2.pt`):** `166,98 KB` (`selisih_maks_eager_vs_ts = 0.0`, paket `onnx` belum terpasang di lingkungan).
- **Latensi inferensi CPU:** Eager `0,602 ms` (batch=1) / `3,015 ms` (batch=12); TorchScript `1,451 ms` (batch=1) / `12,391 ms` (batch=12). Contoh inferensi siap pakai tersedia di `results/122450102/contoh_inferensi.json` via `data.contoh_inferensi()`.
- **Batas data Sprint 1 apa adanya:** dataset latih hanya 72 sampel (`P03–P08`) dengan 3 kondisi kosong `0`-IMU pada blok latih (`#13, #18, #29`) akibat putus Wi-Fi ESP32, serta validasi hanya 1 partisipan (`P01`, 12 sampel) dan tanpa data pose kamera 100 ms; hal ini membatasi F1 maksimal lintas-partisipan tanpa pengambilan data ulang.
