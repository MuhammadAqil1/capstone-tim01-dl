# Catatan Eksperimen Transfer Learning (TL) — 123450026

**NIM:** 123450026 (Zahra Putri Salsabilla)  
**Peran:** Analis Utama & Jalur TL  
**Tim:** 1  
**Jalur:** `tl` (MobileNetV2 pralatih ImageNet)

---

## 1. Deskripsi Kasus & Batas Data (Sprint 2)

Sprint 2 memakai data Sprint 1 (`sesi-20261116-142449`) **apa adanya** tanpa pengambilan data ulang:
- 8 partisipan (`P01`–`P08`) × 12 kondisi = 96 kondisi IMU 6-axis `[N, 100, 6]` (`10 fps`, `10 s`).
- Split beku seed `2026`: 72 latih (`P03–P08`), 12 validasi (`P01`), 12 uji (`P02`, **belum disentuh / tanpa `--final`**).
- **Batas data:** rekaman kamera web hanya `613` bingkai dengan interval `~2 s` (bukan `0,1 s`) sehingga penduga pose tidak tersedia; split validasi IMU hanya `1` partisipan (`P01`, `12` sampel) dan 3 kondisi latih mengalami putus Wi-Fi `0`-IMU (`#13, #18, #29`).

---

## 2. Eksperimen Ablation Sprint 2 (Seed 1, `models/123450026/sprint2_experimen.py`)

Semua hasil tersimpan di `results/123450026/experimen_sprint2.json`.

### Ablation 1: Sebelum vs Sesudah Koreksi Label (+2) & Filter `0`-IMU

| Varian | Sakelar `data.muat()` | `n_train / n_val` | `val_acc` | `val_macro_f1` | Epoch Terbaik |
|--------|-----------------------|-------------------|-----------|----------------|---------------|
| `A0_baku_geser0` | `geser_label=0, filter_kosong=False` (baku) | `72 / 12` | 0.2500 | 0.2194 | 7 |
| `A1_geser2` | `geser_label=2, filter_kosong=False` | `60 / 10` | 0.5000 | 0.3333 | 1 |
| `A2_filter_0imu` | `koreksi=True` (buang `#13, #18, #29`) | `69 / 12` | 0.2500 | 0.1698 | 7 |

**Kesimpulan:** Protokol baku tim (`A0`, `geser_label=0`) tetap dipakai untuk konfigurasi akhir karena `A1` hanya memuncak sesaat di epoch 1 dengan `n_val` lebih kecil (`10` sampel) dan `PROTOKOL.md` menetapkan `t_mulai_host`–`t_selesai_host` IMU sudah selaras dengan label.

### Ablation 2: Resolusi, Augmentasi & Strategi Pembekuan Backbone

| Varian | Resolusi | Augmentasi Latih | Unfreeze Blok | `val_acc` | `val_macro_f1` | Durasi (s) |
|--------|----------|------------------|---------------|-----------|----------------|------------|
| `C0_96_noaug_unfreeze2` (Sprint 1) | `96×96` | Tidak | 2 blok akhir | 0.2500 | 0.2194 | 8.98 |
| **`C1_96_aug_unfreeze2` (Dipilih)** | `96×96` | **Ya** (Jitter + Shift + SpecAugment) | 2 blok akhir | **0.3333** | **0.3111** | 8.10 |
| `C2_128_aug_unfreeze2` | `128×128` | Ya | 2 blok akhir | 0.1667 | 0.1667 | 37.68 |
| `C3_96_noaug_freeze_all` | `96×96` | Tidak | 0 (freeze penuh) | 0.1667 | 0.1528 | 7.81 |

**Kesimpulan:** Augmentasi ringan pada resolusi `96×96` dengan unfreeze 2 blok akhir (`C1`) meningkatkan `val_macro_f1` dari `0.2194` menjadi `0.3111`, sedangkan resolusi `128×128` (`C2`) dan pembekuan total (`C3`) justru menurunkan generalisasi.

### Ablation 3 (Diagnostik Kelas Sulit): F1 per Kelas pada `P01` (`C1`, Seed 1)

| Aktivitas | F1 (`C0` Sprint 1) | F1 (`C1` Sprint 2) | Catatan |
|-----------|--------------------|--------------------|---------|
| `duduk diam` | 0.2500 | 0.2000 | Sering tertukar dengan kelas tangan/statis |
| `mengetik` | 0.0000 | **1.0000** | Terdeteksi sempurna setelah augmentasi `C1` |
| `menulis` | 0.0000 | 0.0000 | Tertukar 100% ke `duduk diam` (sinyal IMU mirip) |
| `berdiri` | 0.4000 | 0.0000 | Variasi antar-individu `P01` vs `P03–P08` tinggi |
| `berjalan melintas` | 0.6667 | 0.0000 | Pada `C1` seed 1 ikut tertarik ke kelas mayoritas |
| `mengambil barang dari kotak` | 0.0000 | **0.6667** | Pola gerak lengan terbaca di spektrogram |

**Kesimpulan:** Aktivitas tangan statis seperti `menulis` dan `duduk diam` memiliki sinyal IMU yang sangat berdekatan sehingga terus tertukar pada validasi `P01`.

---

## 3. Hasil Konfigurasi Akhir Sprint 2 (3 Seed, Tanpa `--final`)

Konfigurasi akhir (`C1_96_aug_unfreeze2` di `models/123450026/run.py`):
- Backbone: `MobileNetV2` (`MobileNet_V2_Weights.DEFAULT`), `unfreeze_blok=2`, `ukuran=96×96`
- Augmentasi latih: Gaussian jitter (`σ=0.05`) + time-shift (`±5` frame) + SpecAugment ringan
- Optimizer & regularisasi: `AdamW (lr=5e-4, weight_decay=1e-2)`, Dropout `0.5 / 0.3`, class-weighted `CrossEntropyLoss`

| Seed | `val_acc` | `val_macro_f1` | Durasi (s) | Epoch Berhenti |
|------|-----------|----------------|------------|----------------|
| 1    | 0.333333  | 0.311111       | 12.0       | 9              |
| 2    | 0.250000  | 0.152778       | 11.7       | 10             |
| 3    | 0.166667  | 0.148148       | 12.0       | 9              |
| **Rata-rata ± std** | **0.2500 ± 0.0833** | **0.2040 ± 0.0928** | **11.9** | — |

**`data_hash`:** `67c190e262b6dde004d840d262ddcdf9` (`n_val = 12`, `n_test = 0`).  
**Perbandingan dengan non-DL & baseline:** Jalur TL (`0.2040 ± 0.0928`) melampaui pembanding non-DL Random Forest (`0.0964 ± 0.0254`) maupun baseline starter (`0.0476`).
