# Catatan Eksperimen Transfer Learning (TL) — 123450026

**NIM:** 123450026  
**Peran:** Analis Utama & Jalur TL  
**Tim:** 1  
**Jalur:** `tl` (MobileNetV2 pralatih ImageNet)

---

## 1. Deskripsi Kasus

Pengenalan 6 aktivitas di depan meja (`duduk diam`, `mengetik`, `menulis`, `berdiri`,
`berjalan melintas`, `mengambil barang dari kotak`) menggunakan data sensor IMU 6-axis
(`ax, ay, az, gx, gy, gz`) dari sesi `sesi-20261116-142449`.
Total 8 partisipan (P01–P08) × 12 kondisi = 96 kondisi (split beku seed 2026:
72 latih P03–P08, 12 validasi P01, 12 uji P02).

---

## 2. Arsitektur & Adaptasi Transfer Learning

**Model:** `MobileNetV2` pralatih ImageNet (`MobileNet_V2_Weights.DEFAULT`) diadaptasi
ke data sekuens IMU `[N, 100, 6]`.

### Konversi Sekuens IMU → Pseudo-Citra 3-Channel `[N, 3, 96, 96]`

1. **Channel 0:** Spektrogram log-STFT dari magnitudo akselerometer (`sqrt(ax²+ay²+az²)`), `n_fft=16, hop=4`.
2. **Channel 1:** Spektrogram log-STFT dari magnitudo giroskop (`sqrt(gx²+gy²+gz²)`), `n_fft=16, hop=4`.
3. **Channel 2:** Peta sinyal 2D gabungan 6 sumbu IMU dan turunan pertamanya (`dx/dt`, total 12 kanal temporal).
4. Ketiganya di-resize ke `(96, 96)`, diskalakan dengan `sigmoid`, lalu dinormalisasi dengan mean/std ImageNet.

### Parameter Pelatihan

| Parameter       | Nilai                                        |
|-----------------|----------------------------------------------|
| Backbone        | MobileNetV2 (`MobileNet_V2_Weights.DEFAULT`) |
| Fine-tuning     | Bekukan `features[:-2]`, latih 2 blok akhir  |
| Classifier head | Dropout(0.5) → Linear(1280,128) → ReLU → Dropout(0.3) → Linear(128,6) |
| Optimizer       | AdamW (`lr=5e-4`, `weight_decay=1e-2`)       |
| Scheduler       | ReduceLROnPlateau (`factor=0.5`, `patience=3`) |
| Loss            | CrossEntropyLoss (class weighted)            |
| Gradient clip   | `max_norm = 1.0`                             |
| Batch size      | 16                                           |
| Epoch maks      | 35 (early stopping `patience=8`)             |

**Alasan optimizer AdamW:** Memisahkan peluruhan bobot (*weight decay*) dari pembaruan adaptif gradien, lebih stabil saat fine-tuning layer pralatih dengan dataset kecil (72 sampel latih) dibanding Adam standar.

---

## 3. Uji Data Simulasi & Pencarian Hyperparameter (Ablation)

### Uji Data Simulasi (`--simulasi --seed 1`)
- Bentuk masukan terverifikasi: `[72, 100, 6]`
- Bentuk keluaran prediksi terverifikasi: `[12]` (6 kelas)
- Berjalan selesai dalam `11.6 s` (`results/123450026/simulasi_check.json`).

### Ablation 1: Strategi Pembekuan Backbone

| Strategi                    | Catatan                                               |
|-----------------------------|-------------------------------------------------------|
| Freeze seluruh backbone     | Fitur ImageNet terlalu kaku untuk domain spektrogram IMU |
| **Unfreeze 2 blok akhir**   | Adaptasi fitur spasial-waktu cukup tanpa overfitting (**dipilih**) |

### Ablation 2: Regularisasi Dropout

| Dropout Head | Catatan                                                   |
|--------------|-----------------------------------------------------------|
| 0.2 / 0.1    | Training loss cepat turun, generalisasi ke P01 lemah      |
| **0.5 / 0.3**| Lebih seimbang untuk 72 sampel latih (**dipilih**)       |

---

## 4. Hasil Eksperimen Data Primer (3 Seed)

| Seed | `val_acc` | `val_macro_f1` | Durasi (s) | Epoch Berhenti |
|------|-----------|----------------|------------|----------------|
| 1    | 0.250000  | 0.219444       | 32.8       | 15             |
| 2    | 0.250000  | 0.122222       | 6.2        | 10             |
| 3    | 0.333333  | 0.261111       | 6.3        | 10             |
| **Rata-rata ± std** | **0.2778 ± 0.0481** | **0.2009 ± 0.0713** | **15.1** | — |

**data_hash:** `67c190e262b6dde004d840d262ddcdf9`

**Perbandingan sementara:**
- Baseline starter (`src.common.baseline`): `val_acc = 0.1667`, `val_macro_f1 = 0.0476`
- Pembanding non-DL (Random Forest 78 fitur): rata-rata `val_macro_f1 = 0.0964`
- **Jalur TL (`MobileNetV2`)**: rata-rata `val_macro_f1 = 0.2009` (tertinggi sejauh ini)

---

## 5. Rencana Sprint Berikutnya

1. Evaluasi 8-fold Leave-One-Participant-Out CV agar hasil tidak bergantung pada satu partisipan validasi (`P01`).
2. Tambahkan augmentasi spektrogram (SpecAugment: frequency/time masking ringan) pada 72 sampel latih.
3. Bandingkan backbone pralatih lain (`ResNet18` vs `MobileNetV2`) dengan ukuran citra `128×128`.
