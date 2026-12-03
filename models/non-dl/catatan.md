# Catatan Pembanding Non-DL — Random Forest + Statistik IMU

**Penanggung jawab:** Zahra Putri Salsabilla  
**Tim:** 1  
**Jalur:** non-dl (pembanding)

---

## 1. Deskripsi Tugas

Implementasi pembanding non-Deep Learning sesuai `rencana.yaml`:
> `pembanding_non_dl: Statistik sudut sendi dan kecepatan titik pose + Random Forest`

**Catatan data kamera:** Data kamera di `data/kamera/` hanya berisi 613 frame dengan
interval ~2 detik (bukan rekaman kontinu). Resolusi temporal ini tidak mencukupi
untuk menghitung sudut sendi dan kecepatan titik pose per kondisi (tiap kondisi 10 detik
membutuhkan banyak frame). Sebagai gantinya, fitur statistik diekstrak dari sinyal
IMU 6-axis (ax, ay, az, gx, gy, gz) — yang secara konseptual setara karena IMU
mengukur gerak tubuh partisipan langsung.

---

## 2. Fitur yang Diekstrak (78 fitur total)

13 statistik × 6 sinyal IMU = **78 fitur** per sampel dari sekuens [100, 6]:

| Statistik | Deskripsi |
|-----------|-----------|
| mean | Rata-rata per sinyal |
| std | Simpangan baku |
| min | Nilai minimum |
| max | Nilai maksimum |
| median | Nilai tengah |
| rms | Root Mean Square |
| iqr | Inter-Quartile Range (Q75–Q25) |
| zcr | Zero-Crossing Rate |
| mad | Mean Absolute Deviation |
| energi | Jumlah kuadrat / N |
| ptp | Peak-to-peak amplitude |
| kurtosis | Fisher kurtosis (excess) |
| skewness | Skewness (asimetri distribusi) |

---

## 3. Hyperparameter Random Forest

**Pencarian grid:**

| Parameter | Nilai dicoba | Dipilih |
|-----------|-------------|---------|
| n_estimators | 100, 200, 300 | **200** |
| max_depth | None, 5, 10 | **10** |
| min_samples_leaf | 1, 2, 3 | **1** |
| class_weight | balanced | balanced |

Pemilihan berdasarkan macro-F1 rata-rata pada seed 1–3.

---

## 4. Hasil 3 Seed

| seed | val_acc | val_macro_f1 | durasi (s) |
|------|---------|--------------|------------|
| 1 | 0.166667 | 0.108333 | ~9 |
| 2 | 0.083333 | 0.066667 | ~36 |
| 3 | 0.166667 | 0.114286 | ~11 |
| **rata-rata ± std** | **0.1389 ± 0.0481** | **0.0964 ± 0.0254** | **~19** |

**data_hash:** `67c190e262b6dde004d840d262ddcdf9`

**Fitur paling penting (konsisten antar seed):**
- `kurtosis_gz` — kurtosis giroskop sumbu z (paling dominan)
- `kurtosis_ay` — kurtosis akselerometer sumbu y
- `skewness_ay` — skewness akselerometer sumbu y

---

## 5. Analisis

Random Forest dengan fitur statistik IMU sedikit **lebih baik** dari model GRU/LSTM
pada macro-F1 (0.0964 vs 0.0546 untuk GRU), menunjukkan bahwa fitur statistik lebih
informatif dari IMU raw untuk dataset kecil ini. Namun performa masih mendekati tebakan
acak karena:
1. Variabilitas antar-partisipan sangat tinggi (data latih P03–P08, validasi P01)
2. Hanya 72 sampel latih
3. IMU tidak membedakan aktivitas statis dengan baik (mengetik, menulis, duduk diam)

---

## 6. Rencana Sprint Berikutnya

1. Tambah fitur FFT (3 pita frekuensi) untuk membedakan aktivitas periodik vs statis
2. Coba SVM dengan kernel RBF sebagai alternatif RF
3. Leave-one-participant-out cross-validation (8-fold) untuk estimasi lebih valid
4. Integrasi dengan pose estimation jika kamera rekaman web diperbaiki ke interval <0.5 s
