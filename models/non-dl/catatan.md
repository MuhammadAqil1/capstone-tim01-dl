# Catatan Analis: Pembanding Non-DL — Statistik IMU + Random Forest (Sprint 2)

**Penanggung jawab:** 123450026 — Zahra Putri Salsabilla (Analis Utama & TL)  
**Tim:** 1  
**Jalur:** `non-dl` (pembanding batas bawah tim)

---

## 1. Deskripsi & Batas Data

Pembanding non-DL dijalankan pada data Sprint 1 (`sesi-20261116-142449`) apa adanya
lewat `src.protokol.data.muat()` (`72` latih `P03–P08` / `12` validasi `P01` / `12` uji
`P02`, tanpa `--final`). Karena rekaman kamera hanya 613 frame (~2 s/frame) tanpa
penduga pose, ekstraksi fitur dilakukan pada sekuens IMU `[N, 100, 6]`.

---

## 2. Eksperimen Ablation Sprint 2 (Seed 1, `models/non-dl/sprint2_experimen.py`)

Hasil tersimpan di `results/non-dl/experimen_sprint2.json`.

### Ablation 1: Fitur Tanpa Gerak (`N0`) vs Dengan Gerak (`N1`)

| Varian | Deskripsi Fitur | Jumlah Fitur | `val_acc` | `val_macro_f1` | Durasi (s) |
|--------|-----------------|--------------|-----------|----------------|------------|
| **`N0_RF_balanced` (Dipilih)** | Statistik dasar: `mean, std, min, max, median, IQR` × 6 kanal | `36` | **0.2500** | **0.1917** | 0.995 |
| `N1_RF_balanced` | `N0` + fitur gerak (`dx/dt` mean/std/max/RMS, ZCR, energi, FFT 3 pita) | `96` | 0.1667 | 0.1032 | 0.525 |

**Kesimpulan:** Pada `72` sampel latih, set fitur ringkas `N0` (`36` fitur) mengungguli `N1` (`96` fitur) karena fitur turunan dan frekuensi tinggi menambah *noise* antar-individu dan memicu *overfitting* pada pohon keputusan.

### Ablation 2: Bobot Kelas & Jenis Classifier (`N1`, Seed 1)

| Varian | Classifier & Bobot Kelas | `val_acc` | `val_macro_f1` | Durasi (s) |
|--------|--------------------------|-----------|----------------|------------|
| `N1_RF_balanced` | `RandomForest` (`class_weight="balanced"`) | 0.1667 | **0.1032** | 0.525 |
| `N1_RF_unweighted` | `RandomForest` (`class_weight=None`) | 0.0833 | 0.0476 | 0.518 |
| `N1_SVM_rbf_balanced` | `SVC(kernel="rbf", class_weight="balanced")` | 0.1667 | **0.1111** | 0.011 |

**Kesimpulan:** Pembobotan `class_weight="balanced"` wajib dipakai agar model tidak kolaps ke satu kelas mayoritas, sementara `SVM RBF` berpotensi menjadi kandidat ringan (`0.011 s`).

### Ablation 3: Filter `0`-IMU (`koreksi=True`)

| Varian | `n_train / n_val` | `val_acc` | `val_macro_f1` |
|--------|-------------------|-----------|----------------|
| `N1_RF_balanced` (baku) | `72 / 12` | 0.1667 | 0.1032 |
| `N1_RF_balanced_koreksi` | `69 / 12` | 0.0833 | 0.0476 |

**Kesimpulan:** Membuang 3 kondisi `0`-IMU (`#13, #18, #29`) menurunkan variasi latih pada dataset kecil ini sehingga protokol baku (`72 / 12`) tetap dipertahankan.

---

## 3. Konfigurasi Akhir Sprint 2 (3 Seed, Tanpa `--final`)

Konfigurasi akhir di `models/non-dl/run.py`: **`N0_RF_balanced`** (`36` fitur statistik dasar + `RandomForestClassifier(n_estimators=200, max_depth=10, class_weight="balanced")`).

| Seed | `val_acc` | `val_macro_f1` | Durasi (s) |
|------|-----------|----------------|------------|
| 1    | 0.250000  | 0.191667       | 17.3       |
| 2    | 0.083333  | 0.047619       | 13.8       |
| 3    | 0.083333  | 0.041667       | 12.3       |
| **Rata-rata ± sb** | **0.1389 ± 0.0962** | **0.0937 ± 0.0849** | **14.5** |

**`data_hash`:** `67c190e262b6dde004d840d262ddcdf9` (`n_val = 12`, `n_test = 0`).

---

## 4. Posisi sebagai Batas Bawah di Tabel Komparasi Tim (Validasi `P01`)

| Jalur / Pembanding | NIM / Folder | `val_acc` (seed 3) | `val_macro_f1` (seed 3) | `data_hash` |
|---|---|---|---|---|
| Baseline starter (Logistik) | `baseline` | 0.1667 | 0.0476 | `67c190e262b6dde004d840d262ddcdf9` |
| **Pembanding non-DL (RF `N0` — Batas Bawah)** | **`non-dl`** | **0.0833** *(rerata 3 seed: 0.1389 ± 0.0962)* | **0.0417** *(rerata 3 seed: 0.0937 ± 0.0849)* | `67c190e262b6dde004d840d262ddcdf9` |
| RNN (LSTM Bidir) | `123450066` | 0.1667 | 0.0833 | `67c190e262b6dde004d840d262ddcdf9` |
| TL (MobileNetV2 + Aug) | `123450026` | 0.1667 *(rerata 3 seed: 0.2500 ± 0.0833)* | 0.1481 *(rerata 3 seed: 0.2040 ± 0.0928)* | `67c190e262b6dde004d840d262ddcdf9` |
| CNN (Multi-Scale Dilated) | `122450102` | 0.4167 | 0.3754 | `67c190e262b6dde004d840d262ddcdf9` |
| Transformer (Patch Encoder) | `123450001` | 0.5833 | 0.6000 | `67c190e262b6dde004d840d262ddcdf9` |

Angka pembanding non-DL (`val_macro_f1` rata-rata `0.0937 ± 0.0849`) menjadi **batas bawah** yang berhasil dilampaui oleh jalur DL tim pada Sprint 2 (`TL`, `CNN`, dan `Transformer`).
