# Catatan Eksperimen Jalur AE (Autoencoder) — Sprint 2

**Penanggung jawab sementara:** 123450026 — Zahra Putri Salsabilla (mengambil jalur AE yang belum berpenanggung jawab)  
**Tim:** 1  
**Jalur:** `ae` (1D Convolutional Autoencoder + Classifier Head)

---

## 1. Deskripsi & Batas Data (Sprint 2)

Sprint 2 memakai data Sprint 1 (`sesi-20261116-142449`) **apa adanya** melalui `src.protokol.data.muat()` tanpa pengambilan data ulang:
- `72` sampel latih (`P03–P08`), `12` validasi (`P01`), `12` uji (`P02`, **belum disentuh / tanpa `--final`**).
- Masukan: sekuens IMU `[N, 100, 6]` (`ax, ay, az, gx, gy, gz`, `10 fps`, `10 s`).
- **Batas data:** rekaman kamera hanya 613 bingkai (~2 s) tanpa penduga pose, validasi hanya `1` partisipan (`P01`, `12` sampel), dan 3 kondisi latih mengalami `0`-IMU (`#13, #18, #29`).

---

## 2. Eksperimen Ablation Sprint 2 (Seed 1, `models/ae/sprint2_experimen.py`)

Semua hasil tersimpan di `results/ae/experimen_sprint2.json`.

### Ablation 1: Sebelum vs Sesudah Koreksi Label (+2) & Filter `0`-IMU

| Varian | Sakelar `data.muat()` | `n_train / n_val` | `val_acc` | `val_macro_f1` | `val_recon_mse` |
|--------|-----------------------|-------------------|-----------|----------------|-----------------|
| `A0_baku_geser0` | `geser_label=0, filter_kosong=False` | `72 / 12` | 0.1667 | **0.1667** | 0.1777 |
| `A1_geser2` | `geser_label=2, filter_kosong=False` | `60 / 10` | 0.2000 | 0.1083 | 0.1823 |
| `A2_filter_0imu` | `koreksi=True` (buang `#13, #18, #29`) | `69 / 12` | 0.3333 | 0.1778 | 0.9582 |

**Kesimpulan:** Pergeseran label `+2` (`A1`) menurunkan `val_macro_f1` dari `0.1667` menjadi `0.1083`, membuktikan label IMU baku (`A0`) sudah selaras dengan jendela sinyal tanpa pergeseran `+2`.

### Ablation 2: Dimensi Laten, Augmentasi & Bobot Rekonstruksi AE

| Varian | `latent_dim` | Augmentasi | `alpha_recon` | Parameter | `val_acc` | `val_macro_f1` | `val_recon_mse` |
|--------|--------------|------------|---------------|-----------|-----------|----------------|-----------------|
| `E0_latent32_noaug_recon05` | `32` | Tidak | `0.5` | `75.564` | 0.1667 | 0.1667 | 0.1777 |
| **`E1_latent32_aug_recon05` (Dipilih)** | `32` | **Ya** (Jitter + Shift) | `0.5` | `75.564` | **0.2500** | **0.1667** | 0.1811 |
| `E2_latent16_aug_recon05` | `16` | Ya | `0.5` | `48.828` | 0.1667 | 0.0889 | 0.1952 |
| `E3_latent32_noaug_norecon` | `32` | Tidak | `0.0` (tanpa decoder) | `75.564` | 0.2500 | 0.1976 | 0.1759 |

**Kesimpulan:** Augmentasi ringan pada `latent_dim=32` (`E1`) meningkatkan `val_acc` ke `0.2500` sembari mempertahankan fungsi rekonstruksi AE (`alpha_recon=0.5`), sedangkan kompresi `latent_dim=16` (`E2`) terlalu sempit untuk mempertahankan variasi aktivitas.

### Ablation 3 (Diagnostik Kelas Sulit): F1 per Kelas pada `P01` (`E1`, Seed 1)

| Aktivitas | F1 (`E0`) | F1 (`E1`) | Catatan |
|-----------|-----------|-----------|---------|
| `duduk diam` | 0.0000 | 0.0000 | Tertukar dengan aktivitas statis lain |
| `mengetik` | **1.0000** | **0.6667** | Pola getaran tangan terdeteksi |
| `menulis` | 0.0000 | 0.0000 | Sinyal IMU terlalu dekat dengan `duduk diam` |
| `berdiri` | 0.0000 | 0.0000 | Variasi antar-partisipan tinggi |
| `berjalan melintas` | 0.0000 | 0.0000 | Belum terpisah di ruang laten 32-D |
| `mengambil barang dari kotak` | 0.0000 | **0.3333** | Terbantu augmentasi time-shift |

**Kesimpulan:** Representasi laten Autoencoder `32-D` hanya menangkap sinyal mengetik dan mengambil barang, sedangkan kelas statis (`menulis`, `duduk diam`) dan lokomosi (`berdiri`, `berjalan melintas`) belum terpisah pada 72 sampel latih.

---

## 3. Hasil Konfigurasi Akhir Sprint 2 (3 Seed, Tanpa `--final`)

Konfigurasi akhir di `models/ae/run.py` (`E1_latent32_aug_recon05`, `75.564` parameter):
- Encoder-Decoder `Conv1d`/`ConvTranspose1d` (`latent_dim=32`), loss `CE + 0.5 * MSE`, `AdamW (lr=1e-3, wd=1e-3)`, Dropout `0.4`, augmentasi jitter (`σ=0.05`) + time-shift (`±5`).

| Seed | `val_acc` | `val_macro_f1` | Durasi (s) | Epoch Berhenti |
|------|-----------|----------------|------------|----------------|
| 1    | 0.250000  | 0.166667       | 23.0       | 14             |
| 2    | 0.250000  | 0.127273       | 36.9       | 15             |
| 3    | 0.166667  | 0.166667       | 33.5       | 24             |
| **Rata-rata ± sb** | **0.2222 ± 0.0481** | **0.1535 ± 0.0227** | **31.1** | — |

**`data_hash`:** `67c190e262b6dde004d840d262ddcdf9` (`n_val = 12`, `n_test = 0`).  
**Peran dalam tim (sesuai saran pembimbing):** Jalur AE (`0.1535 ± 0.0227`) diposisikan sebagai **batas bawah DL** yang ringan (`75.564` parameter) — lebih tinggi dari baseline starter (`0.0476`) dan pembanding non-DL RF (`0.0937 ± 0.0849`), namun tidak dipaksakan menjadi purwarupa karena jalur `CNN`, `Transformer`, dan `TL` jauh lebih unggul.
