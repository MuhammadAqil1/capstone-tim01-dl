# Catatan Kerja Sprint 2 — Jalur AE (Autoencoder)

Penanggung jawab sementara: **123450026 (Zahra Putri Salsabilla)**  
Jalur: **Autoencoder (`ae`) — Conv1dAE (`latent_dim=32`, `75.564` parameter)**

## Ringkasan Penyempurnaan
1. Mengimplementasikan jalur `ae` pada data Sprint 1 (`sesi-20261116-142449`) apa adanya melalui `src.protokol.data.muat()` (`72 latih / 12 validasi / 12 uji`, `data_hash = 67c190e262b6dde004d840d262ddcdf9`).
2. Menjalankan **3 eksperimen ablation** pada `seed 1` (`models/ae/sprint2_experimen.py`, tersimpan di `results/ae/experimen_sprint2.json`):
   - **Ablation 1 (Sakelar koreksi & geser label):** `A0` (`geser=0`, F1 `0.1667`) vs `A1` (`geser=2`, F1 `0.1083`) vs `A2` (`koreksi=True`, F1 `0.1778`). Membuktikan label IMU baku tidak bergeser `+2`.
   - **Ablation 2 (Laten, augmentasi & loss rekonstruksi AE):** `E1` (`latent_dim=32` + augmentasi jitter/time-shift + `alpha_recon=0.5`) menaikkan `val_acc` menjadi `0.2500` dengan rekonstruksi aktif (`recon_mse = 0.1811`), lebih baik dari `latent_dim=16` (`0.0889`).
   - **Ablation 3 (Diagnostik kelas sulit `P01`):** `mengetik` (`0.6667`) dan `mengambil barang dari kotak` (`0.3333`) terbaca di `E1`, sedangkan kelas statis (`menulis`, `duduk diam`) belum terpisah.
3. Menjalankan **3 seed resmi konfigurasi akhir** (`models/ae/run.py --seed 1, 2, 3`, **tanpa `--final`**):
   - Rerata `val_macro_f1`: **`0.1535 ± 0.0227`** (`val_acc`: **`0.2222 ± 0.0481`**).
   - `results/ae/metrics.json` valid (`model = "ae"`, `n_val = 12`, `n_test = 0`, `data_hash = 67c190e262b6dde004d840d262ddcdf9`).
   - Diposisikan sebagai **batas bawah DL** (melampaui non-DL RF `0.0937` dan baseline `0.0476`, namun di bawah `TL`, `CNN`, dan `Transformer`).

## Status Tugas Sprint 2
- Penyempurnaan, ablation ≥ 2, dan tiga seed konfigurasi akhir (`AE`): **Selesai** — diajukan lewat Pull Request ke `main`.
