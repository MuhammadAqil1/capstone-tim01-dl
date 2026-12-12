# Tim 01 — Pengenalan Aktivitas di Depan Meja (Pilar Gerak)

Repositori tim untuk proyek **Capstone Deep Learning: Satu Kasus, Lima Keluarga Model**
(Program Studi Sains Data ITERA, Data Science Workbench). Setiap anggota tim mengembangkan
satu keluarga model di folder `models/<nim>/` dengan protokol dan `data_hash` yang dibakukan
(`src/protokol/data.py`, `src/protokol/PROTOKOL.md`).

- **Kasus:** Klasifikasi 6 aktivitas di depan meja (`duduk diam`, `mengetik`, `menulis`, `berdiri`, `berjalan melintas`, `mengambil barang dari kotak`)
- **Dataset:** Sesi `sesi-20261116-142449` (8 partisipan `P01–P08` × 12 kondisi = 96 sekuens IMU 6-axis, resampled `10 fps × 10 s = [N, 100, 6]`)
- **Split beku (`seed=2026`):** `72` latih (`P03–P08`), `12` validasi (`P01`), `12` uji (`P02`, belum dievaluasi di Sprint 1–2, `n_test = 0`)
- **`data_hash` baku:** `67c190e262b6dde004d840d262ddcdf9`

---

## Draf Portofolio Sains Data ITERA

Bisakah sensor gerak meja membedakan aktivitas menulis dan mengetik? Dari 96 rekaman delapan partisipan, tim membandingkan lima keluarga model deep learning dengan Random Forest dan regresi logistik. Transformer Encoder meraih F1-makro validasi tertinggi, tetapi masih keliru mengenali gerakan tangan. Validasi hanya mencakup satu orang sehingga kinerja pada pengguna baru belum dapat disimpulkan.

| Anggota | NIM | Kontribusi Sprint 2 |
|---|---|---|
| Daris Samudra | 122450102 | CNN, protokol dan pengujian |
| Rafi Diva Efangga | 123450001 | Transformer Encoder dan integrasi repository #29 |
| Zahra Putri Salsabilla | 123450026 | MobileNetV2, Random Forest dan implementasi AE |
| Muhammad Aqil Ramadhan | 123450066 | Patch-BiLSTM, ekspor B-min dan inferensi |

[Laporan tim](reports/tim.md) · [Audit dan reproduksi #29](reports/integrasi-sprint-2.md) · [Portal ITERA](https://sd.itera.ac.id/portofolio/)

## Struktur Repositori

```text
src/common/        milik starter — jangan diubah (evaluate, split, manifest, baseline)
src/protokol/      protokol tim (data.py, PROTOKOL.md) — kompatibel data_hash baku + sakelar uji Sprint 2
data/              dataset kasus tim (tidak di-commit; lihat data/MANIFEST.json)
models/<nim>/      kode model & catatan tiap anggota (123450066, 122450102, 123450001, 123450026, ae, non-dl)
results/<nim>/     hasil evaluasi resmi metrics.json, pred_val.npy, experimen_sprint2.json
results/bmin/      artefak ekspor inferensi B-min (.torchscript, norm_stats.json, benchmark & contoh val)
reports/           tim.md (laporan tim 6 bagian), mutu-data.md, individu/<nim>.md
tests/             uji otomatis protokol (pytest)
inferensi.py       skrip inferensi ringan untuk purwarupa pencatat aktivitas ruang kerja
run_all.py         skrip komparasi tim
```

---

## Purwarupa & Inferensi B-min (Sprint 2)

Untuk tujuan purwarupa *"pencatat aktivitas ruang kerja"* yang memprediksi satu dari enam aktivitas tiap jendela `10 s` pada CPU laptop, tim memilih jalur **`trf` (Transformer Encoder Patch-5, `123450001`)**.

### Alasan Pemilihan Jalur (Metrik Utama, Latensi, & Ukuran)

| Jalur | NIM | Parameter | `val_macro_f1` (3 seed) | `val_acc` (3 seed) | Ukuran Ekspor | Latensi CPU (1 sampel) |
|---|---|---:|---|---|---:|---:|
| **`trf` (Dipilih)** | `123450001` | 69.510 | **`0.4892 ± 0.1140`** | **`0.5000 ± 0.0833`** | `371,28 KB` | `9,736 ms` *(~1,0–1,6 ms pasca warm-up)* |
| `rnn` (Patch-BiLSTM 14ch) | `123450066` | 44.710 | `0.3593 ± 0.1063` | `0.4167 ± 0.0833` | `195,68 KB` | `1,851 ms` |
| `cnn` (DilatedMS + GAP/GMP) | `122450102` | 34.030 | `0.3161 ± 0.0780` | `0.3611 ± 0.0962` | `167,79 KB` | `1,386 ms` |

1. **Metrik utama (`val_macro_f1`):** `trf` mencapai F1-makro tertinggi (`0.4892 ± 0.1140`), unggul `+0.130` atas `rnn` (`0.3593`) dan `+0.173` atas `cnn` (`0.3161`), serta jauh melampaui pembanding non-DL Random Forest (`0.0937`) dan baseline (`0.0476`).
2. **Latensi CPU:** Rata-rata `9,736 ms` per klip (`1,0–1,6 ms` setelah *warm-up* TorchScript) — jauh di bawah jendela pembaruan aktivitas meja (`2–10 s`).
3. **Ukuran berkas:** `371,28 KB` (`results/bmin/model_trf_s2.torchscript`) + `0,5 KB` (`results/bmin/norm_stats.json`). Meskipun ~2× lebih besar dari `cnn` (`167,79 KB`) dan `rnn` (`195,68 KB`), ukuran `< 0,4 MB` tetap sangat ringan untuk laptop meja. *(Ekspor menggunakan TorchScript `.torchscript` karena paket `onnx`/`onnxruntime` belum terpasang di lingkungan dan ekstensi `*.pt` dikecualikan `.gitignore`.)*

### Artefak & Cara Menjalankan Inferensi

- **Model ekspor:** `results/bmin/model_trf_s2.torchscript`
- **Statistik normalisasi:** `results/bmin/norm_stats.json`
- **Skrip inferensi:** `inferensi.py`
- **Benchmark lengkap:** `results/bmin/bmin_benchmark_tim.json`

```bash
python inferensi.py
```

### Contoh Inferensi pada Partisipan Validasi (`P01`, Bukan Data Uji)

Dijalankan dengan `python inferensi.py --indeks 0 1 2 4 5` pada 5 kelas berbeda dari partisipan validasi `P01` (`data_hash = 67c190e262b6dde004d840d262ddcdf9`):

| Indeks Val | Partisipan | Label Protokol (Asli) | Prediksi Model (`trf`) | Keyakinan | Status |
|---:|---|---|---|---:|:---:|
| `0` | `P01` | `mengambil barang dari kotak` | `mengambil barang dari kotak` | `0.506` | ✅ Benar |
| `1` | `P01` | `duduk diam` | `berdiri` | `0.549` | ❌ Tertukar |
| `2` | `P01` | `mengetik` | `mengetik` | `0.503` | ✅ Benar |
| `4` | `P01` | `menulis` | `mengetik` | `0.343` | ❌ Tertukar |
| `5` | `P01` | `berjalan melintas` | `berdiri` | `0.376` | ❌ Tertukar |

---

## Reproduksi & Pengujian

```bash
python -m venv .venv
source .venv/Scripts/activate  # Windows, Git Bash
python -m pip install -r requirements.txt
python -m pytest -q
```

Gunakan klon terpisah untuk pelatihan karena skrip memperbarui metrik dan prediksi di `results/` pada setiap seed. Minta akses data kepada tim dan tempatkan `imu.csv` serta `label.csv` asli di `data/sesi-20261116-142449/`. Tanpa CSV, pytest melewati tes berbasis data. MobileNetV2 memerlukan internet saat bobot ImageNet belum tersimpan di cache.

```bash
export PYTHONUTF8=1 OMP_NUM_THREADS=1
python -m pytest -q
python run_all.py --seeds 1 2 3
python inferensi.py --indeks 0 1 2 4 5
python -m pytest -q
```

- **Aturan evaluasi beku:** Split latih/val/test dikunci pada `seed=2026` (`src/common/split.py`), anggaran ≤ 20 menit per run pada CPU laptop, dan data uji (`P02`, `--final`) **belum dievaluasi** hingga sprint terakhir.

Lisensi: MIT.
