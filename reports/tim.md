# Laporan Tim — Tim 01 (Pengenalan Aktivitas di Depan Meja)

Angka pada bagian Hasil berasal dari `results/*/metrics.json`, `results/*/experimen_sprint2.json`,
dan `results/bmin/bmin_benchmark_tim.json`.

---

## Ringkasan

Tim 01 membandingkan empat keluarga model *deep learning* (`cnn`, `rnn`, `trf`, `tl`) beserta
pembanding *non-DL* (`Random Forest`) dan *baseline* starter pada tugas klasifikasi 6 aktivitas di
depan meja (`duduk diam`, `mengetik`, `menulis`, `berdiri`, `berjalan melintas`, `mengambil barang
dari kotak`) menggunakan sekuens IMU 6-sumbu (`sesi-20261116-142449`, `[N, 100, 6]`). Temuan
utama Sprint 2: **kompresi temporal (*temporal patch / multi-scale dilation*) pada seluruh jalur DL
mengungguli pembanding non-DL (`0.0937 ± 0.0849`) dan baseline (`0.0476`)**, dengan
**Transformer Patch-5 (`123450001`)** meraih F1-makro validasi tertinggi (**`0.4892 ± 0.1140`**).

---

## Protokol

- **Sumber data & praproses:** Sesi `sesi-20261116-142449` (`imu.csv` + `label.csv`), 4 baris
  rusak log ESP32 dilewati, dipotong per jendela `10 s` dan di-resample ke `10 fps` (`100` frame),
  normalisasi Z-score hanya dari statistik data latih (`src/protokol/data.py`).
- **Split beku (`seed=2026`):** `72` sampel latih (`P03–P08`), `12` validasi (`P01`), dan `12`
  uji (`P02`), saling lepas antar-partisipan (`tests/test_protokol.py`, 6 uji lolos).
- **`data_hash` seragam:** `67c190e262b6dde004d840d262ddcdf9` (terverifikasi identik pada semua
  `results/*/metrics.json`).
- **Metrik & anggaran:** Metrik utama `val_macro_f1` + `val_acc` dilaporkan sebagai rerata ± SD
  dari 3 seed (`1, 2, 3`); anggaran komputasi `≤ 20` menit per run di CPU laptop.
- **Data uji (`--final`):** Dievaluasi **sekali** oleh Penjaga Data pada sprint terakhir.
  **Belum disentuh pada Sprint 1–2 (`n_test = 0` di seluruh `metrics.json`).**

---

## Hasil

Tabel komparasi Sprint 2 pada partisipan validasi `P01` (`n_val = 12`, `n_test = 0`, `data_hash = 67c190e262b6dde004d840d262ddcdf9`):

| Model / Jalur | NIM / Folder | Params | `val_acc` (3 seed ± SD) | `val_macro_f1` (seed 3) | `val_macro_f1` (3 seed ± SD) | Ukuran Ekspor | Latensi CPU |
|---|---|---:|---|---:|---|---:|---:|
| Baseline starter (Logistik) | `baseline` | — | `0.1667` *(seed 2026)* | `0.0476` | — | — | — |
| Pembanding non-DL (RF `N0`, 36 fitur) | `non-dl` | — | `0.1389 ± 0.0962` | `0.0417` | `0.0937 ± 0.0849` | — | — |
| **TL (`MobileNetV2` + Aug `C1`)** | `123450026` | ~2,39 M | `0.2500 ± 0.0833` | `0.1481` | `0.2040 ± 0.0928` | — | — |
| **CNN (`Multi-Scale Dilated` + GAP/GMP)** | `122450102` | `34.030` | `0.3611 ± 0.0962` | `0.3754` | `0.3161 ± 0.0780` | `167,79 KB` | `1,386 ms` |
| **RNN (`Patch-BiLSTM` 14 kanal)** | `123450066` | `44.710` | `0.4167 ± 0.0833` | `0.2611` | `0.3593 ± 0.1063` | `195,68 KB` | `1,851 ms` |
| **Transformer (`Patch-5 Encoder`)** | `123450001` | `69.510` | **`0.5000 ± 0.0833`** | **`0.6000`** | **`0.4892 ± 0.1140`** | `371,28 KB` | `9,736 ms` |

*Catatan: seluruh angka pada `test_acc` belum diisi karena `--final` belum dijalankan. Ukuran ekspor
& latensi CPU pada `trf`, `rnn`, dan `cnn` diukur identik menggunakan TorchScript (`results/bmin/bmin_benchmark_tim.json`).*

### Analisis Kesalahan per Model (Validasi `P01`)
- **Non-DL (`RF N0`):** Fitur statistik global tanpa dinamika urutan gagal memisahkan kelas ketika
  terjadi pergeseran skala antar-partisipan (`0.0937`).
- **TL (`MobileNetV2`, `123450026`):** Memisahkan `mengetik` (`F1=1.00` pada seed 1) dan `mengambil
  barang` (`0.67`), tetapi `menulis` sering tertukar ke `duduk diam` (`0.00`).
- **CNN (`122450102`):** Kuat pada `berjalan melintas` (`0.50`) dan `duduk diam` (`0.39`), namun
  `berdiri` sering tertukar ke `berjalan melintas` (`0.095`).
- **RNN (`Patch-BiLSTM`, `123450066`):** Penambahan turunan gerak mengaktifkan semua 6 kelas
  (`mengetik=0.56`, `berjalan=0.41`, `duduk=0.39`, `menulis=0.39`), namun `berdiri` tetap tersulit
  (`0.13`, 3/6 tertukar ke `berjalan melintas`).
- **Transformer (`Patch-5`, `123450001`):** Terbaik pada `mengetik` (`0.80`) dan `menulis`/`berjalan`/
  `mengambil` (`0.67`), sedangkan kelas statis `duduk diam` dan `berdiri` (`0.40`) saling tertukar.

---

## Analisis

1. **Fakta eksperimen — mengapa *temporal patch* meningkatkan seluruh jalur DL:** Pada `trf`,
   mengompres `100` frame ke `20` token (`patch=5`) menaikkan F1 dari `0.340` ke `0.489`; pada `rnn`,
   kompresi `patch=4` + `meanmax` pooling menaikkan F1 dari `0.187` (`patch=1`) ke `0.359`; pada
   `cnn`, mengganti `Flatten(1600)` menjadi `GAP+GMP` memangkas parameter `6,3×` dan menaikkan F1
   dari `0.281` ke `0.316`.
2. **Fakta eksperimen — uji geser label `+2` pada IMU:** Mengaktifkan `data.muat(geser_label=2)`
   justru menjatuhkan F1 secara seragam pada CNN (`0.3161 → 0.1165`) maupun RNN (`0.3593 → 0.1840`),
   membuktikan jendela `imu.csv` tidak mengalami keterlambatan `+2` kondisi seperti rekaman web.
3. **Interpretasi & dugaan:** Pada dataset kecil (`72` latih) yang diuji lintas-partisipan (`P01`),
   menggabungkan frame menjadi token `0,4–0,5 s` meredam *jitter* 10 Hz dan memotong rasio parameter
   terhadap jumlah sampel. Perbedaan sisa antar-kelas statis (`duduk diam` vs `berdiri`, `menulis` vs
   `mengetik`) diduga berasal dari kemiripan orientasi gravitasi sensor meja saat partisipan tidak
   berpindah tempat, yang sulit dibedakan tanpa fitur pose kamera (`2 s` di Sprint 1 terlalu jarang).

---

## Rekomendasi (Pemilihan Jalur B-min)

Tim memilih **`trf` (Transformer Patch-5, `123450001`)** untuk purwarupa inferensi B-min dengan tiga
alasan terukur:

1. **Metrik utama (`val_macro_f1`):** Tertinggi (`0.4892 ± 0.1140`), unggul nyata di atas `rnn`
   (`0.3593`) dan `cnn` (`0.3161`).
2. **Latensi CPU:** `9,736 ms` per sekuens `10 s` (dan `1,0–1,6 ms` setelah *warm-up* TorchScript
   pada `inferensi.py`), sangat mencukupi untuk pembaruan status aktivitas meja secara waktu nyata.
3. **Ukuran berkas:** `371,28 KB` (`results/bmin/model_trf_s2.torchscript`) + `0,5 KB`
   (`norm_stats.json`); walaupun ~2× lebih besar dari `cnn` (`167,79 KB`) dan `rnn` (`195,68 KB`),
   ukurannya tetap `< 0,4 MB` untuk CPU laptop.

**Batas berlaku:** Validasi hanya memakai 1 partisipan (`P01`, `12` sampel), 3 kondisi latih
(`#13, #18, #29`) memiliki `0`-IMU akibat putus Wi-Fi (`reports/mutu-data.md`), kamera web hanya
beresolusi `2 s` tanpa pose, dan model belum dievaluasi pada data uji (`P02`).

---

## Pembagian Kerja

| Anggota | NIM | Jalur | Tugas Sampingan | Bagian Laporan yang Ditulis |
|---|---|---|---|---|
| Muhammad Aqil Ramadhan | `123450066` | `rnn` (Patch-BiLSTM) | Ketua, Koordinator Partisipan, Penjaga Data/Protokol Sprint 0–1, Skrip & Ekspor B-min | `reports/individu/123450066.md`, `README.md`, `reports/tim.md` |
| Daris Samudra | `122450102` | `cnn` (DilatedMS CNN) | Audit Mutu Data (`T-5`), Pembaruan `data.py`/`PROTOKOL.md`/`pytest` Sprint 2, Benchmark B-min CNN | `reports/individu/122450102.md`, `reports/mutu-data.md` |
| Rafi Diva Efangga | `123450001` | `trf` (Transformer Patch-5) | Eksperimen Grid & Ablation Transformer, Model Terpilih B-min | `reports/individu/123450001.md` |
| Zahra Putri Salsabilla | `123450026` | `tl` (MobileNetV2) + `non-dl` (RF) | Analis Utama & Pembanding Non-DL Batas Bawah Tim | `reports/individu/123450026.md`, `models/non-dl/catatan.md` |

Seluruh komponen 4 anggota + pembanding non-DL + baseline starter tersedia, ter-merge di `main`, dan memakai `data_hash` identik (`67c190e262b6dde004d840d262ddcdf9`). Jalur `ae` tidak digunakan karena tim beranggotakan 4 orang (dengan `non-dl` sebagai pembanding tambahan).
