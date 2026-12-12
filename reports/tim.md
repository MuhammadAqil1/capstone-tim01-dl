# Laporan Tim — Tim 01 (Pengenalan Aktivitas di Depan Meja)

Angka pada bagian Hasil ditarik dari `reports/hasil_komparasi.md` (`python run_all.py --tanpa-baseline --seeds 1 2 3`),
berkas `results/*/metrics.json`, `results/*/experimen_sprint2.json`, serta benchmark CPU
`results/bmin/bmin_benchmark_tim.json`.

---

## Ringkasan

- **Kasus:** Klasifikasi 6 aktivitas manusia di depan meja (`duduk diam`, `mengetik`, `menulis`, `berdiri`,
  `berjalan melintas`, `mengambil barang dari kotak`) pada Pilar Gerak menggunakan data sensor IMU
  6-sumbu (`sesi-20261116-142449`, `[N, 100, 6]`), memakai data Sprint 1 apa adanya tanpa pengambilan ulang.
- **Temuan utama Sprint 2:** Berbeda dari dugaan awal berbasis kamera web `2 s`, uji sakelar protokol
  mengonfirmasi sinyal IMU sudah selaras tanpa geser `+2`; setelah kompresi temporal (*temporal patch*
  / dilasi multi-skala) dan evaluasi 3 seed seragam, seluruh jalur DL mengungguli pembanding non-DL
  (`Random Forest`: `0.0884 ± 0.0357` di `run_all.py`) maupun baseline starter (`0.0476`), dengan
  **Transformer Patch-5 (`123450001`)** unggul tertinggi (**`0.4799 ± 0.1275`** di `run_all.py`,
  `0.4892 ± 0.1140` pada run lokal Rafi) diikuti **RNN Patch-BiLSTM 14 kanal (`123450066`)**
  (**`0.3593 ± 0.1063`**) dan **CNN DilatedMS (`122450102`)** (**`0.3161 ± 0.0780`**).

---

## Protokol

- **Sumber data:** `sesi-20261116-142449` (`imu.csv` + `label.csv`), 8 partisipan (`P01–P08`) × 12 kondisi
  = `96` kondisi berdurasi `10 s`. Keempat baris rusak log ESP32 pada `imu.csv` dilewati saat parsing,
  lalu tiap kondisi di-resample ke `10 fps` (`100` frame × `6` fitur) dan dinormalisasi Z-score hanya
  dari statistik data latih (`src/protokol/data.py`, `src/protokol/PROTOKOL.md`).
- **Split per partisipan (`src.common.split.indeks`, `seed=2026`, beku):**
  - **Latih (`72` sampel, 6 partisipan):** `P03, P04, P05, P06, P07, P08`
  - **Validasi (`12` sampel, 1 partisipan):** `P01`
  - **Uji (`12` sampel, 1 partisipan):** `P02` (**belum dievaluasi pada Sprint 1–2; `n_test = 0`**)
  - Verifikasi keterpisahan partisipan, pemotong jendela, sakelar koreksi, dan kesamaan `data_hash`
    otomatis lolos pada `6` uji `pytest` (`tests/test_protokol.py`).
- **Koreksi label & rujukan uji geser:** Pada kunci modalitas **kamera web** (`tim01_web-20261116-142455-6139`,
  interval `2 s`), gerakan terlihat terlambat `+2` kondisi (`d = 25 s`). Namun uji sakelar protokol
  `data.muat(geser_label=2)` (`60 latih / 10 val`, dijaga tidak menyeberang blok via
  `saring_kondisi_berurutan()`) menjatuhkan performa secara konsisten pada CNN (`0.3161 → 0.1165`) maupun
  RNN (`0.3593 → 0.1840`). Oleh sebab itu `muat()` baku tim memakai `geser_label=0` pada `imu.csv` dengan
  **`data_hash` seragam `67c190e262b6dde004d840d262ddcdf9`**.
- **Metrik utama, anggaran, & seed:** Metrik utama `val_macro_f1` beserta `val_acc`, anggaran komputasi
  `≤ 20 menit` CPU per run, konfigurasi akhir dijalankan pada **seed `1, 2, 3`** tanpa `--final`.

---

## Hasil

### 1. Tabel Komparasi Utama 3 Seed (`run_all.py --tanpa-baseline --seeds 1 2 3`)

Seluruh evaluasi pada validasi `P01` (`n_val = 12`, `n_test = 0`, `data_hash = 67c190e262b6dde004d840d262ddcdf9`).

| Model / Jalur | NIM / Folder | Params | `val_acc` (3 seed ± sb) | `val_macro_f1` (3 seed ± sb) | Durasi/run (s) | Ukuran Ekspor | Latensi CPU (1 sampel) |
|---|---|---:|---|---|---:|---:|---:|
| Baseline starter (Logistik) | `baseline` | — | `0.1667` *(seed 2026)* | `0.0476` | 2.0 | — | — |
| Conv1dAE | `ae` (123450026) | 75.564 | `0.2222 ± 0.0481` | `0.1535 ± 0.0227` | — | — | — |
| Non-DL (RF `N0`, 36 fitur) | `non-dl` | — | `0.1389 ± 0.0481` *(run_all)* | `0.0884 ± 0.0357` *(laporan 123450026: 0.0937 ± 0.0849)* | ~3.7 | — | — |
| **TL (`MobileNetV2` + Aug `C1`)** | `123450026` | ~2,39 M | `0.2500 ± 0.0833` | `0.2040 ± 0.0928` | ~18.0 | — | — |
| **CNN (`Multi-Scale Dilated` + GAP/GMP)** | `122450102` | `34.030` | `0.3611 ± 0.0962` | `0.3161 ± 0.0780` | ~10.3 | `167,79 KB` | `1,386 ms` |
| **RNN (`Patch-BiLSTM` 14 kanal)** | `123450066` | `44.710` | `0.4167 ± 0.0833` | `0.3593 ± 0.1063` | ~4.3 | `195,68 KB` | `1,851 ms` |
| **Transformer (`Patch-5 Encoder`)** | `123450001` | `69.510` | **`0.5000 ± 0.0833`** | **`0.4799 ± 0.1275`** *(laporan lokal: 0.4892 ± 0.1140)* | ~7.3 | `371,28 KB` | `9,736 ms` |

*Catatan teknis reproduksi:* pada eksekusi `run_all.py` di PyTorch `2.12.1+cpu`, seluruh metrik CNN (`0.3161`), RNN (`0.3593`), dan TL (`0.2040`) identik tepat dengan laporan anggota; `trf` seed 1/2/3 menghasilkan `[0.3397, 0.5111, 0.5889]` (vs `[0.3722, 0.4952, 0.6000]` pada run Rafi) dan `non-dl` menghasilkan `[0.1032, 0.1143, 0.0476]` (vs `[0.1917, 0.0476, 0.0417]` pada run Zahra) akibat perbedaan versi pustaka CPU, sementara `results/*/metrics.json` di repo dipertahankan sesuai hasil commit tiap pemilik jalur. Data uji (`test_acc`) belum diisi karena `--final` belum dijalankan.

### 2. Kelas yang Sering Tertukar (Fokus `duduk diam / mengetik / menulis` pada `P01`)

Matriks kebingungan akumulasi **3 seed** jalur **`rnn` (`123450066`, `3 × 12 = 36` prediksi pada `P01`)**:

| Asli \ Prediksi | `duduk diam` | `mengetik` | `menulis` | `berdiri` | `berjalan` | `mengambil` | F1 rata-rata |
|---|---:|---:|---:|---:|---:|---:|---:|
| `duduk diam` | **3** | 0 | 0 | 1 | 2 | 0 | `0.3889` |
| `mengetik` | 0 | **3** | 0 | 1 | 0 | 2 | `0.5556` |
| `menulis` | 1 | 0 | **2** | 1 | 0 | 2 | `0.3889` |
| `berdiri` | 1 | 0 | 0 | **2** | 3 | 0 | `0.1333` |
| `berjalan melintas` | 0 | 0 | 1 | 1 | **3** | 1 | `0.4111` |
| `mengambil barang` | 1 | 0 | 0 | 2 | 1 | **2** | `0.2778` |

Ringkasan kesalahan per model pada `P01`:
- **Fokus 3 kelas tangan meja (`duduk diam / mengetik / menulis`):** Pada uji diagnostik khusus 3 kelas tangan oleh CNN (`122450102`), pemisahan `duduk diam` (`0.7778`) dan `mengetik` (`0.6794`) mencapai `F1 = 0.6339 ± 0.2067` (`val_acc = 0.6667`). Pada 6 kelas penuh, `mengetik` terbaca baik pada `trf` (`0.800`), `tl` seed 1 (`1.000`), dan `rnn` (`0.556`), sedangkan `menulis` dan `duduk diam` sering tertukar satu sama lain atau ke `berdiri` (`trf`: `duduk diam = 0.400`, `menulis = 0.667`; `tl`: `menulis = 0.000` tertukar ke `duduk diam`).
- **Kelas tersulit lintas semua model:** `berdiri` (`rnn` `0.1333`, `cnn` `0.0952`, `trf` `0.400`), umumnya tertukar dengan `berjalan melintas` atau `duduk diam`.

### 3. Ringkasan Ablation Setiap Jalur (Variasi → `val_macro_f1`)

| Jalur (NIM) | Variasi Ablation | F1 Pembanding | F1 Akhir | Kesimpulan Singkat |
|---|---|---:|---:|---|
| **`rnn` (`123450066`)** | 1. Koreksi label `+2` (`K1`, 3 seed) vs baku (`S2`) | `0.1840 ± 0.0301` | **`0.3593 ± 0.1063`** | Sinyal IMU tidak bergeser `+2`. |
| *(Patch-BiLSTM)* | 2. Tanpa gerak `6` kanal (`A0`) vs `14` kanal (`+dx/dt`) | `0.3333 ± 0.0868` | **`0.3593 ± 0.1063`** | Turunan `dx/dt` membuka kelas `menulis` (`0→0.39`). |
| | 3. Tanpa patch (`A1`, `patch=1`) / `pool=last` (`A6`) vs `Patch-4 + meanmax` | `0.1866` / `0.2529` | **`0.3593 ± 0.1063`** | Kompresi `0,4 s` + `meanmax` hilangkan bias arah mundur. |
| **`cnn` (`122450102`)** | 1. Koreksi `+2` (`A1-3seed`) vs baku (`A0-3seed`) | `0.1165 ± 0.0487` | **`0.3161 ± 0.0780`** | Konfirmasi independen IMU tidak tergeser `+2`. |
| *(DilatedMS)* | 2. Augmentasi ringan `shift`/`jitter`/`scale` (`C1a–d`) vs tanpa aug (`C0`) | `0.1665–0.2675` | **`0.3161 ± 0.0780`** | Augmentasi merusak kelas statis `duduk diam`. |
| | 3. Tanpa regularisasi (`R0`) vs `drop=0.20, wd=5e-3` (`R2`) | `0.2136 ± 0.0310` | **`0.3161 ± 0.0780`** | `GAP+GMP` + regularisasi tekan varians `31%`. |
| **`trf` (`123450001`)** | 1. *Frame-wise* (`patch=1`) / `patch=10` vs `patch=5` | `0.340` / `0.291` | **`0.489 ± 0.114`** | *Patch* `0,5 s` (`20` token) naikkan F1 `+0.149`. |
| *(Patch Encoder)* | 2. +14 fitur turunan / augmentasi jitter+scale vs 6 fitur polos | `0.200` / `0.202–0.242` | **`0.340` (base)** | Self-attention 2-layer sensitif noise augmentasi/turunan. |
| **`tl` (`123450026`)** | 1. Resolusi `128×128` (`C2`) / *freeze all* (`C3`) vs `96×96 + aug` (`C1`, seed 1) | `0.1667` / `0.1528` | **`0.3111` (seed 1)** | Unfreeze 2 blok + aug STFT naikkan F1 seed 1 (`0.219→0.311`). |
| *(MobileNetV2)* | 2. Koreksi `+2` (`A1`, `n_val=10`) / filter `0`-IMU (`A2`) vs baku (`A0`) | `0.3333` / `0.1698` | `0.2194` (baku) | Tetap pakai protokol baku `72/12` agar setara tim. |
| **`non-dl` (`non-dl`)** | 1. Tanpa gerak `N0` (36 fitur) vs dengan gerak `N1` (96 fitur, seed 1) | `0.1032` (`N1`) | **`0.1917` (`N0`)** | Fitur gerak berlebih memperparah *overfit* RF pada `N=72`. |
| *(Random Forest)* | 2. Tanpa bobot kelas (`None`) vs `class_weight="balanced"` (seed 1) | `0.0476` | `0.1032` (`N1`) | Bobot kelas wajib mencegah kolaps ke satu kelas. |

---

## Analisis

- **Fakta (perubahan dari Sprint 1 ke Sprint 2):**
  1. Protokol dilengkapi sakelar `koreksi` dan `geser_label` di `src/protokol/data.py`, audit mutu `reports/mutu-data.md` (menemukan 4 baris rusak ESP32 dan 3 kondisi `0`-IMU `#13, #18, #29`), serta 6 uji `pytest`.
  2. Setelah penyempurnaan di Sprint 2, rata-rata `val_macro_f1` 3 seed meningkat di jalur DL utama: `rnn` (`0.0634 → 0.3593`), `cnn` (`0.2805 → 0.3161`), `trf` (`0.3402 → 0.4799` di `run_all.py` / `0.4892` lokal), dan `tl` (`0.2009 → 0.2040`), seluruhnya melampaui `non-dl` (`0.0884–0.0937`) dan `baseline` (`0.0476`).
- **Interpretasi:**
  1. Pada data sekuens IMU `100` frame dengan sampel latih sangat kecil (`72` sampel), merangkum beberapa frame berdekatan ke representasi lokal (`Conv1d` patch `0,4–0,5 s` pada `trf` dan `rnn`, atau *dilated multi-scale* + `GAP/GMP` pada `cnn`) menurunkan jumlah parameter bebas sekaligus mempertahankan struktur urutan pendek, sehingga lebih tahan *overfitting* lintas-partisipan daripada statistik global `non-dl` maupun jaringan sekuens penuh tanpa patch.
  2. Hasil terbalik terhadap asumsi non-DL di kunci berbasis kamera web: fitur statistik IMU mentah (mean, min, std) pada `Random Forest` sangat dipengaruhi perbedaan *offset* posisi sensor antar-partisipan (`P03–P08` vs `P01`), sedangkan arsitektur temporal bernormalisasi Z-score menangkap pola perubahan dinamisnya.
- **Dugaan:**
  - *Dugaan:* Aktivitas statis di depan meja (`duduk diam`, `berdiri`, `menulis`, `mengetik`) menghasilkan orientasi gravitasi IMU yang berimpit dan getaran halus di bawah resolusi `10 fps`, sehingga pemisahan lebih lanjut kemungkinan memerlukan fitur posisi/sudut sendi dari rekaman kamera beresolusi `≥ 10 fps` (`0,1 s`), bukan sekadar menaikkan kompleksitas model IMU.

---

## Rekomendasi

- **Jalur terpilih untuk purwarupa pencatat aktivitas (`B-min`):** **`trf` (`ModelTransformer` Patch-5, `123450001`)**.
  - **Alasan akurasi:** `val_macro_f1` rata-rata tertinggi di tim (`0.4799 ± 0.1275` pada `run_all.py` / `0.4892 ± 0.1140` lokal; `val_acc = 0.5000 ± 0.0833`), unggul signifikan di atas `rnn` (`0.3593`), `cnn` (`0.3161`), `tl` (`0.2040`), dan `non-dl` (`0.0884`).
  - **Alasan latensi:** `9,736 ms` rata-rata benchmark `200×` pada CPU laptop (`1,0–1,6 ms` pasca *warm-up* pada `inferensi.py`), jauh lebih cepat daripada jendela pembaruan aktivitas meja `2–10 s`.
  - **Alasan ukuran:** `371,28 KB` (`results/bmin/model_trf_s2.torchscript`) + `0,5 KB` (`norm_stats.json`), sangat ringan (`< 0,4 MB`) untuk dijalankan langsung pada laptop meja tanpa GPU. *(Format TorchScript `.torchscript` dipakai karena `onnx`/`onnxruntime` belum terpasang dan `*.pt` dikecualikan `.gitignore`.)*
- **Batas berlaku:**
  1. Validasi hanya bertumpu pada **1 partisipan (`P01`, `12` sampel)** sehingga simpangan baku antar-seed lebar (`±0.08–0.13`).
  2. Terdapat **3 kondisi `0`-IMU** (`#13, #18, #29`) pada data latih akibat 26 putus Wi-Fi ESP32 (`reports/mutu-data.md`).
  3. Rekaman kamera web hanya `2 s` (`613` bingkai) tanpa penduga pose, sehingga model hanya bergantung pada IMU.
  4. Berlaku pada domain kursi/meja pintar DSWorkbench Lab Sains Data ITERA; data uji (`P02`) **belum dievaluasi**.

---

## Pembagian Kerja

| Anggota | NIM | Jalur | Ablation yang Dikerjakan | Bagian Laporan yang Ditulis |
|---|---|---|---|---|
| Muhammad Aqil Ramadhan | `123450066` | `rnn` (Patch-BiLSTM) | Koreksi `+2`, fitur `dx/dt` 14 kanal, `patch` (`1/4/5`), `BiLSTM` vs `BiGRU`, `meanmax` vs `last`, dropout, augmentasi, filter `0`-IMU | `reports/individu/123450066.md`, `models/123450066/catatan.md`, `README.md`, `reports/tim.md`, `AI_LOG.md` (baris `123450066`) |
| Daris Samudra | `122450102` | `cnn` (DilatedMS) | Koreksi `+2`, augmentasi `C0/C1a–d`, arsitektur & regularisasi (`S1/R0–R2`), diagnostik 3 kelas tangan, filter `0`-IMU | `reports/individu/122450102.md`, `models/122450102/catatan.md`, `reports/mutu-data.md`, `src/protokol/PROTOKOL.md` |
| Rafi Diva Efangga | `123450001` | `trf` (Transformer) | Temporal patch (`1/5/10`), fitur turunan `14` kanal, augmentasi jitter+scale, CLS vs mean pooling, PE, dropout | `reports/individu/123450001.md`, `models/123450001/catatan.md` |
| Zahra Putri Salsabilla | `123450026` | `tl` (MobileNetV2) + `non-dl` (RF) | TL: koreksi `+2`, filter `0`-IMU, resolusi `96/128`, augmentasi, unfreeze; Non-DL: `N0` vs `N1` gerak, bobot kelas, RF vs SVM | `reports/individu/123450026.md`, `models/123450026/catatan.md`, `models/non-dl/catatan.md` |

Seluruh jalur (`cnn`, `rnn`, `trf`, `tl`, `non-dl`, `baseline`) tersedia, ter-merge di `main`, dan memiliki `data_hash` identik (`67c190e262b6dde004d840d262ddcdf9`). Jalur `ae` ditambahkan lewat PR #12 oleh Zahra Putri Salsabilla dengan hash yang sama. Angka AE berasal dari [catatan AE](../sprint/sprint-2/ae.md). Lihat [integrasi #29](integrasi-sprint-2.md) oleh Rafi Diva Efangga (123450001) untuk hasil pelatihan ulang seluruh jalur.
