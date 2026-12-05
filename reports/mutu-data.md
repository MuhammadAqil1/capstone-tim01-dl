# Ringkasan Pemeriksaan Mutu Data & Catatan Sesi — Tim 01 (Tugas T-5)

Dokumen ini disusun agar **dapat ditinjau langsung di GitHub tanpa membuka data mentah** (`data/sesi-20261116-142449/` dan `data/tim01_web-20261116-142455-6139/` yang dikecualikan dari repositori demi privasi partisipan). Seluruh angka di bawah dapat direproduksi pada salinan data lokal dengan menjalankan `python sprint/sprint-1/periksa_mutu.py`.

---

## 1. Penyelarasan Tanggal T-5 & Catatan Aktivitas Pemeriksaan

| Butir | Keterangan |
|---|---|
| **Tugas Backlog** | **T-5**: Terima data sesi meja, `MANIFEST.json`, dan pemeriksaan mutu |
| **Penyelarasan Tanggal Slot** | Judul awal di papan tugas tertulis `(10 Nov)` (tanggal tentatif sebelum pengambilan data). **Slot perekaman aktual Tim 01 terlaksana pada Senin, 16 November 2026 pukul 14:24:49 – 14:45:06 WIB** (sesi komputer meja `sesi-20261116-142449` pada host `sditera-civ`, didampingi rekaman web `tim01_web-20261116-142455-6139` pukul 14:24:55 WIB). |
| **Tanggal Unduh & `MANIFEST.json`** | **28 November 2026** — berkas `imu.csv` dan `label.csv` didaftarkan ke `data/MANIFEST.json`, pemuat beku `src/protokol/data.py` diselesaikan, dan baseline dijalankan oleh Penjaga Data (`123450066`). |
| **Tanggal Pemeriksaan Mutu & Audit Hash** | **5 Desember 2026** — pemeriksaan menyeluruh atas catatan sesi (`LEMBAR_SESI_TIM_01.csv`, `log.txt`, `manifest.json`, `rekam-web.json`), jumlah kondisi (`96/96`), daftar kondisi/baris bermasalah beserta alasan pengecualiannya, serta audit kesamaan `data_hash` seluruh model anggota tim oleh **Daris Samudra (`122450102`)**. |

---

## 2. Pemeriksaan Catatan Sesi & Integritas Berkas

Catatan sesi lengkap telah diisikan ke [`LEMBAR_SESI_TIM_01.csv`](../LEMBAR_SESI_TIM_01.csv) dan rencana eksperimen diselaraskan di [`rencana/t01-aktivitas-meja.yaml`](../rencana/t01-aktivitas-meja.yaml).

### 2.1 Verifikasi SHA-256 Berkas Sesi (terhadap `sesi-20261116-142449/manifest.json`)

| Berkas | Ukuran Aktual (byte) | Ukuran di `manifest.json` | SHA-256 Cocok | Keterangan |
|---|---:|---:|:---:|---|
| `imu.csv` | 12.498.277 | 12.498.277 | ✅ Ya | Berkas utama yang di-hash `data/MANIFEST.json` |
| `label.csv` | 9.394 | 9.394 | ✅ Ya | Berkas utama yang di-hash `data/MANIFEST.json` |
| `aktuator.csv` | 9.903 | 9.903 | ✅ Ya | Log aktuator meja |
| `daya.csv` | 4.813.439 | 4.813.439 | ✅ Ya | Log daya kipas 5V |
| `digital.csv` | 28 | 28 | ✅ Ya | Hanya header |
| `lingkungan.csv` | 26.397 | 26.397 | ✅ Ya | Suhu 24,0–25,9 °C; lux 197,5–234,2 |
| `rencana.yaml` | 1.012 | 1.012 | ✅ Ya | `sidik_susunan: 5a72ef05b9eaeac2` |
| `log.txt` | 6.826 | 6.723 | ⚠️ Beda 103 B | Dua baris penutup sesi (`kondisi 96/96 selesai` & `Selesai...`) tertulis setelah hash manifest dibentuk |

### 2.2 Temuan Catatan Log Sesi (`log.txt` & `rekam-web.json`)

- **Sinkronisasi waktu & konfigurasi**: `log.txt` (80 baris) mencatat jam ESP32 tersinkron (`RTT 36,6 ms`), fase bersiap `0,5 s` sebelum tiap isyarat, dan jendela kondisi tetap `10 s`.
- **Gangguan koneksi sensor meja**: Wi-Fi ESP32 (`tcp://192.168.1.102:3333`) tercatat **putus dan tersambung ulang 26 kali** sepanjang sesi, disertai **2 pesan `antrean perintah penuh`** (Blok 2 `P06` dan Blok 5 `P08`).
- **Rekaman web kamera (`tim01_web-20261116-142455-6139`)**: Kamera `NYK NEMESIS (0bda:5825)`, resolusi `640x480`, merekam **613 bingkai JPEG** dengan selang median **2000 ms** (rencana awal 100 ms; 0 celah > 3 s, celah maks `2,06 s`). Jam rekaman web disamakan ke jam server (`ketelitian ±88,7 ms`).

---

## 3. Pemeriksaan Jumlah Kondisi & Kelengkapan Split

| Pemeriksaan | Hasil Aktual | Harapan / Kontrak | Status |
|---|---|---|---|
| Total kondisi di `label.csv` | **96 kondisi** | 96 (8 partisipan × 6 aktivitas × 2 ulangan) | ✅ Lengkap |
| Kondisi per partisipan | **12** per partisipan (`P01`–`P08` masing-masing 12) | 12 masing-masing | ✅ Seimbang |
| Kondisi per aktivitas | **16** per aktivitas (semua 6 aktivitas masing-masing 16) | 16 masing-masing | ✅ Seimbang |
| Urutan blok eksperimen | Blok 1–8: `P03 → P06 → P05 → P04 → P08 → P02 → P07 → P01` | 8 blok | ✅ Terverifikasi |
| Durasi per kondisi | min `10,0002 s`, median `10,0006 s`, maks `10,0015 s` | 10,0 s | ✅ Konsisten |
| Jeda dalam blok / antarblok | Dalam blok `0,5011–0,7388 s`; antarblok `19,63–35,51 s` | Jeda 0,5 s | ✅ Terverifikasi |
| Split beku (`seed=2026`) | Latih **72** (`P03–P08`), Validasi **12** (`P01`), Uji **12** (`P02`) | 6 / 1 / 1 partisipan | ✅ Terverifikasi |

---

## 4. Kondisi dan Baris Data yang Dikeluarkan serta Alasan Pengecualiannya

### 4.1 Baris Rusak pada `imu.csv` yang Dikeluarkan saat Pemuatan (4 baris)

Dari **235.815 baris** pada `imu.csv`, sebanyak **235.811 baris valid** dan **4 baris dikeluarkan (dilewati)** oleh `src/protokol/data.py` (`_baca_imu()`):

| Baris CSV | Blok / Waktu | Penyebab | Alasan Pengecualian |
|---:|---|---|---|
| 16493 | `t_host=1794814028.0681` | Kolom `gz` berisi `'-6# antrean perintah penuh'` | Pesan log ESP32 tercampur ke nilai numerik giroskop; gagal parsing `float` |
| 22921 | `t_host=1794814178.6360` | Kolom `imu` berisi `'# antrean perintah penuh'`, `ax..gz` kosong | Baris log ESP32 masuk ke stream CSV tanpa data sensor |
| 22977 | `t_host=1794814179.5079` | Kolom `gy` berisi `'# antrean perintah penuh'`, `gz` kosong | Pesan log ESP32 memotong kolom giroskop |
| 23663 | `t_host=1794814251.7257` | Kolom `gz` berisi `'-6# antrean perintah penuh'` | Pesan log ESP32 tercampur ke nilai numerik giroskop; gagal parsing `float` |

Catatan tambahan: ditemukan 24 transisi timestamp mundur (`dt < 0`) pada `imu.csv`, namun hasil pemotongan jendela kondisi menggunakan `np.searchsorted` pada `src/protokol/data.py` telah diverifikasi **identik 100% (0 perbedaan dari 96 kondisi)** dibanding pemfilteran rentang `[t_mulai, t_selesai]`.

### 4.2 Kondisi dengan Sampel IMU Kosong (`0` sampel) dan Sangat Rendah (`<100` sampel)

Akibat **26 kali putus Wi-Fi ESP32** pada saat perekaman, **10 kondisi** mengalami kehilangan paket IMU (median normal adalah **2.114,5 sampel/kondisi** pada ~380 Hz):

| No Kondisi | Blok | Partisipan | Split | Aktivitas | Waktu Mulai (`mulai_iso`) | Sampel IMU | Kategori & Status Penanganan Sprint 1 |
|---:|---:|---|---|---|---|---:|---|
| **#13** | 2 | `P06` | Latih | `duduk diam` | `2026-11-16T14:27:59.060` | **0** | **Kosong total (0 sampel)** — Wi-Fi ESP32 putus; oleh `data.py` beku diisi vektor nol `[100, 6]` |
| **#18** | 2 | `P06` | Latih | `berdiri` | `2026-11-16T14:28:51.809` | **0** | **Kosong total (0 sampel)** — Wi-Fi ESP32 putus; oleh `data.py` beku diisi vektor nol `[100, 6]` |
| **#29** | 3 | `P05` | Latih | `mengambil barang dari kotak` | `2026-11-16T14:31:11.187` | **0** | **Kosong total (0 sampel)** — Wi-Fi ESP32 putus; oleh `data.py` beku diisi vektor nol `[100, 6]` |
| #21 | 2 | `P06` | Latih | `duduk diam` | `2026-11-16T14:29:23.316` | 67 | Sampel sangat kurang (<100) akibat putus Wi-Fi; tetap di-resample ke 100 frame |
| #24 | 2 | `P06` | Latih | `menulis` | `2026-11-16T14:29:54.822` | 4 | Sampel sangat kurang (<100) akibat putus Wi-Fi; tetap di-resample ke 100 frame |
| #25 | 3 | `P05` | Latih | `berjalan melintas` | `2026-11-16T14:30:29.178` | 95 | Sampel sangat kurang (<100) akibat putus Wi-Fi; tetap di-resample ke 100 frame |
| #30 | 3 | `P05` | Latih | `menulis` | `2026-11-16T14:31:21.689` | 72 | Sampel sangat kurang (<100) akibat putus Wi-Fi; tetap di-resample ke 100 frame |
| #31 | 3 | `P05` | Latih | `duduk diam` | `2026-11-16T14:31:32.192` | 42 | Sampel sangat kurang (<100) akibat putus Wi-Fi; tetap di-resample ke 100 frame |
| #35 | 3 | `P05` | Latih | `mengetik` | `2026-11-16T14:32:14.200` | 40 | Sampel sangat kurang (<100) akibat putus Wi-Fi; tetap di-resample ke 100 frame |
| #61 | 6 | `P02` | Uji | `berjalan melintas` | `2026-11-16T14:37:58.368` | 9 | Sampel sangat kurang (<100) akibat putus Wi-Fi di awal Blok 6 (data uji belum dievaluasi) |

**Penjelasan & Alasan Pengecualian:**
- **Pada Sprint 1 (protokol IMU beku di `src/protokol/data.py`)**: seluruh 96 kondisi dipertahankan agar kontrak jumlah sampel (`72 latih / 12 validasi / 12 uji`) konsisten di seluruh tim, dengan pengecualian tingkat baris berupa **4 baris `imu.csv` rusak** di atas. Data validasi **`P01` bersih 100%** (12/12 kondisi lengkap, min `1.883` – maks `4.000` sampel/kondisi, median `3.186`), sehingga evaluasi validasi Sprint 1 tidak tercemar data kosong.
- **Rekomendasi pengecualian untuk Sprint 2**: apabila tim tetap memakai data IMU sesi ini, **3 kondisi `0` sampel IMU (`#13, #18, #29`)** dan kondisi `<100` sampel (terutama `#24` dan `#61` yang hanya 4–9 sampel) layak **dikeluarkan** lewat revisi protokol atau diganti dengan perekaman ulang / fitur pose kamera.

### 4.3 Kondisi yang Dikeluarkan pada Modalitas Kamera Web (16 kondisi batas blok)

Sebagai catatan mutu lintas-modalitas untuk rekaman web `tim01_web-20261116-142455-6139` (613 bingkai @ 2000 ms):
- Pada rekaman kamera, isyarat dibaca terlambat `+2 kondisi`, sehingga apabila klip kamera digunakan, **16 kondisi (2 kondisi terakhir di tiap 8 blok partisipan: `#11–12` P03, `#23–24` P06, `#35–36` P05, `#47–48` P04, `#59–60` P08, `#71–72` P02, `#83–84` P07, `#95–96` P01)** **harus dikeluarkan** karena jendela waktu +20–28 s menyeberangi jeda antarblok (`19,6–35,5 s`) masuk ke partisipan berikutnya (tersisa **80 kondisi**).
- Karena `src/protokol/data.py` tim pada Sprint 1 memilih modalitas **IMU**, ke-16 kondisi tersebut tidak dibuang di pemuat IMU, namun dicatat lengkap sebagai referensi keputusan Sprint 2.

---

## 5. Verifikasi Kesamaan `data_hash` Seluruh Tim

`data_hash` dihitung deterministik oleh `src/common/manifest.py` (`SHA-256` berkas `imu.csv` dan `label.csv` pada `data/MANIFEST.json` + `split:2026`). Nilai baku tim adalah **`67c190e262b6dde004d840d262ddcdf9`**.

Pemeriksaan seluruh berkas `results/*/metrics.json` yang ter-commit di repositori:

| Berkas Hasil | NIM / Peran | Jalur Model | Seed | `n_val` | `data_hash` | Status |
|---|---|---|---:|---:|---|---|
| `results/baseline/metrics.json` | Baseline Starter | `baseline` | 2026 | 12 | `67c190e262b6dde004d840d262ddcdf9` | ✅ Sama |
| `results/non-dl/metrics.json` | Non-DL (RF) | `non-dl` | 3 | 12 | `67c190e262b6dde004d840d262ddcdf9` | ✅ Sama |
| `results/122450102/metrics.json` | 122450102 (Daris) | `cnn` | 3 | 12 | `67c190e262b6dde004d840d262ddcdf9` | ✅ Sama |
| `results/123450066/metrics.json` | 123450066 (Aqil) | `rnn` | 3 | 12 | `67c190e262b6dde004d840d262ddcdf9` | ✅ Sama |
| `results/123450001/metrics.json` | 123450001 (Rafi) | `trf` | 3 | 12 | `67c190e262b6dde004d840d262ddcdf9` | ✅ Sama |
| `results/123450026/metrics.json` | 123450026 | `tl` | 3 | 12 | `67c190e262b6dde004d840d262ddcdf9` | ✅ Sama |

**Kesimpulan audit hash**: Seluruh **6/6 berkas hasil** di `results/` menggunakan dataset, praproses, dan split identik (`67c190e262b6dde004d840d262ddcdf9`, `n_val = 12` pada `P01`).
