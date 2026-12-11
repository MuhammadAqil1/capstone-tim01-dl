# Protokol evaluasi tim — Tim 01 Pengenalan Aktivitas Meja

Diisi Penjaga Data & Evaluasi pada Sprint 0, dibekukan untuk komparasi Sprint 1, dan
diperbarui dokumentasi serta sakelar koreksi/pengujiannya pada Sprint 2 dengan menjaga
kompatibilitas `data_hash` seluruh jalur tim.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Pengenalan aktivitas di depan meja (Pilar Gerak) |
| Sumber dataset | DSWorkbench kartu Data meja — sesi `sesi-20261116-142449` (16 Nov 2026, 14:24–14:45 WIB) + rekaman web kamera 2 s `tim01_web-20261116-142455-6139` |
| Jenis tugas (`TUGAS`) | klasifikasi (6 kelas) |
| Target / label | 6 kelas aktivitas: `duduk diam`, `mengetik`, `menulis`, `berdiri`, `berjalan melintas`, `mengambil barang dari kotak` |
| Jumlah partisipan | 8 (`P01`–`P08`), masing-masing = 1 blok eksperimen (12 kondisi/partisipan = 96 kondisi total) |
| Ukuran data latih / validasi / uji | **72 / 12 / 12** sekuens IMU (6 partisipan latih `P03–P08`, 1 validasi `P01`, 1 uji `P02`) |
| Cara split | Per partisipan (`src.common.split.indeks`, `seed=2026` pada indeks 8 partisipan) — tidak ada partisipan yang muncul di dua split sekaligus |
| Metrik utama untuk komparasi | `val_macro_f1` (dilaporkan sebagai rerata ± SD dari 3 seed), beserta `val_acc` |
| Koreksi label isyarat & filter mutu | Lihat bagian **Protokol Sprint 2 & Perubahan dari Sprint 1** di bawah serta `reports/mutu-data.md` |
| Praproses yang sama untuk semua model | Lewati 4 baris rusak `imu.csv` (log ESP32), potong tiap kondisi berdasarkan `t_mulai_host`/`t_selesai_host` di `label.csv`, resample IMU ke 10 fps (`100` frame/kondisi), normalisasi Z-score dari statistik data latih |
| Jumlah fitur | 6 (IMU: `ax, ay, az, gx, gy, gz`), bentuk masukan `[N, 100, 6]` |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji | Sekali, oleh Penjaga Data, pada sprint terakhir (`--final`). **Belum disentuh di Sprint 1–2 (`n_test = 0`).** |
| `data_hash` baku tim | **`67c190e262b6dde004d840d262ddcdf9`** (terverifikasi identik pada seluruh `results/*/metrics.json`) |

---

## Protokol Sprint 2 & Perubahan dari Sprint 1

### 1. Ringkasan Perubahan dari Sprint 1 ke Sprint 2

| Aspek | Sprint 1 | Sprint 2 |
|---|---|---|
| Kelengkapan metadata protokol | Tanggal slot & `data_hash` masih placeholder | Selaras slot aktual **16 Nov 2026**, ukuran split **72/12/12**, dan `data_hash = 67c190e262b6dde004d840d262ddcdf9` |
| Dokumentasi mutu & pengecualian | Belum ada laporan mutu tanpa data mentah | Ditambahkan `reports/mutu-data.md`, `LEMBAR_SESI_TIM_01.csv`, dan audit `sprint/sprint-1/periksa_mutu.py` |
| Sakelar koreksi di `src/protokol/data.py` | Hanya `muat()` baku | Ditambahkan sakelar satu-panggilan: `muat(koreksi=False|True)`, `geser_label=0|2`, `filter_kosong=False|True`, dan `saring_kondisi_berurutan()` anti lintas-blok |
| Contoh inferensi & B-min | Belum tersedia | Ditambahkan `data.contoh_inferensi()` dan utilitas ekspor/latensi B-min (`sprint/sprint-2/cek_bmin_dan_inferensi.py`) |
| Pengujian otomatis (`pytest`) | Tidak ada folder `tests/` | Ditambahkan `tests/test_protokol.py` (uji pemotong, batas blok, disjoint partisipan, sakelar koreksi, `data_hash`) |

### 2. Penjelasan Koreksi Label (+2), Filter `0`-IMU, dan Uji Mutu

1. **Uji geser label (`+2 kondisi`) antar-modalitas (bukan penalaan melingkar):**
   - Pada dokumen mutu dan kunci modalitas **kamera web** (`tim01_web-20261116-142455-6139`, selang 2 s, 613 bingkai), peserta terlihat bergerak terlambat `+2 kondisi` terhadap sorotan kartu web (`d = 25,0 s`), sehingga modalitas kamera membuang 2 label terakhir tiap partisipan (`16` kondisi, tersisa `80` kondisi / `20` label validasi pada 2 partisipan).
   - Namun pada **jalur utama tim yang memakai sensor IMU** (`data/MANIFEST.json`: `imu.csv` + `label.csv`), kami menguji sakelar `geser_label=2` (`60 latih / 10 val`, membuang 2 kondisi akhir per blok via `saring_kondisi_berurutan`) vs `geser_label=0` (`72 / 12`) pada CNN Sprint 2: `geser_label=0` mencatat F1 `0.3161 ± 0.0780`, sedangkan `geser_label=2` jatuh ke `0.1165 ± 0.0487` (di bawah acak `0.1667`). Hal ini membuktikan bahwa jendela `t_mulai_host`–`t_selesai_host` pada `imu.csv` sudah selaras tanpa pergeseran `+2`.
   - Oleh karena itu, **`muat()` baku tetap menggunakan `geser_label=0` dan `data_hash` yang sama (`67c190e262b6dde004d840d262ddcdf9`)** untuk semua anggota, sementara sakelar `muat(geser_label=2)` disediakan langsung di `src/protokol/data.py` agar setiap jalur dapat menjalankan ablation sebelum vs sesudah koreksi dengan satu sakelar.
2. **Filter baris rusak & kondisi `0`-IMU (`reports/mutu-data.md`):**
   - **4 baris rusak `imu.csv`** (baris 16493, 22921, 22977, 23663 yang tercampur log ESP32 `# antrean perintah penuh`) selalu dilewati di `_baca_imu()`.
   - **3 kondisi `0`-IMU** (`#13`, `#18` pada `P06`; `#29` pada `P05`) dan **7 kondisi `<100` sampel** terjadi akibat 26 putus Wi-Fi ESP32. Pada `muat()` baku, 96 kondisi dipertahankan (`0`-IMU terisi vektor nol; validasi `P01` bersih 12/12). Sakelar `muat(koreksi=True)` menyaring 3 kondisi `0`-IMU tersebut (`69 / 12 / 12`); uji pada CNN menunjukkan F1 `0.3037` vs `0.3161` tanpa filter (masih seimbang dalam batas varians 12 sampel validasi).
3. **Batas data Sprint 1 apa adanya:**
   - Tidak ada pengambilan data ulang pada Sprint 2. Kamera hanya merekam tiap `2 s` (bukan `0,1 s`), penduga pose belum tersedia, dan split validasi IMU hanya `1` partisipan (`P01`, `12` sampel). Batas ini wajib ditulis eksplisit dalam laporan setiap jalur.
