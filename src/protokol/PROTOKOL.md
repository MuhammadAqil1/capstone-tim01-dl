# Protokol evaluasi tim — Tim 01 Pengenalan Aktivitas Meja

Diisi Penjaga Data & Evaluasi pada Sprint 0, digabung ke `main` lewat *pull request* yang
disetujui pembimbing, lalu **dibekukan**. Perubahan setelah itu hanya lewat *pull request*
baru yang disetujui pembimbing.

| Butir | Isi |
|---|---|
| Kasus (dari kartu Kasus tim) | Pengenalan aktivitas di depan meja (Pilar Gerak) |
| Sumber dataset | DSWorkbench kartu Data meja — sesi `sesi-20261116-142449` + rekaman web 2 s |
| Jenis tugas (`TUGAS`) | klasifikasi |
| Target / label | 6 kelas aktivitas: duduk diam, mengetik, menulis, berdiri, berjalan melintas, mengambil barang dari kotak |
| Jumlah partisipan | 8 (P01–P08), masing-masing = 1 blok eksperimen |
| Ukuran data latih / validasi / uji | (diisi setelah data diunduh dan split dijalankan) |
| Cara split | Per partisipan: 6 partisipan latih, 1 validasi, 1 uji — `split.indeks` seed 2026 pada indeks partisipan untuk menentukan pembagian |
| Metrik utama untuk komparasi | macro-F1 |
| Koreksi label isyarat | Aktivitas terlihat dua kondisi kemudian di dalam blok — label digeser −2 kondisi dalam setiap blok partisipan |
| Praproses yang sama untuk semua model | Potong tiap kondisi berdasarkan timestamp, buang 1 s awal (delay isyarat), normalisasi statistik data latih, padding/truncate ke panjang sekuens tetap |
| Jumlah fitur | 99 (33 landmark pose × 3 koordinat) |
| Anggaran komputasi per run | ≤ 20 menit CPU laptop |
| Evaluasi data uji | sekali, oleh Penjaga Data, pada sprint terakhir (`--final`) |
| `data_hash` saat dibekukan | (diisi setelah baseline dijalankan — dari `results/baseline/metrics.json`) |

Disetujui pembimbing pada: (tautan *pull request*)
