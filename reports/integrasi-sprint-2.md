# Integrasi Sprint 2 · Tugas #29

**Rafi Diva Efangga (123450001)** · Tim 01 · Deep Learning · Repository Integrator · 12 Desember 2026

## Ruang lingkup

Basis pemeriksaan adalah `origin/main` pada `095e7d1` di [repository tim](https://github.com/MuhammadAqil1/capstone-tim01-dl). Setelah fetch, main lokal berada di `4820d6d`. Pekerjaan dilakukan di cabang terpisah. Beberapa cabang anggota memiliki riwayat berbeda dari main. Audit ini memeriksa berkas yang sudah masuk main.

Nama dan NIM dicocokkan dengan [tabel tim](tim.md), laporan individu dan folder model.

| Anggota | Bukti implementasi | Peran |
|---|---|---|
| Daris Samudra | [122450102](../models/122450102/run.py) | CNN multiskala dan protokol |
| Rafi Diva Efangga | [123450001](../models/123450001/run.py) | Transformer Encoder Patch-5 dan integrasi #29 |
| Zahra Putri Salsabilla | [123450026](../models/123450026/run.py), [RF](../models/non-dl/run.py), [AE](../sprint/sprint-2/ae.md) | Transfer learning dan Random Forest. Implementasi AE pada 5ac9466, penanggung jawab sementara sesuai catatan AE |
| Muhammad Aqil Ramadhan | [123450066](../models/123450066/run.py), [ekspor](../sprint/sprint-2/ekspor_bmin_tim.py) | Patch-BiLSTM dan purwarupa B-min |

## Cara mengulang

Gunakan [panduan README](../README.md#reproduksi--pengujian) di klon baru yang memuat perbaikan #29. Versi awal 095e7d1 memanggil modul baseline_mlp yang tidak tersedia. Runner kini memanggil regresi logistik starter dengan seed 2026 dan menulis `reports/komparasi_lokal.md`. Salin tabel itu setelah pelatihan karena run berikutnya menggantinya. Berkas metrik dan prediksi masing-masing model berisi seed terakhir.

Pengujian menggunakan klon resmi terpisah dengan perubahan runner dan tes lokal, Python 3.12.5 Windows, NumPy 2.5.2, torch 2.14.0+cpu, torchvision 0.29.0+cpu, scikit-learn 1.9.0 dan pytest 9.2.0. Pustaka ML menggunakan instalasi yang tersedia, pytest dipasang ke direktori terpisah. Instalasi seluruh paket dari nol belum diuji. Variabel lingkungan PYTHONUTF8 dan OMP_NUM_THREADS bernilai 1.

1. Klon awal tanpa data menghasilkan 4 tes lulus dan 2 dilewati. Setelah dua CSV sesi disalin secara lokal, 6 tes protokol lulus.
2. Jalankan `python run_all.py --seeds 1 2 3`. Baseline dan 18 pelatihan selesai. Lihat [seluruh skor per seed](reproduksi-29.md).
3. Jalankan `python -m pytest -q`. Dengan tes integrasi, 20 tes lulus pada artefak asli dan hasil pelatihan ulang. Tujuh pasang prediksi dan metrik cocok dalam toleransi 0,000001. Hash seragam `67c190e262b6dde004d840d262ddcdf9`, n_val 12 dan n_test 0.
4. Inferensi TorchScript pada indeks 0, 1, 2, 4 dan 5 menghasilkan 2 prediksi benar sesuai contoh README. Cuplikan ini hanya memeriksa fungsi inferensi.

## Interpretasi

TRF mencapai F1-makro 0,3722, 0,4952 dan 0,6000 pada P01, sesuai catatan Rafi. Rerata 0,4892 masih tertinggi. CNN, RNN, TL, AE dan RF menunjukkan variasi terhadap laporan sebelumnya. Contohnya, rerata CNN berubah dari 0,3161 menjadi sekitar 0,2429. Penyebab selisih belum diisolasi. Hash yang sama memeriksa kesamaan data dan parameter split, tanpa menjamin pelatihan identik.

Validasi hanya melibatkan satu partisipan dengan 12 sampel. Pertahankan P02 untuk evaluasi akhir. Draf portofolio perlu ditinjau tim sebelum publikasi, termasuk kelengkapan log AI masing-masing anggota.
