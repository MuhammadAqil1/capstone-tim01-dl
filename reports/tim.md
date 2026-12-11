# Laporan tim — <Nama tim>

Satu dokumen bersama, enam bagian. Angka di bagian Hasil ditarik dari `results/*/metrics.json`
(tabel otomatis: `reports/hasil_komparasi.md` dari `python run_all.py`).

## Ringkasan
Apa yang dibandingkan, pada kasus apa, dan satu kalimat temuan utama.

## Protokol
Apa yang membuat perbandingan antar-model adil: split beku (seed 2026), metrik, anggaran
komputasi, jumlah seed, cara data uji dievaluasi (sekali, oleh siapa, kapan).

## Hasil
Tabel komparasi sementara Sprint 2 pada data validasi `P01` (`n_val = 12`, `n_test = 0`, `data_hash = 67c190e262b6dde004d840d262ddcdf9`), dengan pembanding non-DL sebagai batas bawah:

| Model / Jalur | NIM / Folder | `val_acc` (seed 3) | `val_macro_f1` (seed 3) | Rerata 3 Seed `val_macro_f1` ± sb | Peran |
|---|---|---|---|---|---|
| Baseline starter (Logistik) | `baseline` | 0.1667 | 0.0476 | — | Batas bawah starter |
| **Pembanding non-DL (RF `N0`)** | **`non-dl`** | 0.0833 | 0.0417 | **0.0937 ± 0.0849** | **Batas bawah non-DL tim** |
| RNN (LSTM Bidir) | `123450066` | 0.1667 | 0.0833 | — | Jalur RNN |
| TL (MobileNetV2 + Aug) | `123450026` | 0.1667 | 0.1481 | **0.2040 ± 0.0928** | Jalur TL |
| CNN (Multi-Scale Dilated) | `122450102` | 0.4167 | 0.3754 | — | Jalur CNN |
| Transformer (Patch Encoder) | `123450001` | 0.5833 | 0.6000 | — | Jalur Transformer |

> Angka akhir lengkap seluruh jalur akan dirakit ulang melalui `python run_all.py` dan dievaluasi pada data uji (`--final`) sekali pada sprint terakhir.

## Analisis
Mengapa hasilnya berbeda: penjelasan mekanistik yang diuji (bukan hanya "A lebih baik dari
B"); bedakan fakta eksperimen, interpretasi, dan dugaan.

## Rekomendasi
Model mana yang layak untuk anggaran komputasi ini, dengan alasan dari bukti dan batas
berlakunya.

## Pembagian kerja
| Anggota | NIM | Jalur | Tugas sampingan | Bagian laporan yang ditulis |
|---|---|---|---|---|

Komponen yang tidak tersedia (bila ada): siapa, mengapa, dan dampaknya pada komparasi.
