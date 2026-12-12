# AI_LOG — Tim 01 (Pengenalan Aktivitas di Depan Meja)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, Antigravity, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-28 | 123450066 | Antigravity | Implementasi loader IMU `src/protokol/data.py` & model awal LSTM `models/123450066/run.py` | Menyesuaikan pemuatan data kamera menjadi sensor IMU 6-axis (`sesi-20261116-142449`), memperbaiki bug `IndexError` parser CSV akibat log ESP32 sebelum `append`, dan menambah normalisasi statistik data latih saja |
| 2026-12-11 | 123450066 | Antigravity | Penyempurnaan `Patch-BiLSTM` Sprint 2, skrip ablation `sprint2_experimen.py`, dan ekspor `B-min` (`ekspor_bmin_tim.py`, `inferensi.py`) | Mengganti pooling akhir yang awalnya bias hanya `output[:, -1, :]` ke `meanmax` + *patch* `Conv1d(k=4, s=4)` 14 kanal (`dx/dt`), memilih ekstensi `.torchscript` (karena `onnx` belum terpasang & `*.pt` di-ignore `.gitignore`), dan menonaktifkan `check_trace` dengan verifikasi selisih numerik `2.4e-7` |
| 2026-12-12 | 123450066 | Antigravity | Penyusunan laporan tim (`reports/tim.md`) dan `README.md` dari hasil `run_all.py` | Memverifikasi selisih hasil `run_all.py` vs run lokal anggota, menambahkan matriks kebingungan & tabel ablation seluruh jalur, serta memisahkan fakta, interpretasi, dan dugaan |
| — | 122450102 | *(isi oleh 122450102)* | *(isi oleh Daris Samudra atau tulis "Tidak memakai AI")* | *(isi apa yang diubah dari keluarannya)* |
| 2026-12-12 | Rafi Diva Efangga (123450001) | OpenAI Codex CLI | Integrasi #29, runner, pengujian, pelatihan ulang dan dokumentasi | Codex memisahkan laporan reproduksi dari hasil asli dan memeriksa prediksi memakai evaluator tim. Revisi manual mahasiswa belum tercatat. |
| — | 123450026 | *(isi oleh 123450026)* | *(isi oleh Zahra Putri Salsabilla atau tulis "Tidak memakai AI")* | *(isi apa yang diubah dari keluarannya)* |
