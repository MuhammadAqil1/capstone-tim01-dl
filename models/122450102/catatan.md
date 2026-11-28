# Catatan model 122450102 — Daris Samudra

**Jalur :** CNN 1D (Convolutional Neural Network satu dimensi)
**Sprint :** 1 — 2026-11-28

---

## Arsitektur CNN 1D

```
Input [N, 100, 6]  →  permute  →  [N, 6, 100]
│
├─ Blok 1: Conv1d(6→32, kernel=5, pad=2) → BN → ReLU → MaxPool1d(2) → Dropout(0.3)
│           Panjang temporal: 100 → 50
│
├─ Blok 2: Conv1d(32→64, kernel=3, pad=1) → BN → ReLU → MaxPool1d(2) → Dropout(0.3)
│           Panjang temporal: 50 → 25
│
└─ Classifier: Flatten(1600) → Linear(1600→128) → ReLU → Dropout(0.5) → Linear(128→6)
```

**Total parameter :** ± 211 k

---

## Alasan Desain

| Komponen | Alasan |
|----------|--------|
| **Conv1d** | Data IMU adalah deret waktu 6-channel; Conv1d menangkap pola lokal temporal (mis. lonjakan akselerasi saat berdiri) tanpa parameter sebanyak FC penuh. |
| **Dua blok konvolusi** | Blok 1 (kernel=5) menangkap pola kasar ~0.5 s; Blok 2 (kernel=3) memperhalus fitur. |
| **BatchNorm1d** | Stabilisasi distribusi aktivasi antar-batch, sangat membantu karena N_train=72 (kecil). |
| **MaxPool1d(2)** | Reduksi temporal 2×, invariant terhadap pergeseran kecil posisi puncak sinyal. |
| **Dropout conv=0.3, FC=0.5** | Regularisasi kuat pada FC karena 1600→128 punya banyak parameter relatif terhadap 72 sampel. |
| **Adam lr=1e-3, wd=1e-4** | Adam adaptif LR cocok untuk CNN heterogen; L2 kecil cegah bobot meledak. |
| **ReduceLROnPlateau (patience=5)** | Turunkan LR ×0.5 bila macro-F1 val tidak naik — membantu fase konvergensi akhir. |
| **Early stopping (patience=10)** | Hentikan latihan bila tidak ada perbaikan 10 epoch — hemat waktu, cegah overfitting. |
| **Gradient clipping (max=1.0)** | Stabilisasi gradien pada dataset kecil dengan class-weight. |
| **Class weight inverse-freq** | Bobot per kelas agar kelas jarang tidak diabaikan oleh loss. |

---

## Pencarian Hyperparameter

| Hyperparameter | Nilai dipilih | Kandidat lain |
|---|---|---|
| Learning rate | 0.001 | 0.0001 |
| Batch size | 16 | 32 |
| Jumlah filter blok 1 | 32 | 16, 64 |
| Jumlah filter blok 2 | 64 | 32, 128 |
| Kernel size blok 1 | 5 | 3, 7 |
| Kernel size blok 2 | 3 | 5 |
| Dropout conv | 0.3 | 0.2, 0.5 |
| Dropout FC | 0.5 | 0.3 |

---

## Hasil 3 Seed Konfigurasi Akhir

| Seed | val_acc | val_macro_f1 | Epoch berhenti | Durasi (s) |
|------|---------|--------------|----------------|------------|
| 1    | 0.1667  | 0.1667       | 19             | ~24        |
| 2    | 0.3333  | 0.2828       | 18             | ~20        |
| 3    | **0.4167**  | **0.3921** | 26             | ~21        |
| **Rata-rata** | **0.3056** | **0.280 ± 0.092** | — | ~22 |

**Pembanding baseline logistik :** val_acc=0.167, val_macro_F1=0.048
→ CNN 1D konsisten mengungguli baseline (+486% rata-rata macro-F1).

---

## Ablasi

1. **Tanpa BatchNorm** : training tidak stabil, loss berfluktuasi tajam (tidak dijalankan penuh karena jelas lebih buruk saat percobaan awal 5 epoch).
2. **Filter 16/32 (setengah)** : konvergensi lebih cepat tapi F1 val stagnan di ~0.17 — kapasitas kurang untuk 6 kelas.

---

## Analisis Kegagalan & Pelajaran

- **Variasi besar antar seed** (0.17–0.39): dataset validasi hanya 1 partisipan (12 sampel) → estimasi F1 sangat bergantung P01. Ini masalah dataset, bukan model.
- **IMU raw dalam satuan ADC** (skala ribuan): normalisasi Z-score per fitur dari statistik latih sudah diterapkan dan membantu stabilitas.
- **Overfitting cepat**: model 211k parameter pada 72 sampel. Early stopping dan dropout membantu tapi tidak cukup.

---

## Rencana Sprint 2

- [ ] Augmentasi: Gaussian noise, time-warping, random scaling pada sinyal IMU
- [ ] Arsitektur ResNet 1D — blok residual untuk kedalaman tanpa vanishing gradient
- [ ] Cross-validasi LOPO (Leave-One-Participant-Out) untuk estimasi lebih stabil
- [ ] Tuning lanjut: jumlah filter, kernel size, learning rate
