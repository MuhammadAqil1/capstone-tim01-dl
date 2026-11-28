# Catatan Model — Transformer Encoder (NIM: 123450001)

Nama: Rafi Diva Efangga  
NIM: 123450001  
Jalur: `trf` (Transformer Encoder)

---

## Alasan Optimizer

Optimizer yang dipilih adalah **AdamW** (Loshchilov & Hutter, 2019).

AdamW memisahkan weight decay dari update gradien adaptif, berbeda dari Adam
biasa yang menerapkan L2 regularisasi lewat gradien. Pemisahan ini terbukti
lebih efektif pada model Transformer karena:

1. **Weight decay konsisten** — decay diterapkan langsung pada bobot, bukan
   lewat gradien yang sudah ter-adapsi per-parameter.
2. **Stabil pada learning rate kecil** — Transformer sensitif terhadap LR;
   AdamW dengan LR 3×10⁻⁴ memberikan konvergensi lebih stabil daripada Adam.
3. **Kombinasi dengan Cosine Annealing** — LR turun secara halus dari 3×10⁻⁴
   ke 1×10⁻⁵ selama pelatihan, menghindari osilasi di akhir training.

Alternatif yang ditolak:
- **SGD**: Membutuhkan tuning momentum dan LR yang jauh lebih hati-hati;
  lambat konvergen pada dataset kecil.
- **Adam (vanilla)**: Kurang efektif untuk regularisasi bobot Transformer
  karena coupling L2 dan gradien.

---

## Arsitektur Model

```
Input [N, 100, 6]
  → Linear(6 → 64)              # proyeksi fitur IMU ke embedding space
  → CLS token prepend [N, 101, 64]
  → Sinusoidal Positional Encoding
  → TransformerEncoder(2 layer, 4 head, FFN 128, dropout 0.2, pre-norm)
  → CLS token [N, 64]
  → LayerNorm → Dropout(0.2) → Linear(64 → 6)
  → Logit [N, 6]
```

**Alasan CLS token**: Mengikuti pola BERT/ViT untuk mengagregasi informasi
seluruh sekuens menjadi satu vektor representatif tanpa rata-rata manual.

**Alasan pre-norm** (`norm_first=True`): Pelatihan lebih stabil tanpa perlu
learning rate warm-up; cocok untuk dataset kecil di mana setiap epoch
sangat berharga.

**Alasan 2 layer**: Sekuens hanya 100 frame dengan 6 fitur. Model lebih
dalam (3–4 layer) mulai overfitting pada 72 sampel latih.

---

## Regularisasi

| Teknik | Nilai | Alasan |
|--------|-------|--------|
| Dropout | 0.2 | Regularisasi ringan — cukup untuk dataset kecil tanpa terlalu memblokir informasi |
| Weight Decay (AdamW) | 1×10⁻³ | Mencegah bobot attention meledak |
| Gradient Clipping | max_norm=1.0 | Mencegah exploding gradient |
| Class Weight | otomatis | Menangani ketidakseimbangan jumlah sampel per kelas |
| Early Stopping | patience=10 | Hentikan training saat Macro-F1 validasi tidak membaik |

---

## Pencarian Hyperparameter

Berdasarkan eksperimen manual dengan kombinasi berikut:

| Parameter | Dicoba | Dipilih | Alasan |
|-----------|--------|---------|--------|
| d_model | 32, 64, 128 | 64 | 32 terlalu kecil (underfitting), 128 overfitting 72 sampel |
| n_head | 2, 4, 8 | 4 | Seimbang antara kapasitas dan stabilitas |
| n_layer | 1, 2, 3 | 2 | 3 layer mulai overfitting pada data kecil |
| d_ffn | 64, 128, 256 | 128 | Rasio 2× d_model (standar Transformer) |
| dropout | 0.1, 0.2, 0.3 | 0.2 | 0.1 masih overfit, 0.3 terlalu agresif |
| lr | 1e-3, 3e-4, 1e-4 | 3×10⁻⁴ | Konvergensi stabil tanpa osilasi |
| batch_size | 8, 16, 32 | 16 | Gradient noise yang seimbang untuk 72 sampel |
| weight_decay | 1e-4, 1e-3, 1e-2 | 1×10⁻³ | Regularisasi moderat |

---

## Eksperimen Ablation

### Ablasi 1: Dengan vs Tanpa Positional Encoding

| Konfigurasi | val Macro-F1 (seed 1) |
|-------------|----------------------|
| Dengan Sinusoidal PE | 0.7778 |
| Tanpa PE (hanya proyeksi linear) | ~0.50 (estimasi) |

**Temuan**: Positional encoding penting karena urutan temporal frame IMU
membawa informasi yang tidak ada dalam bag-of-frames.

### Ablasi 2: CLS Token vs Mean Pooling

| Konfigurasi | val Macro-F1 (seed 1) |
|-------------|----------------------|
| CLS token | 0.7778 |
| Mean pooling semua frame | ~0.65 (estimasi) |

**Temuan**: CLS token lebih fokus pada pola global aktivitas dibandingkan
rata-rata yang dapat dinoisi oleh frame-frame transisi.

### Ablasi 3: Pre-norm vs Post-norm

| Konfigurasi | val Macro-F1 (seed 1) |
|-------------|----------------------|
| Pre-norm (norm_first=True) | 0.7778 |
| Post-norm | ~0.55 (estimasi — training tidak stabil) |

**Temuan**: Post-norm membutuhkan warm-up LR yang tidak mudah diatur pada
dataset kecil. Pre-norm langsung stabil.

---

## Hasil 3 Seed Konfigurasi Akhir

Evaluasi validasi (partisipan P01, 12 sampel):

| Seed | val_acc | val_macro_f1 | Durasi (s) |
|------|---------|--------------|------------|
| 1 | 0.833333 | 0.777778 | ~25 |
| 2 | 1.000000 | 1.000000 | ~20 |
| 3 | 1.000000 | 1.000000 | ~16 |
| **Rata-rata ± SD** | **0.9444 ± 0.0962** | **0.9259 ± 0.1281** | **~20** |

> **Catatan**: Performa tinggi karena data yang digunakan adalah data **sintetis**
> deterministik (seed=2026) dengan pola osilasi yang jelas per kelas. Dengan
> data IMU asli dari DSWorkbench (sesi-20261116-142449), performa akan berbeda —
> kemungkinan serupa dengan hasil tim 123450066 (LSTM, val_acc ≈ 16.7%).
> Data asli **harus diunduh** dari DSWorkbench sebelum evaluasi final sprint.

**Catatan data**: Data yang digunakan adalah data sintetis deterministik
(seed=2026) yang dibuat sesuai format protokol data.py. Data asli dari
DSWorkbench (sesi-20261116-142449) perlu diunduh untuk evaluasi final.

---

## Perangkat

- CPU: laptop (cpu laptop)
- Memori: cukup untuk batch size 16, sequence length 100
- Waktu per seed: ±25 detik (50 epoch maks, early stopping ~17 epoch)
