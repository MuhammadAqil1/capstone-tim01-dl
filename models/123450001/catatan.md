# Catatan Model — Transformer Encoder (NIM: 123450001)

Nama: Rafi Diva Efangga | Jalur: `trf`

## Alasan optimizer

**AdamW** (lr 3e-4, weight decay 1e-3) + CosineAnnealingLR (ke 1e-5). AdamW memisahkan
weight decay dari update gradien adaptif sehingga regularisasi bobot Transformer lebih
konsisten dibanding Adam+L2. Alternatif ditolak: SGD (lambat konvergen & sensitif LR pada
data kecil), Adam biasa (L2 terikat gradien).

## Arsitektur

```
Input [N,100,6] -> Linear(6->64) -> prepend CLS -> Sinusoidal PE
 -> TransformerEncoder(2 layer, 4 head, FFN 128, dropout 0.2, pre-norm)
 -> CLS -> LayerNorm -> Dropout -> Linear(64->6)
```

Normalisasi z-score per fitur dari data latih. CLS token mengagregasi seluruh sekuens;
pre-norm lebih stabil tanpa warm-up; 2 layer cukup untuk 100 frame dan 72 sampel latih.

## Regularisasi

| Teknik | Nilai |
|---|---|
| Dropout | 0.2 |
| Weight decay | 1e-3 |
| Gradient clipping | max_norm 1.0 |
| Class weight | otomatis dari frekuensi kelas |
| Early stopping | patience 10 (Macro-F1 val) |

## Pencarian hyperparameter

Konfigurasi di `HIPER` dalam `run.py` dipilih berdasarkan prior untuk dataset kecil
(d_model 64, 2 layer, dropout 0.2, lr 3e-4, batch 16). **Pencarian sistematis (grid)
belum dijalankan**; kandidat yang direncanakan: lr {1e-4,3e-4,5e-4}, dropout {0.1,0.2,0.3},
d_model {64,128}, layer {2,3}, patch temporal {5,10,20}.

## Ablation

Belum dijalankan pada sprint ini. Rencana (data asli, 3 seed): (1) dengan vs tanpa
positional encoding, (2) CLS vs mean pooling, (3) dengan vs tanpa dropout.
Tidak ada angka ablation dilaporkan karena belum ada hasil terukur.

## Hasil 3 seed (data asli sesi-20261116-142449)

Validasi P01 (12 sampel); `data_hash` 67c190e262b6dde004d840d262ddcdf9 (sama dengan tim).

| Seed | val_acc | val_macro_f1 | Durasi (s) |
|---|---|---|---|
| 1 | 0.333333 | 0.193939 | 23.5 |
| 2 | 0.333333 | 0.177778 | 59.8 |
| 3 | 0.250000 | 0.162393 | 20.2 |
| **Rata-rata ± SD** | **0.3056 ± 0.0481** | **0.1780 ± 0.0158** | **~34.5** |

Acak 6 kelas = 0.1667. Hasil sedikit di atas acak namun lemah: 72 sampel latih (12/kelas),
IMU mentah tanpa fitur turunan, dan validasi hanya 12 sampel sehingga sangat berisik.
Ukuran ONNX dan latensi inferensi belum diukur. Perangkat: CPU laptop.
