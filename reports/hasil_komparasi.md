# Hasil komparasi historis sebelum PR #12

[Hasil reproduksi termasuk AE](reproduksi-29.md)

| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |
|---|---|---|---|---|---|---|---|
| baseline | regresi logistik | 2026 | 0.1667 | 0.0476 | — | 2 | cpu laptop |
| 122450102 | cnn | 1 | 0.2500 | 0.2278 | nan | 16 | cpu laptop |
| 122450102 | cnn | 2 | 0.4167 | 0.3452 | nan | 8 | cpu laptop |
| 122450102 | cnn | 3 | 0.4167 | 0.3754 | nan | 7 | cpu laptop |
| 123450001 | trf | 1 | 0.4167 | 0.3397 | nan | 9 | cpu laptop |
| 123450001 | trf | 2 | 0.5000 | 0.5111 | nan | 7 | cpu laptop |
| 123450001 | trf | 3 | 0.5833 | 0.5889 | nan | 6 | cpu laptop |
| 123450026 | tl | 1 | 0.3333 | 0.3111 | nan | 22 | cpu laptop |
| 123450026 | tl | 2 | 0.2500 | 0.1528 | nan | 18 | cpu laptop |
| 123450026 | tl | 3 | 0.1667 | 0.1481 | nan | 14 | cpu laptop |
| 123450066 | rnn | 1 | 0.4167 | 0.3444 | nan | 5 | cpu laptop |
| 123450066 | rnn | 2 | 0.5000 | 0.4722 | nan | 4 | cpu laptop |
| 123450066 | rnn | 3 | 0.3333 | 0.2611 | nan | 4 | cpu laptop |
| non-dl | non-dl | 1 | 0.1667 | 0.1032 | nan | 7 | cpu laptop |
| non-dl | non-dl | 2 | 0.1667 | 0.1143 | nan | 2 | cpu laptop |
| non-dl | non-dl | 3 | 0.0833 | 0.0476 | nan | 2 | cpu laptop |
