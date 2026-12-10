# Laporan Evaluasi Lokal Autoencoder

> Status: laporan lokal nonresmi, bukan metrics.json resmi Workbench.

- NIM: `122450033`
- Model: Autoencoder (AE)
- Evaluasi: Validation set
- Sumber split: `src.dataset_loader.get_numpy_splits()`
- Jumlah sampel validation: 16

## Hasil Evaluasi per Seed

| Seed | Jumlah Data | Accuracy | Macro-F1 |
|---:|---:|---:|---:|
| 1 | 16 | 0.9375 | 0.9314 |
| 2 | 16 | 0.9375 | 0.9429 |
| 3 | 16 | 0.8750 | 0.8743 |

## Ringkasan Hasil Tiga Seed

| Metrik | Rerata | Simpangan Baku Sampel |
|---|---:|---:|
| Accuracy | 0.9167 | 0.0361 |
| Macro-F1 | 0.9162 | 0.0367 |

## Batasan Evaluasi

- Evaluasi menggunakan validation set dari loader training AE.
- Laporan ini bukan hasil evaluator resmi Workbench.
- Data hash resmi tidak dihitung.
- Test set tidak dievaluasi.
