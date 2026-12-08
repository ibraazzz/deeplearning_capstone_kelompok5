# Perbandingan Model – Tim 05 Penilaian Postur Duduk

| Model | Val F1-Macro | Val Acc | Test F1-Macro | Test Acc | #Params | Waktu (s) |
|-------|:-----------:|:-------:|:-------------:|:--------:|:-------:|:---------:|
| 1D-CNN | 0.5676 | 0.6250 | 0.2467 | 0.3750 | 480389 | 0.4 |
| Random Forest | 0.5635 | 0.5833 | — | — | — | — |
| RNN (LSTM) | 0.5476 | 0.5625 | 0.5497 | 0.5625 | — | 0.4 |
| RNN (GRU) | 0.3556 | 0.4375 | 0.2994 | 0.4375 | — | 0.2 |
| Transformer | — | — | — | — | — | — |
| Autoencoder | — | — | — | — | — | — |

> *Metrik utama: F1-Score Macro (5 kelas postur duduk). Split per partisipan (subject-independent, seed=2026).*

## F1 per Kelas Postur

| Model | tegak | membungkuk | bersandar | condong ke kiri | condong ke kanan |
|-------|------|------|------|------|------|
| 1D-CNN | 0.000 | 0.500 | 0.000 | 0.400 | 0.333 |
| Random Forest | 0.667 | 0.727 | 0.667 | 0.667 | 0.667 |