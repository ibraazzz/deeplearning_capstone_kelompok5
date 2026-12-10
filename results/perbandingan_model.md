# Perbandingan Model – Tim 05 Penilaian Postur Duduk

| Model | Val F1-Macro | Val Acc | Test F1-Macro | Test Acc | #Params | Waktu (s) |
|-------|:-----------:|:-------:|:-------------:|:--------:|:-------:|:---------:|
| 1D-CNN | 0.8095 | 0.8125 | 0.8248 | 0.8125 | 215573 | 1.6 |
| Random Forest | 0.6133 | 0.6250 | 0.6788 | 0.6875 | — | 2.2 |
| RNN (LSTM) | — | — | — | — | — | — |
| Transformer | — | — | — | — | — | — |
| Autoencoder | — | — | — | — | — | — |

> *Metrik utama: F1-Score Macro (5 kelas postur duduk). Split per partisipan (subject-independent, seed=2026).*

## F1 per Kelas Postur

| Model | tegak | membungkuk | bersandar | condong ke kiri | condong ke kanan |
|-------|------|------|------|------|------|
| 1D-CNN | 0.800 | 0.800 | 1.000 | 0.667 | 0.857 |
| Random Forest | 0.667 | 0.727 | 0.667 | 0.667 | 0.667 |