# Catatan Model 122450058 (RNN & Non-DL)

## Bagian 1: Deep Learning (RNN - LSTM & GRU)

### Alasan Optimizer
Optimizer yang digunakan adalah **Adam** (`torch.optim.Adam`). Alasannya:
- Adam cocok untuk data sekuensial (deret waktu) karena mampu menyesuaikan *learning rate* secara adaptif untuk setiap parameter.
- Pada data pose yang memiliki variasi fitur tinggi, Adam lebih stabil dan cepat konvergen dibandingkan SGD.
- Ditambahkan `weight_decay=1e-4` sebagai regularisasi L2 untuk mencegah *overfitting*.

### Regularisasi
Model ini menggunakan beberapa teknik regularisasi:
1. **Dropout** (0.3) di dalam layer LSTM/GRU dan sebelum layer *fully connected*.
2. **Weight Decay** (L2) sebesar `1e-4` pada optimizer Adam.
3. **Layer Normalization** (`nn.LayerNorm`) setelah output RNN untuk menstabilkan training.
4. **Early Stopping** dengan *patience* berdasarkan Validation F1-Macro.

### Pencarian Hyperparameter
| Hyperparameter | Nilai yang Dicoba | Nilai Terbaik |
| :--- | :--- | :--- |
| Hidden Size | 64, 128, 256 | **128** |
| Learning Rate | 1e-3, 5e-4, 1e-4 | **1e-3** |
| Batch Size | 16, 32, 64 | **32** |
| Dropout | 0.2, 0.3, 0.5 | **0.3** |
| Jumlah Layer | 1, 2, 3 | **2** |

### Ablation Study (1 Seed)
| Varian | Val Acc | Val F1-Macro | Kesimpulan Singkat |
| :--- | :--- | :--- | :--- |
| **A0** (Tanpa Geser) | 0.1875 | 0.1738 | Baseline tanpa koreksi label `k+2`. |
| **A1** (Dengan Geser) | 0.1875 | 0.1800 | Koreksi label `k+2` meningkatkan F1 sedikit. |
| **P0** (Pose Sequence) | 0.1875 | 0.1800 | Menggunakan data pose mentah (70x132). |
| **P1** (Fitur Statistik) | **0.5000** | **0.4522** | **Jauh lebih unggul.** Fitur statistik lebih mudah dipelajari RNN daripada pose mentah. |

### Konfigurasi Akhir RNN (3 Seed)
Berdasarkan hasil ablation, konfigurasi terbaik adalah **P1 (Fitur Statistik)**.
| Metrik | Nilai (Rata-rata 3 Seed) |
| :--- | :--- |
| **Val Accuracy** | 0.4791 (47.91%) |
| **Val F1-Macro** | 0.4381 (43.81%) |

---

## Bagian 2: Non-Deep Learning (Random Forest)

### Ablation Fitur (1 Seed)
| Varian | Val Acc | Val F1-Macro | Kesimpulan |
| :--- | :--- | :--- | :--- |
| **Pose Mentah (Flattened)** | **0.8125** | **0.8148** | **Jauh lebih unggul.** Random Forest sangat kuat menangani data pose mentah (9240 fitur). |
| Fitur Statistik | 0.6250 | 0.6133 | Performa lebih rendah, informasi spasial hilang. |

### Konfigurasi Akhir Non-DL (3 Seed)
Menggunakan konfigurasi terbaik (**Pose Mentah**).
| Metrik | Nilai (Rata-rata 3 Seed) |
| :--- | :--- |
| **Val Accuracy** | 0.5833 (58.33%) |
| **Val F1-Macro** | 0.5635 (56.35%) |

**Catatan Akhir:** Random Forest terbukti menjadi **batas bawah (baseline)** yang sangat kuat. Model Deep Learning (RNN) harus bisa melampaui angka ini. Sesuai instruksi Sprint 2, data uji (test set) **tidak dievaluasi**.