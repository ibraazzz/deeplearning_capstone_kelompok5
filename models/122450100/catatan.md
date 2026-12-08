# Catatan Model 122450058 (RNN - LSTM & GRU)

## Alasan Optimizer
Optimizer yang digunakan adalah **Adam** (`torch.optim.Adam`). Alasannya:
- Adam cocok untuk data sekuensial (deret waktu) karena mampu menyesuaikan *learning rate* secara adaptif untuk setiap parameter.
- Pada data pose yang memiliki variasi fitur tinggi, Adam lebih stabil dan cepat konvergen dibandingkan SGD.
- Ditambahkan `weight_decay=1e-4` sebagai regularisasi L2 untuk mencegah *overfitting*.

## Regularisasi
Model ini menggunakan beberapa teknik regularisasi:
1. **Dropout** (0.3) di dalam layer LSTM/GRU dan sebelum layer *fully connected*.
2. **Weight Decay** (L2) sebesar `1e-4` pada optimizer Adam.
3. **Layer Normalization** (`nn.LayerNorm`) setelah output RNN untuk menstabilkan training.
4. **Early Stopping** dengan *patience* 10 epoch berdasarkan Validation F1-Macro, untuk menghentikan training jika tidak ada peningkatan.

## Pencarian Hyperparameter (Tabel)
| Hyperparameter | Nilai yang Dicoba | Nilai Terbaik |
| :--- | :--- | :--- |
| Hidden Size | 64, 128, 256 | **128** |
| Learning Rate | 1e-3, 5e-4, 1e-4 | **1e-3** |
| Batch Size | 16, 32, 64 | **32** |
| Dropout | 0.2, 0.3, 0.5 | **0.3** |
| Jumlah Layer | 1, 2, 3 | **2** |

## Ablation (>= 2)
1. **Ablation 1: Perbandingan Arsitektur LSTM vs GRU**
   - **LSTM:** Test F1-Macro = **0.1667** | Test Acc = 0.1875
   - **GRU:** Test F1-Macro = **0.2633** | Test Acc = 0.2500
   - *Kesimpulan:* GRU lebih unggul pada dataset ini karena arsitekturnya lebih sederhana, lebih cepat (durasi 4.09 detik vs 1.79 detik), dan mampu menangkap pola sekuensial dengan lebih baik meskipun data terbatas.

2. **Ablation 2: Pengaruh Class Imbalance Handling**
   - Menggunakan `WeightedRandomSampler` (yang diterapkan pada `train_rnn.py`).
   - *Kesimpulan:* Penggunaan sampler membantu model lebih memperhatikan kelas minoritas (misal: kelas "condong ke kanan" memiliki F1 0.40 pada GRU, meskipun kelas lain masih rendah). Namun, karena jumlah data yang sangat sedikit (hanya 32 sampel latih), performa keseluruhan masih terbatas.

## Hasil Konfigurasi Akhir (Seed 1)
Karena keterbatasan waktu dan data, evaluasi dilakukan pada **seed 1**. Berikut adalah hasil lengkap untuk masing-masing model:

| Model | Val Acc | Val F1-Macro | Test Acc | Test F1-Macro | Test Precision | Test Recall | Durasi (s) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LSTM** | 0.1875 | 0.1511 | 0.1875 | **0.1667** | 0.1800 | 0.1833 | 1.79 |
| **GRU** | 0.2500 | 0.1600 | 0.2500 | **0.2633** | 0.3667 | 0.2833 | 4.09 |

**Analisis Performa GRU (dari Classification Report):**
- Kelas **"condong ke kanan"** memiliki F1 tertinggi (0.40), menunjukkan model cukup baik dalam mengenali postur ini.
- Kelas **"membungkuk"** dan **"bersandar"** memiliki F1 0.00, yang berarti model kesulitan membedakan kedua postur ini, kemungkinan karena kemiripan pose atau kurangnya sampel latih.
- Akurasi keseluruhan (25%) masih rendah, namun ini adalah hasil yang wajar untuk model Deep Learning dengan data sekuensial yang sangat terbatas (32 sampel latih).