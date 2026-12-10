## Ablation A0 vs A1 (Sprint 2)

Membandingkan pengaruh penyelarasan waktu terhadap klasifikasi postur menggunakan Autoencoder.

## Definisi eksperimen
- **A0:** frame kondisi k tanpa pergeseran. Satu detik pertama dibuang mengikuti protokol preprocessing tim, sehingga jendela yang dipakai adalah `[t_mulai + 1, t_selesai)`.
- **A1:** frame pada `[t_mulai + 17.5 detik, t_mulai + 21 detik)`, sesuai instruksi ablation.
- Label tetap label kondisi k.
- Split subject-independent menggunakan `split_indices.npz` yang sudah ada: train P04–P07 dan validation P02–P03. Test P01/P08 tidak dimuat atau dievaluasi.

## Pengolahan sekuens
Frame gagal ditangani dengan forward-fill sesuai preprocessing tim. Setiap jendela kemudian diinterpolasi secara temporal menjadi 70 frame agar sesuai input dan target rekonstruksi ModelAE. Karena A1 lebih pendek, upsampling ini mengubah resolusi temporal, bukan durasi pengamatan. Interpretasi hasil dibatasi pada perbandingan dua definisi jendela ini.

## Pengaturan model
ModelAE dan pengaturan training mengikuti `models/122450033/run.py`: AdamW (lr 1e-3, weight decay 1e-4), batch 8, maksimum 100 epoch, patience 20, cosine annealing, class weight dari train, dan loss `CrossEntropy + 0.5 * MSE`. Early stopping menggunakan validation Macro-F1.

## Hasil
Lihat `results/122450033/ablation_comparison.json`, `results/122450033/ablation_A0/`, dan `results/122450033/ablation_A1/`. Setiap eksperimen menyimpan `metrics_validation.json`, `pred_val.npy`, `y_val.npy`, `best_ae.pt`, `training_history.json`, dan `window_audit.csv`.

## Batasan
Ablation ini hanya satu seed dan hanya validation set. Hasilnya bersifat diagnostik untuk memilih konfigurasi; bukan estimasi performa final. Tidak ada evaluasi test.


## Ablation Analysis Sprint 2

### Tujuan
Eksperimen dilakukan untuk mengevaluasi pengaruh perbedaan jendela waktu pengambilan data terhadap performa klasifikasi postur menggunakan Autoencoder.

### Variasi eksperimen

- **A0:** Pengambilan frame pada kondisi k tanpa pergeseran. Satu detik pertama dibuang mengikuti protokol preprocessing tim.
- **A1:** Pengambilan frame pada interval 17,5–21 detik sejak awal kondisi k.
- Label kelas tetap menggunakan label kondisi k.
- Split data menggunakan pembagian subject-independent yang telah ditetapkan.
- Train: P04, P05, P06, dan P07.
- Validation: P02 dan P03.
- Test: P01 dan P08, tidak digunakan dalam eksperimen ablation.

### Konfigurasi pelatihan

- Model: Autoencoder.
- Optimizer: AdamW.
- Learning rate: 0,001.
- Weight decay: 0,0001.
- Batch size: 8.
- Maksimum epoch: 100.
- Patience: 20.
- Scheduler: Cosine Annealing.
- Loss: CrossEntropy Loss + 0,5 × Reconstruction Loss (MSE).
- Early stopping berdasarkan Validation Macro-F1.
- Panjang sekuens: 70 frame.
- Jika frame berjumlah minimal 70, dilakukan resampling.
- Jika frame kurang dari 70, dilakukan padding menggunakan frame terakhir.
- Normalisasi fitur XYZ dihitung berdasarkan data train.

### Hasil eksperimen

| Eksperimen | Seed | Accuracy | Validation Macro-F1 |
|---|---:|---:|---:|
| A0 | 1 | 0,3125 | 0,2600 |
| A1 | 1 | 0,9375 | 0,9378 |
| A1 | 2 | 0,9375 | 0,9314 |
| A1 | 3 | 1,0000 | 1,0000 |

A1 memperoleh rata-rata Validation Macro-F1 sebesar **0,9564 ± 0,0379** berdasarkan tiga seed. Hasil tersebut menunjukkan bahwa A1 memberikan performa validasi lebih tinggi dibandingkan A0 pada eksperimen yang dilakukan.

### Keputusan konfigurasi

A1 dipilih sebagai kandidat konfigurasi akhir berdasarkan hasil Validation Macro-F1 dari tiga seed. A0 digunakan sebagai eksperimen pembanding dengan satu seed.

### Batasan eksperimen

Eksperimen menggunakan 16 sampel validation yang berasal dari dua partisipan. Oleh karena itu, hasil belum dapat digeneralisasi sebagai performa pada seluruh populasi pengguna. Selain itu, jumlah seed A0 dan A1 berbeda sehingga perbandingan ini bersifat diagnostik. Evaluasi test tidak dilakukan pada tahap ablation.

### Lokasi hasil

Hasil eksperimen disimpan pada:

- `results/122450033/ablation_A0/`
- `results/122450033/ablation_A1/`
- `results/122450033/ablation_comparison.json`

Setiap folder seed memuat metrik validation, prediksi, label aktual, model terbaik, dan riwayat pelatihan.
