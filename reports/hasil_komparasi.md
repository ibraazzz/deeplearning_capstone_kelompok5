# Hasil Komparasi

Tabel berikut merangkum metrik validasi dari pengujian pipeline terakhir. Nilai `val_acc` dan `val_macro_f1` merupakan hasil pada data validasi, bukan hasil pada data uji.

| NIM | Model | Seed | val_acc | val_macro_f1 | test_acc | Durasi (s) | Perangkat |
|---|---|---:|---:|---:|---:|---:|---|
| baseline | MLP dosen | 1 | 0.1875 | 0.0632 | — | 0.1 | CPU laptop |
| 122450033 | AE | 1 | 0.9375 | 0.9314 | — | 2.8 | CPU laptop |
| 122450033 | AE | 2 | 0.9375 | 0.9429 | — | 2.8 | CPU laptop |
| 122450033 | AE | 3 | 0.8750 | 0.8743 | — | 2.4 | CPU laptop |
| 122450058 | RNN | 1 | 0.5000 | 0.4522 | — | 3.9 | CPU laptop |
| 122450058 | RNN | 2 | 0.4375 | 0.4078 | — | 4.0 | CPU laptop |
| 122450058 | RNN | 3 | 0.5000 | 0.4775 | — | 3.9 | CPU laptop |
| 122450100 | CNN | 1 | 0.2500 | 0.1667 | — | 6.4 | CPU laptop |
| 122450100 | CNN | 2 | 0.1875 | 0.0632 | — | 6.3 | CPU laptop |
| 122450100 | CNN | 3 | 0.1250 | 0.0444 | — | 6.2 | CPU laptop |
| 123450119 | Transformer | 1 | 0.8750 | 0.8692 | — | 4.4 | CPU laptop |
| 123450119 | Transformer | 2 | 0.7500 | 0.7314 | — | — | CPU laptop |
| 123450119 | Transformer | 3 | 0.8125 | 0.8076 | — | — | CPU laptop |

## Status Pengujian

- Jumlah kelompok model dengan hasil tercatat: 5 (Baseline, AE, RNN, CNN, dan Transformer).
- Jumlah proses gagal pada eksekusi pipeline terakhir: 0.
- Jumlah seed: Baseline 1 seed; AE, RNN, CNN, dan Transformer masing-masing 3 seed.

## Catatan

1. Kolom `test_acc` ditandai `—` karena nilai metrik pengujian data test tidak tersedia pada keluaran yang dirangkum.
2. Nilai Transformer seed 2 dan seed 3 mengikuti ringkasan keluaran terminal pada pengujian terakhir. Durasi untuk kedua seed tersebut tidak dicantumkan karena belum tersedia pada ringkasan yang digunakan.
3. Nilai metrik merupakan hasil validasi dan tidak boleh ditafsirkan sebagai performa pada data test.
4. Perbandingan antarmodel perlu mempertimbangkan kesamaan pembagian data, prosedur evaluasi, dan konfigurasi eksperimen. Tabel ini merangkum keluaran pipeline dan belum membuktikan seluruh artefak serta konfigurasi telah tervalidasi secara independen.