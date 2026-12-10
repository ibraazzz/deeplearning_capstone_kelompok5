# LAPORAN HASIL PEKERJAAN INTEGRATOR

### 1. Pendahuluan

Pekerjaan integrator pada Sprint 2 bertujuan mengintegrasikan hasil pengembangan model dari setiap anggota tim ke dalam repositori utama. Proses integrasi mencakup pemeriksaan struktur direktori, sinkronisasi perubahan, pengujian pipeline model, pemeriksaan keluaran evaluasi, serta penyusunan dokumentasi hasil komparasi.

Repositori utama yang digunakan adalah `deeplearning_capstone_kelompok5`. Seluruh perubahan integrasi diarahkan ke branch `main`.

### 2. Proses Integrasi

Tahapan pekerjaan integrator yang telah dilakukan meliputi:

1. **Pemeriksaan branch dan Pull Request.** Memeriksa perubahan dari branch anggota tim dan memastikan perubahan yang diperlukan telah digabungkan ke branch utama.
2. **Sinkronisasi repositori.** Memperbarui branch lokal `main` menggunakan perintah `git pull --ff-only origin main`.
3. **Pemeriksaan struktur hasil.** Mengidentifikasi direktori model dan hasil evaluasi pada folder `models/` dan `results/`.
4. **Penyesuaian pipeline integrasi.** Memperbaiki pemanggilan baseline pada `run_all.py` agar menggunakan modul `src.common.baseline`.
5. **Penanganan proses pengujian.** Menyesuaikan `run_all.py` agar proses model lain tetap dijalankan ketika salah satu proses mengalami kegagalan.
6. **Penyelarasan data split.** Menyesuaikan `src/protokol/data.py` agar menggunakan indeks pembagian data resmi dari `data/processed/split_indices.npz`, yaitu 32 data latih, 16 data validasi, dan 16 data uji.
7. **Pemeriksaan keluaran evaluasi.** Memastikan hasil evaluasi dapat dibaca dari berkas metrik yang dihasilkan model.
8. **Penyusunan dokumentasi.** Menyusun hasil komparasi model dalam `reports/hasil_komparasi.md` dan laporan pekerjaan integrator ini.

### 3. Hasil Pengujian Model

Pengujian pipeline dijalankan menggunakan perintah `python run_all.py --seeds 1 2 3`.

Berdasarkan keluaran terminal, seluruh proses model yang dijalankan selesai tanpa proses gagal. Ringkasan nilai validation accuracy dan validation macro-F1 adalah sebagai berikut.

| Model | Seed | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|---:|
| Baseline MLP | 1 | 0.1875 | 0.0632 |
| Autoencoder (AE) | 1 | 0.9375 | 0.9314 |
| Autoencoder (AE) | 2 | 0.9375 | 0.9429 |
| Autoencoder (AE) | 3 | 0.8750 | 0.8743 |
| RNN (LSTM) | 1 | 0.5000 | 0.4522 |
| RNN (LSTM) | 2 | 0.4375 | 0.4078 |
| RNN (LSTM) | 3 | 0.5000 | 0.4775 |
| CNN | 1 | 0.2500 | 0.1667 |
| CNN | 2 | 0.1875 | 0.0632 |
| CNN | 3 | 0.1250 | 0.0444 |
| Transformer | 1 | 0.8750 | 0.8692 |
| Transformer | 2 | 0.7500 | 0.7314 |
| Transformer | 3 | 0.8125 | 0.8076 |

Nilai tersebut merupakan metrik validasi, bukan metrik pengujian pada data test.

### 4. Hasil Pekerjaan Autoencoder

Pada proses integrasi terakhir, model Autoencoder berhasil dijalankan untuk tiga seed. Setiap proses menghasilkan keluaran evaluasi yang dapat dibaca oleh pipeline, termasuk berkas metrik.

Kendala evaluasi Autoencoder yang sebelumnya muncul akibat ketidaksesuaian jumlah prediksi dan label validasi telah teratasi setelah penyelarasan data split menggunakan indeks resmi.

Nilai validation accuracy Autoencoder untuk seed 1, 2, dan 3 masing-masing sebesar 0.9375, 0.9375, dan 0.8750. Sementara itu, nilai validation macro-F1 masing-masing sebesar 0.9314, 0.9429, dan 0.8743.

### 5. Kendala dan Status Pengujian

Beberapa catatan dari proses integrasi adalah sebagai berikut:

1. **Pengujian otomatis:** Perintah `python -m pytest -q` sebelumnya tidak menemukan pengujian yang dapat dijalankan (`no tests ran`). Oleh karena itu, keberhasilan menjalankan pipeline tidak dapat dianggap sebagai pengganti pengujian unit.
2. **Modul protokol:** Perintah `python -m src.protokol.mutu` dan `python -m src.protokol.analisis` sebelumnya belum dapat dijalankan karena modul tersebut tidak ditemukan pada repositori.
3. **Evaluasi Autoencoder dan RNN:** Kendala ketidaksesuaian jumlah prediksi validasi dengan jumlah label telah ditangani melalui penggunaan indeks split resmi. Pada pengujian pipeline terakhir, proses AE dan RNN selesai dan metrik validasinya tercatat.
4. **Metrik data uji:** Nilai `test_acc` belum tersedia pada tabel komparasi sehingga ditandai dengan `—`.
5. **Interpretasi hasil:** Keberhasilan proses eksekusi menunjukkan bahwa pipeline dapat menjalankan proses model dan membaca keluaran metrik. Hal ini tidak dengan sendirinya membuktikan seluruh artefak dan konfigurasi telah tervalidasi secara menyeluruh.

### 6. Kesimpulan

Pekerjaan integrator telah mencakup sinkronisasi repositori, pemeriksaan struktur hasil, penyesuaian pipeline, penyelarasan data split, pelaksanaan pipeline multi-model, serta pembaruan dokumentasi komparasi.

Pada pengujian terakhir menggunakan `python run_all.py --seeds 1 2 3`, terminal melaporkan tidak ada proses yang gagal. Secara khusus, model Autoencoder yang sebelumnya mengalami kendala evaluasi telah berhasil dijalankan untuk tiga seed dan menghasilkan metrik validasi.

Meskipun demikian, hasil pada data test dan pengujian otomatis masih perlu dibedakan dari keberhasilan eksekusi pipeline. Oleh karena itu, laporan ini menyatakan keberhasilan pelaksanaan pipeline berdasarkan log yang tersedia, bukan klaim bahwa seluruh kriteria pengujian Sprint 2 telah terpenuhi.

Laporan ini disusun berdasarkan keluaran terminal dan artefak yang tersedia pada saat pembaruan dokumentasi.