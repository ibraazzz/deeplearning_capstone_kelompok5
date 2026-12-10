# LAPORAN HASIL PEKERJAAN INTEGRATOR
## Capstone Deep Learning Tim 13

### 1. Pendahuluan

Pekerjaan integrator pada Sprint 2 bertujuan mengintegrasikan hasil pengembangan model dari setiap anggota tim ke dalam repositori utama. Proses integrasi mencakup pemeriksaan struktur direktori, penggabungan perubahan melalui Pull Request (PR), pengujian model, serta penyusunan dokumentasi hasil komparasi.

Repositori utama yang digunakan adalah `deeplearning_capstone_kelompok5`. Seluruh hasil integrasi diarahkan ke branch `main`.

### 2. Proses Integrasi

Tahapan pekerjaan integrator yang telah dilakukan meliputi:

1. **Pemeriksaan branch dan Pull Request.** Memeriksa perubahan dari branch anggota tim dan memastikan PR yang tersedia telah berstatus merged.
2. **Sinkronisasi repositori.** Memperbarui branch lokal `main` menggunakan perintah `git pull --ff-only origin main`.
3. **Pemeriksaan struktur hasil.** Mengidentifikasi direktori model dan hasil evaluasi pada folder `models/` dan `results/`.
4. **Pengujian model.** Menjalankan model yang tersedia untuk memperoleh hasil evaluasi dan memeriksa keluaran berupa `metrics.json`.
5. **Penyusunan dokumentasi.** Menyusun hasil komparasi model dalam `reports/hasil_komparasi.md` serta laporan pekerjaan integrator ini.

### 3. Hasil Pengujian Model

Pengujian dilakukan terhadap model yang tersedia pada repositori. Ringkasan hasil pengujian yang berhasil diperoleh adalah sebagai berikut.

| Model | Seed | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|---:|
| CNN | 1 | 0.307692 | 0.261538 |
| Transformer | 1 | 0.923077 | 0.920000 |
| Transformer | 2 | 0.923077 | 0.937778 |
| Transformer | 3 | 0.923077 | 0.937778 |

Hasil pengujian Autoencoder dan RNN juga menghasilkan keluaran pelatihan, tetapi proses evaluasi belum seluruhnya berhasil diselesaikan karena terdapat ketidaksesuaian jumlah prediksi validasi dengan jumlah label yang digunakan oleh modul evaluasi.

Pada pengujian Autoencoder, salah satu konfigurasi ablation A1 menghasilkan nilai validation accuracy sebesar 0.9375, 0.9375, dan 1.0000 untuk tiga seed. Nilai tersebut merupakan hasil validasi konfigurasi ablation dan tidak disamakan dengan hasil evaluasi akhir model.

### 4. Hasil Komparasi

Dokumentasi komparasi model disimpan pada:

`reports/hasil_komparasi.md`

Dokumen tersebut memuat hasil pengujian yang tersedia, nilai metrik per seed, serta ringkasan nilai rata-rata dan standar deviasi untuk konfigurasi yang memiliki hasil pengujian berulang.

Hasil komparasi perlu dibaca dengan memperhatikan perbedaan jumlah sampel validasi dan skema evaluasi antarmodel. Oleh karena itu, nilai metrik yang berasal dari skema berbeda tidak dapat langsung dianggap sebagai perbandingan yang sepenuhnya setara.

### 5. Kendala dan Status Pengujian

Selama proses integrasi dan pengujian ditemukan beberapa kendala:

1. **Pengujian otomatis:** Perintah `python -m pytest -q` tidak menemukan pengujian yang dapat dijalankan (`no tests ran`).
2. **Modul protokol:** Perintah `python -m src.protokol.mutu` dan `python -m src.protokol.analisis` belum dapat dijalankan karena modul tersebut tidak ditemukan pada repositori.
3. **Evaluasi Autoencoder dan RNN:** Terdapat ketidaksesuaian panjang array prediksi validasi dengan jumlah label validasi yang diharapkan modul evaluasi.
4. **Baseline:** Pengujian baseline dapat dijalankan secara terpisah setelah berkas `pose.npz` tersedia pada lokasi yang dibutuhkan oleh program.

Dengan demikian, keberhasilan pelatihan model tidak selalu berarti seluruh proses evaluasi dan validasi artefak telah berhasil. Status tersebut perlu dibedakan dalam interpretasi hasil.

### 6. Kesimpulan

Pekerjaan integrator telah mencakup sinkronisasi repositori utama, pemeriksaan hasil penggabungan PR, pengujian sejumlah model, serta penyusunan dokumentasi komparasi.

Dokumen `reports/hasil_komparasi.md` telah tersedia pada repositori utama. Namun, pengujian otomatis, beberapa modul protokol, dan konsistensi evaluasi antarmodel masih memiliki kendala. Oleh karena itu, hasil integrasi belum dapat dinyatakan memenuhi seluruh kriteria pengujian Sprint 2 secara menyeluruh.

Laporan ini disusun berdasarkan hasil dan artefak yang tersedia pada saat dokumentasi dibuat.