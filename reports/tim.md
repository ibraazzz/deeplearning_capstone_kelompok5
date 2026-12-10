# LAPORAN SPRINT 2
## Tim 05 – Sistem Klasifikasi Postur Duduk Berbasis Pose Primer

### 1. Ringkasan

Sprint 2 berfokus pada evaluasi dan penyempurnaan model klasifikasi lima postur duduk, yaitu tegak, membungkuk, bersandar, condong ke kiri, dan condong ke kanan. Sistem menggunakan data pose tubuh yang diekstraksi dari rekaman kamera melalui MediaPipe Pose.

Eksperimen mencakup beberapa pendekatan, yaitu CNN, RNN (LSTM dan GRU), Transformer, serta pembanding non-Deep Learning. Selain membandingkan model, dilakukan eksperimen ablation untuk menguji pengaruh koreksi pergeseran label dan representasi fitur pose.

Hasil yang tersedia menunjukkan bahwa Transformer memperoleh nilai evaluasi tertinggi pada salah satu konfigurasi eksperimen. Namun, perbedaan konfigurasi evaluasi dan integritas data antarhasil membuat perbandingan lintas-model belum sepenuhnya setara.

### 2. Protokol Eksperimen

#### 2.1 Dataset dan Ekstraksi Fitur

Data diperoleh dari rekaman delapan partisipan (P01–P08). Ekstraksi pose menggunakan MediaPipe Pose dengan 33 landmark tubuh. Setiap landmark memiliki empat komponen, yaitu koordinat x, y, z, dan visibility, sehingga menghasilkan 132 fitur per frame.

Dataset diproses melalui beberapa tahapan:
1. Ekstraksi landmark tubuh dari frame video.
2. Penyelarasan label menggunakan pergeseran kondisi `k+2`.
3. Pembuangan 10 frame pertama atau sekitar satu detik awal untuk mengurangi pengaruh transisi postur.
4. Penyeragaman panjang sekuens menjadi 70 frame per kondisi.
5. Pembagian data berdasarkan partisipan untuk menghindari kebocoran data antarpartisi.

#### 2.2 Pembagian Data

Berdasarkan protokol yang tercantum dalam README, pembagian data dilakukan sebagai berikut:

| Partisi | Partisipan | Jumlah kondisi |
|---|---|---:|
| Train | P04, P05, P06, P07 | 32 |
| Validasi | P02, P03 | 16 |
| Test | P01, P08 | 16 |
| **Total** | **P01–P08** | **64** |

Pembagian berdasarkan partisipan bertujuan agar model diuji pada individu yang tidak digunakan dalam pelatihan.

#### 2.3 Metrik Evaluasi

Metrik utama yang digunakan adalah:
- **Accuracy:** proporsi prediksi yang benar dari seluruh prediksi.
- **Macro-F1:** rata-rata F1-score seluruh kelas dengan bobot yang sama.
- **Precision:** ketepatan prediksi pada suatu kelas.
- **Recall:** kemampuan model mengenali seluruh data yang benar-benar termasuk dalam suatu kelas.

Macro-F1 digunakan sebagai metrik utama karena evaluasi mencakup lima kelas postur.

### 3. Hasil Eksperimen

#### 3.1 Perbandingan Hasil Model

Berikut ringkasan angka dari berkas evaluasi yang tersedia. Perlu diperhatikan bahwa jumlah seed dan konfigurasi evaluasi setiap model belum seragam.

| Model | Seed pada berkas | Val Accuracy | Val Macro-F1 | Test Accuracy | Test Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Baseline | 1–3 (tercatat) | 0,5833 | 0,5635 | — | — |
| Random Forest | 1–3 (tercatat) | 0,5833 | 0,5635 | — | — |
| LSTM | 3 | 0,5625 | 0,5476 | 0,5625 | 0,5497 |
| GRU | 3 | 0,4375 | 0,3556 | 0,4375 | 0,2994 |
| CNN | 1 | 0,6250 | 0,5676 | 0,3750 | 0,2467 |
| Transformer | 1 | 0,8750 | 0,8692 | 0,8750 | 0,8806 |
| Autoencoder | — | Belum tersedia | Belum tersedia | Belum tersedia | Belum tersedia |

Catatan:
1. Nilai baseline dan Random Forest berasal dari berkas metrik yang mencatat seed `1,2,3`, tetapi ringkasan nilai per seed belum tersedia pada keluaran yang diperiksa.
2. LSTM dan GRU menggunakan hasil seed 3 pada berkas metrik masing-masing.
3. CNN menggunakan hasil seed 1.
4. Transformer pada tabel ini menggunakan berkas `results/transformer/metrics.json`, dengan 16 data validasi dan 16 data test.
5. Angka tersebut belum dapat dianggap sebagai perbandingan final yang sepenuhnya adil karena perbedaan jumlah seed, ukuran evaluasi, dan identitas data yang digunakan.

#### 3.2 Hasil Multi-Seed Transformer

Folder `results/123450119/` menyimpan hasil tiga seed Transformer dengan jumlah data validasi 13 dan tanpa data test.

| Seed | Validation Accuracy | Validation Macro-F1 |
|---:|---:|---:|
| 1 | 1,0000 | 1,0000 |
| 2 | 0,9231 | 0,9378 |
| 3 | 0,9231 | 0,9378 |
| **Rata-rata ± SD** | **0,9487 ± 0,0444** | **0,9585 ± 0,0359** |

Hasil ini merupakan konfigurasi evaluasi berbeda dari Transformer pada tabel perbandingan utama. Oleh karena itu, hasil multi-seed tersebut dilaporkan secara terpisah dan tidak digabungkan dengan hasil Transformer yang memiliki 16 data validasi dan 16 data test.

### 4. Studi Ablation

#### 4.1 Ablation Pergeseran Label

Eksperimen ini dilakukan untuk mengetahui pengaruh koreksi pergeseran label terhadap performa Transformer.

| Varian | Jumlah Train | Jumlah Validasi | Validation Accuracy | Validation Macro-F1 |
|---|---:|---:|---:|---:|
| A0: Tanpa geser | 40 | 20 | 0,3500 | 0,2857 |
| A1: Geser k+2 | 32 | 16 | 0,8750 | 0,8692 |

Hasil menunjukkan peningkatan nilai Macro-F1 setelah penerapan pergeseran label `k+2`. Nilai meningkat dari 0,2857 menjadi 0,8692.

Temuan ini mendukung pentingnya penyelarasan label terhadap urutan rekaman. Akan tetapi, ukuran data validasi kedua varian berbeda, sehingga peningkatan tersebut perlu ditafsirkan dengan mempertimbangkan perubahan jumlah sampel.

#### 4.2 Ablation Representasi Pose

Eksperimen berikutnya membandingkan representasi keypoint mentah dengan token sudut pose.

| Varian | Representasi | Jumlah Dimensi | Parameter | Validation Accuracy | Validation Macro-F1 |
|---|---|---:|---:|---:|---:|
| P0 | Keypoint mentah | 132 | 109.765 | 0,8750 | 0,8692 |
| P1 | Token sudut pose | 12 | 71.365 | 0,8750 | 0,8692 |

Kedua representasi menghasilkan performa validasi yang sama. Namun, token sudut pose menggunakan dimensi masukan dan jumlah parameter yang lebih kecil. Hasil ini menunjukkan potensi representasi sudut sebagai alternatif yang lebih ringkas tanpa penurunan performa pada eksperimen tersebut.

#### 4.3 Ablation RNN

Hasil ablation pada jalur RNN menunjukkan:

| Varian | Validation Accuracy | Validation F1 |
|---|---:|---:|
| A0: Tanpa geser | 0,1875 | 0,1738 |
| A1: Dengan geser | 0,1875 | 0,1800 |
| P0: Pose sequence | 0,1875 | 0,1800 |
| P1: Fitur statistik | 0,5000 | 0,4522 |

Pada eksperimen ini, fitur statistik menghasilkan performa lebih tinggi dibandingkan pose sequence. Hasil tersebut menunjukkan bahwa bentuk representasi masukan dapat memengaruhi kemampuan model dalam mengenali pola postur.

#### 4.4 Ablation Non-Deep Learning

Berkas ablation baseline dan Random Forest mencatat hasil berikut:

| Varian | Validation Accuracy | Validation F1 |
|---|---:|---:|
| Pose mentah | 0,8125 | 0,8148 |
| Fitur statistik | 0,6250 | 0,6133 |

Hasil ini menunjukkan bahwa representasi pose mentah memberikan nilai evaluasi lebih tinggi dibandingkan fitur statistik pada eksperimen tersebut.

### 5. Analisis dan Pembahasan

#### 5.1 Perbedaan Performa Model

Hasil evaluasi memperlihatkan variasi performa antararsitektur. Pada berkas evaluasi utama, Transformer memperoleh nilai test Macro-F1 sebesar 0,8806, sedangkan CNN memperoleh 0,2467. Pada jalur RNN, LSTM memperoleh test Macro-F1 sebesar 0,5497 dan GRU sebesar 0,2994.

Perbedaan ini menunjukkan bahwa pemilihan arsitektur dan representasi masukan berpengaruh terhadap hasil klasifikasi. Namun, karena konfigurasi dan jumlah seed belum seragam, hasil tersebut belum cukup untuk menyimpulkan bahwa satu arsitektur selalu lebih unggul dari arsitektur lainnya.

#### 5.2 Pengaruh Koreksi Label

Ablation Transformer menunjukkan peningkatan performa setelah koreksi pergeseran label `k+2`. Hal ini mengindikasikan bahwa kesesuaian antara label dan urutan pose merupakan bagian penting dalam proses pembelajaran model.

Koreksi protokol perlu dipertahankan karena kesalahan penyelarasan label dapat membuat model mempelajari hubungan yang tidak sesuai antara masukan dan target klasifikasi.

#### 5.3 Pengaruh Representasi Fitur

Hasil ablation menunjukkan bahwa token sudut pose mampu mempertahankan performa validasi yang sama dengan keypoint mentah, tetapi menggunakan parameter lebih sedikit. Pada jalur RNN dan non-DL, hasil eksperimen juga memperlihatkan bahwa fitur statistik dan pose mentah dapat memberikan performa yang berbeda.

Hal tersebut menunjukkan bahwa representasi fitur perlu dipilih berdasarkan karakteristik model dan tujuan penggunaan.

#### 5.4 Keterbatasan Eksperimen

Beberapa keterbatasan yang perlu diperhatikan:
1. Jumlah partisipan dan kondisi data relatif terbatas.
2. Tidak semua model memiliki hasil evaluasi tiga seed yang dapat diperiksa secara lengkap.
3. Sebagian model belum memiliki hasil test yang tercatat dalam berkas metrik.
4. Hasil Transformer pada folder `123450119` menggunakan 13 data validasi dan memiliki `data_hash` berbeda dari hash protokol utama yang dicantumkan README.
5. Hasil ablation pergeseran label menggunakan jumlah data validasi yang berbeda.
6. Hasil Autoencoder belum ditemukan pada daftar berkas hasil yang diperiksa.
7. Data RULA belum tersedia, sehingga evaluasi regresi skor RULA belum dapat dilakukan.

Dengan keterbatasan tersebut, interpretasi hasil perlu dibatasi pada konfigurasi eksperimen yang benar-benar tercatat.

### 6. Rekomendasi

Berdasarkan hasil yang tersedia, Transformer menunjukkan performa tertinggi pada berkas evaluasi utama. Namun, sebelum ditetapkan sebagai model terbaik tim, hasilnya perlu dipastikan menggunakan protokol, identitas data, dan pembagian evaluasi yang sama dengan model lainnya.

Rekomendasi tindak lanjut:
1. Memastikan seluruh model menggunakan protokol dan `data_hash` yang konsisten.
2. Melengkapi evaluasi tiga seed untuk model yang belum memiliki ringkasan multi-seed.
3. Memastikan hasil Autoencoder tersedia atau mendokumentasikan alasan ketidaktersediaannya.
4. Melengkapi hasil test untuk model yang belum memiliki metrik test.
5. Mempertahankan koreksi pergeseran label `k+2` sesuai protokol yang telah ditetapkan.
6. Mempertimbangkan token sudut pose sebagai representasi yang lebih ringkas untuk eksperimen lanjutan.

### 7. Pembagian Kerja

| NIM | Jalur/Peran | Tanggung Jawab |
|---|---|---|
| 122450100 | Penjaga data dan protokol; 1D-CNN/ResSE-1DCNN | Koreksi protokol, pengelolaan data, pengembangan dan evaluasi CNN |
| 122450058 | RNN | Pengembangan dan evaluasi LSTM/GRU serta integrasi metrik |
| 123450119 | Transformer | Pengembangan, eksperimen multi-seed, dan ablation Transformer |
| 122450033 | Integrasi repositori | Integrasi kode, dokumentasi README, dan pengelolaan repositori |

Pembagian kerja ditulis berdasarkan informasi yang tercatat dalam dokumentasi repositori dan AI log.

### 8. Kesimpulan

Sprint 2 telah menghasilkan eksperimen beberapa pendekatan klasifikasi postur duduk, termasuk CNN, LSTM, GRU, Transformer, dan pembanding non-Deep Learning. Eksperimen ablation juga memberikan bukti bahwa koreksi pergeseran label dan pemilihan representasi pose berpengaruh terhadap hasil evaluasi.

Transformer memperoleh hasil tertinggi pada salah satu konfigurasi evaluasi yang tersedia. Sementara itu, ablation representasi menunjukkan bahwa token sudut pose dapat menghasilkan performa validasi yang sama dengan keypoint mentah menggunakan jumlah parameter lebih sedikit.

Meskipun demikian, perbandingan final antar-model masih memerlukan penyelarasan protokol dan identitas data, serta pelengkapan hasil evaluasi yang belum tersedia. Oleh karena itu, kesimpulan Sprint 2 difokuskan pada temuan eksperimen yang telah tercatat dan tidak menggeneralisasi hasil di luar konfigurasi pengujiannya.

---

## Purwarupa Model – B-min

### Model Terpilih
Model Transformer dipilih sebagai model purwarupa berdasarkan evaluasi pada validation set dengan mempertimbangkan performa, ukuran artefak, dan latensi inferensi.

| Komponen | Hasil |
|---|---:|
| Akurasi validasi | 87,50% |
| Macro F1 validasi | 86,92% |
| Format artefak | ONNX |
| Ukuran ONNX | 611,83 KB |
| Latensi CPU model saja | 0,8906 ms/inferensi |

### Artefak
Artefak purwarupa tersedia di `artifacts/transformer/`, meliputi:
- `transformer.onnx`
- `normalisasi.npz`
- `contoh_validasi.csv`
- `hasil_purwarupa.json`

### Contoh Inferensi
Lima contoh prediksi diambil dari validation set. Empat prediksi benar dan satu prediksi salah.

### Batasan
- Input model saat ini berupa 70 frame dengan 132 fitur pose per frame, belum mendukung input 4 frame atau sekitar 1 detik.
- Latensi yang dicatat hanya mencakup inferensi Transformer, belum termasuk ekstraksi pose MediaPipe.
- Purwarupa belum menghasilkan skor RULA.

### Alasan Pemilihan
Transformer dipilih karena menghasilkan akurasi validasi 87,50% dan macro F1 86,92%, dengan ukuran ONNX 611,83 KB serta latensi inferensi model saja 0,8906 ms pada CPU.