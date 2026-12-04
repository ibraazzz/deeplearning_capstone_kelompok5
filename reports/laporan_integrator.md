# LAPORAN HASIL PEKERJAAN INTEGRATOR

## Capstone Deep Learning -- Tim 13

**Repositori:** `deeplearning_capstone_kelompok5`\
**Tanggal penyusunan:** 4 Desember 2026\
**Ruang lingkup:** Standardisasi data dan pipeline serta pengujian
integrasi Autoencoder (AE).

## 1. Pendahuluan

Pekerjaan integrator bertujuan memastikan komponen dalam repositori
memiliki struktur dan protokol yang konsisten sehingga model dapat
dijalankan melalui alur kerja terpusat. Pemeriksaan mencakup struktur
direktori model, mekanisme pemuatan data, format masukan, protokol
evaluasi, serta pipeline eksekusi dan penyusunan laporan komparasi.

Laporan ini mendokumentasikan pekerjaan yang telah diperiksa dan diuji.
Pengujian pipeline yang berhasil diverifikasi dalam cakupan laporan ini
adalah pengujian Autoencoder (AE) menggunakan data primer. Laporan ini
tidak menyatakan bahwa seluruh arsitektur tim telah berhasil
diintegrasikan.

## 2. Tujuan Pekerjaan

1.  Memeriksa keseragaman struktur repositori dan direktori model.
2.  Memastikan mekanisme pemuatan data menghasilkan data, label, dan
    pembagian dataset yang konsisten.
3.  Memeriksa kesesuaian format data masukan dengan protokol bersama.
4.  Memeriksa penggunaan evaluator bersama.
5.  Menguji pipeline utama menggunakan AE dan mendokumentasikan
    hasilnya.

## 3. Struktur Repositori

Direktori dan berkas yang diperiksa meliputi:

  Direktori/File             Fungsi
  -------------------------- --------------------------------------------------
  `models/122450033/`        Implementasi Autoencoder
  `models/122450058/`        Direktori implementasi RNN
  `models/122450100/`        Direktori implementasi CNN
  `src/dataset_loader.py`    Mekanisme pemuatan dan prapemrosesan data
  `src/protokol/data.py`     Protokol pemuatan data
  `src/common/evaluate.py`   Evaluator bersama
  `run_all.py`               Pipeline eksekusi model dan penyusunan komparasi
  `results/`                 Penyimpanan artefak dan metrik eksperimen
  `reports/`                 Penyimpanan laporan eksperimen

Keberadaan direktori atau file eksekusi tidak dengan sendirinya
membuktikan bahwa implementasi setiap model telah selesai atau berhasil
dilatih.

## 4. Pemeriksaan Konsistensi Data Loader

### 4.1 Metode

Keluaran `src/dataset_loader.py` dan `src/protokol/data.py` dibandingkan
pada dataset dan konfigurasi pembagian data yang sama. Perbandingan
mencakup bentuk array, label, urutan sampel, dan kesamaan nilai numerik
pada data train, validasi, dan pengujian.

### 4.2 Hasil

  Komponen      Bentuk keluaran Hasil perbandingan
  ----------- ----------------- --------------------
  `X_train`     `(32, 70, 132)` Identik
  `y_train`             `(32,)` Identik
  `X_val`       `(16, 70, 132)` Identik
  `y_val`               `(16,)` Identik
  `X_test`      `(16, 70, 132)` Identik
  `y_test`              `(16,)` Identik

Seluruh keluaran memiliki nilai identik dengan selisih maksimum `0.0`.
Pembagian data terdiri atas 32 sampel train, 16 sampel validasi, dan 16
sampel pengujian.

### 4.3 Interpretasi

Kedua mekanisme pemuatan data menghasilkan array, label, dan urutan
sampel yang sama pada dataset serta konfigurasi yang diperiksa.
Kesimpulan ini terbatas pada dataset dan konfigurasi tersebut, bukan
jaminan untuk dataset atau konfigurasi lain.

## 5. Pemeriksaan Protokol Input dan Evaluasi

Data pose memiliki format dasar `(N, 70, 132)`. Pada implementasi AE,
data ditransposisikan menjadi `(N, 132, 70)` sesuai kebutuhan masukan
model. Penyesuaian bentuk data dilakukan pada implementasi model,
sementara keluaran data loader yang dibandingkan tetap konsisten.

Evaluasi klasifikasi menggunakan modul bersama `src/common/evaluate.py`.
Metrik yang dicatat meliputi accuracy dan macro F1-score. Hasil evaluasi
disimpan dalam `results/<NIM>/metrics.json`. Pemeriksaan integrator
dilakukan terhadap penggunaan protokol evaluasi, bukan dengan mengubah
implementasi evaluator starter.

## 6. Pengujian Pipeline `run_all.py`

`run_all.py` menjalankan model melalui `models/<nim>/run.py`,
mengirimkan argumen seed, dan menambahkan opsi `--final` pada seed
terakhir apabila opsi tersebut digunakan. Setelah setiap eksekusi,
pipeline membaca `results/<nim>/metrics.json` untuk menyusun
`reports/hasil_komparasi.md`.

Pipeline dijalankan secara terbatas untuk NIM `122450033` dengan tiga
seed dan tahap pengujian akhir pada seed terakhir. Perintah yang
digunakan:

``` powershell
python run_all.py --hanya 122450033 --seeds 1 2 3 --final --tanpa-baseline
```

Eksekusi berhasil menjalankan AE dan menghasilkan artefak eksperimen
serta laporan komparasi. Pengujian ini membuktikan jalur eksekusi
pipeline untuk AE pada konfigurasi yang diuji, bukan keberhasilan
seluruh model anggota.

## 7. Hasil Eksperimen Autoencoder

### 7.1 Hasil validasi tiga seed

                            Seed   Validation Accuracy   Validation Macro F1
  ------------------------------ --------------------- ---------------------
                               1                0.9375              0.931429
                               2                0.8750              0.871111
                               3                0.9375              0.931429
                   **Rata-rata**            **0.9167**            **0.9113**
    **Standar deviasi populasi**            **0.0295**            **0.0284**

### 7.2 Hasil pengujian akhir

Pada eksekusi final menggunakan seed 3, metrik pengujian yang tercatat
adalah:

  Metrik                       Nilai
  ------------------------- --------
  Test Accuracy               1.0000
  Test Macro F1               1.0000
  Jumlah sampel pengujian         16

Nilai tersebut menggambarkan hasil pada 16 sampel pengujian dalam
pembagian dataset yang digunakan. Ukuran data pengujian yang terbatas
tidak cukup untuk menyimpulkan bahwa performa yang sama akan diperoleh
pada partisipan atau kondisi lain.

### 7.3 Lokasi artefak

Artefak utama yang telah diperiksa keberadaannya:

-   `models/122450033/run.py`
-   `results/122450033/metrics.json`
-   `results/122450033/seed_1/`
-   `results/122450033/seed_2/`
-   `results/122450033/seed_3/`
-   `reports/hasil_komparasi.md`

## 8. Batasan dan Status Integrasi Model

Pengujian integrasi dalam laporan ini dibatasi pada pemeriksaan
konsistensi data dan eksekusi pipeline untuk AE. Berdasarkan audit kode
sebelumnya:

1.  **Autoencoder:** telah dijalankan melalui pipeline menggunakan tiga
    seed dan menghasilkan metrik serta laporan komparasi.
2.  **RNN:** pipeline memanggil `run.py` tanpa mengirimkan argumen
    `--model`. Berdasarkan implementasi yang diperiksa, pemanggilan
    tersebut menggunakan varian default LSTM. Pengujian GRU secara
    terpisah melalui pipeline belum diverifikasi.
3.  **CNN:** pada saat audit, `models/122450100/run.py` masih berupa
    kerangka/template dan lapisan output yang diperiksa memiliki 10
    keluaran, sedangkan dataset memiliki 5 kelas. Pelatihan CNN
    menggunakan data primer dan hasil evaluasinya belum terverifikasi
    pada saat pemeriksaan.

Dengan demikian, pengujian menyeluruh yang membuktikan seluruh jalur
model telah di-merge, dijalankan pada data primer, dan menghasilkan
artefak valid belum dapat dinyatakan selesai. Ini merupakan batasan
cakupan pengujian, bukan kesimpulan bahwa model anggota tidak dapat
diselesaikan.

## 9. Kesimpulan

Pekerjaan integrator mencakup pemeriksaan struktur repositori,
perbandingan dua mekanisme data loader, pemeriksaan format masukan dan
protokol evaluasi, serta pengujian pipeline utama menggunakan AE.

Kedua data loader menghasilkan data train, validasi, dan pengujian yang
identik pada konfigurasi yang diperiksa. Pipeline `run_all.py` berhasil
menjalankan AE dengan tiga seed dan menghasilkan berkas metrik serta
laporan komparasi.

Standardisasi dan pengujian jalur integrasi AE telah berhasil dilakukan
pada ruang lingkup yang diuji. Namun, integrasi menyeluruh seluruh
arsitektur belum dapat diklaim berhasil karena pengujian RNN dan CNN
melalui pipeline pada data primer belum terverifikasi. Kesimpulan
performa AE juga dibatasi oleh ukuran data pengujian sebanyak 16 sampel.

## Lampiran yang Disarankan

Sertakan bukti aktual berikut untuk memperkuat laporan:

1.  Hasil perbandingan kedua data loader yang menunjukkan seluruh array
    identik.
2.  Terminal saat `run_all.py` dijalankan untuk NIM `122450033` dengan
    seed 1, 2, dan 3.
3.  Isi `results/122450033/metrics.json`.
4.  Isi `reports/hasil_komparasi.md`.
5.  Struktur direktori `models/`, `results/`, dan `reports/`.

**Catatan:** Lampiran harus menggunakan bukti aktual dari repositori.
Jangan menyatakan pengujian yang belum dilakukan.
