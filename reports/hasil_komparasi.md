# Laporan Hasil Komparasi Model

## Capstone Deep Learning --- Tim 13

**Sumber:** artefak `metrics*.json` yang tersedia pada repositori saat
pemeriksaan.\
**Tujuan:** merangkum hasil validasi model dan baseline yang tersedia
tanpa menjalankan ulang pelatihan.

## 1. Ringkasan

Laporan ini merangkum metrik validasi yang ditemukan pada direktori
`results/`. Kelengkapan dan format artefak berbeda antaranggota/model.
Karena itu, tabel membedakan hasil per seed yang tersedia dari ringkasan
yang tidak memiliki rincian per seed.

Metrik utama yang ditampilkan adalah validation accuracy dan validation
macro F1. Nilai tidak disetarakan atau dikonversi antarformat selain
pemetaan nama kolom yang jelas setara, misalnya `val_f1_macro` menjadi
`val_macro_f1`.

## 2. Hasil validasi per model

  ----------------------------------------------------------------------------------------
  Model/eksperimen         Seed yang      Validation      Validation Catatan
                            tersedia        accuracy        macro F1 
  ------------------ --------------- --------------- --------------- ---------------------
  Autoencoder ---                  1          0.9375        0.937778 Validation-only
  ablation A1                                                        

  Autoencoder ---                  2          0.9375        0.931429 Validation-only
  ablation A1                                                        

  Autoencoder ---                  3          1.0000        1.000000 Validation-only
  ablation A1                                                        

  RNN --- LSTM                     3          0.5625        0.547619 File
                                                                     `metrics_lstm.json`

  RNN --- GRU                      3          0.4375        0.355556 File
                                                                     `metrics_gru.json`

  CNN                              1        0.307692        0.261538 Evaluator mencatat
                                                                     n_val=13

  Transformer                      1        0.923077        0.920000 Evaluator mencatat
                                                                     n_val=13

  Transformer                      2        0.923077        0.937778 Evaluator mencatat
                                                                     n_val=13

  Transformer                      3        0.923077        0.937778 Evaluator mencatat
                                                                     n_val=13

  Baseline                   "1,2,3"        0.583333        0.563500 Ringkasan; metrik per
                                                                     seed tidak tersedia

  Random Forest              "1,2,3"        0.583333        0.563500 Ringkasan; metrik per
                                                                     seed tidak tersedia
  ----------------------------------------------------------------------------------------

**Catatan penting:** file RNN melaporkan `val_f1_macro`, sedangkan file
lain umumnya menggunakan `val_macro_f1`. Nilainya dipetakan sebagai
macro F1 untuk kebutuhan tabel, tetapi skema artefaknya tetap berbeda.

## 3. Ringkasan tiga seed yang memiliki nilai per seed

Standar deviasi yang digunakan adalah standar deviasi populasi (ddof=0).

  ---------------------------------------------------------------------------
  Model/eksperimen     Accuracy (mean ±   Macro F1 (mean ±        Jumlah seed
                                    SD)                SD) 
  ------------------ ------------------ ------------------ ------------------
  Autoencoder ---            0.958333 ±         0.956402 ±                  3
  ablation A1                  0.029463           0.030937 

  Transformer                0.923077 ±         0.931852 ±                  3
                               0.000000           0.008381 
  ---------------------------------------------------------------------------

Ringkasan ini hanya dihitung untuk kelompok yang memiliki tiga nilai
per-seed pada artefak yang diperiksa. Tidak dilakukan imputasi untuk
seed yang tidak tersedia.

## 4. Metrik pengujian akhir yang tercatat

Beberapa artefak juga memuat metrik test. Nilai berikut dicatat sebagai
informasi tambahan, bukan sebagai perbandingan yang sudah setara
antarsemua model.

  --------------------------------------------------------------------------------------------------
  Artefak/model                                  Test accuracy      Test macro F1             n_test
  ----------------------------------------- ------------------ ------------------ ------------------
  Autoencoder                                         1.000000           1.000000                 16
  (`results/122450033/metrics.json`)                                              

  CNN starter (`results/cnn/metrics.json`)            0.375000           0.246667                 16

  Transformer starter                                 0.875000           0.880635                 16
  (`results/transformer/metrics.json`)                                            

  RNN GRU                                             0.437500           0.299394  Tidak dicantumkan
  (`results/122450058/metrics_gru.json`)                                            dalam skema baku

  RNN LSTM                                            0.562500           0.549744  Tidak dicantumkan
  (`results/122450058/metrics_lstm.json`)                                           dalam skema baku
  --------------------------------------------------------------------------------------------------

Artefak tersebut berasal dari direktori dan format yang berbeda.
Kesetaraan protokol pembagian data harus dipastikan sebelum menarik
kesimpulan komparatif dari metrik test.

## 5. Pemeriksaan konsistensi artefak

### 5.1 `data_hash`

Nilai `data_hash` yang terlihat pada artefak tidak seragam:

  ------------------------------------------------------------------------------
  Kelompok artefak                          Nilai `data_hash`
  ----------------------------------------- ------------------------------------
  AE (`results/122450033/metrics.json`)     `59e5c45add6b9016a2925860a6384c82`

  CNN (`results/122450100/metrics.json`)    `46334a77ba674b8e098404a9a12aea64`

  Transformer                               `46334a77ba674b8e098404a9a12aea64`
  (`results/123450119/metrics_seed1.json`   
  hingga `metrics_seed3.json`)              

  RNN ringkasan dan baseline/Random Forest  `sesuai_manifest_tim`
  ------------------------------------------------------------------------------

Dengan demikian, berdasarkan artefak yang diperiksa, kesamaan
`data_hash` seluruh model **belum dapat dinyatakan terpenuhi**. Teks
`sesuai_manifest_tim` bukan hash aktual yang dapat dibandingkan.

### 5.2 Jumlah sampel validasi

-   AE menggunakan `n_val=16` pada artefak evaluator.
-   CNN dan Transformer pada direktori anggota mencatat `n_val=13`.
-   Artefak ablation AE A1 merupakan validation-only dan melaporkan
    support 16.

Perbedaan jumlah sampel validasi menunjukkan bahwa hasil lintas model
belum sepenuhnya menggunakan protokol evaluasi yang sama. Oleh sebab
itu, peringkat atau klaim model terbaik lintas model perlu ditunda
sampai split dan label evaluasi diselaraskan.

### 5.3 Kelengkapan seed

-   AE ablation A1: tersedia tiga seed untuk validasi.
-   Transformer: tersedia tiga seed untuk validasi.
-   CNN: hanya satu seed yang terlihat pada artefak anggota.
-   RNN: file LSTM dan GRU yang tersedia masing-masing mencantumkan seed
    3; ringkasan RNN mencantumkan `"1,2,3"` tanpa rincian metrik per
    seed.
-   Baseline dan Random Forest: file ringkasan mencantumkan `"1,2,3"`
    tanpa rincian metrik per seed.

## 6. Status pengujian integrasi

Berdasarkan eksekusi yang dilaporkan pada terminal:

1.  Baseline berhasil menghasilkan `results/baseline/metrics.json`.
2.  CNN anggota berhasil melewati evaluator pada eksekusi seed 1.
3.  Transformer anggota berhasil melewati evaluator pada eksekusi seed
    1.
4.  AE dan RNN menghasilkan prediksi validasi berjumlah 16, sedangkan
    evaluator yang dipanggil pada eksekusi tersebut mengharapkan 13;
    evaluasi bersama berhenti pada pemeriksaan panjang prediksi.
5.  `python -m pytest -q` melaporkan `no tests ran`; tidak ada pengujian
    otomatis yang ditemukan/dijalankan.
6.  Modul `src.protokol.mutu` dan `src.protokol.analisis` tidak
    ditemukan pada repositori saat perintah dijalankan.
7.  Pipeline `run_all.py --seeds 1 2 3 --tanpa-baseline` belum berhasil
    menyelesaikan seluruh model karena berhenti pada AE seed 1.

## 7. Kesimpulan

Artefak yang tersedia memungkinkan penyusunan ringkasan hasil validasi
untuk AE ablation A1 dan Transformer pada tiga seed, serta pencatatan
hasil yang tersedia untuk CNN, RNN, baseline, dan Random Forest.
Rata-rata dan standar deviasi hanya dihitung untuk kelompok yang
memiliki tiga nilai per-seed yang dapat dibaca.

Namun, integrasi penuh seluruh model belum dapat dinyatakan selesai.
Penyebab utamanya adalah perbedaan jumlah sampel validasi,
ketidakseragaman `data_hash`, kelengkapan seed yang berbeda, dan
kegagalan pipeline terpusat ketika evaluasi AE/RNN memeriksa panjang
prediksi. Pengujian mutu data dan analisis protokol juga belum dapat
dijalankan karena modul terkait tidak tersedia, sedangkan pytest tidak
menemukan test.

Dengan demikian, dokumen ini merupakan **rekap artefak dan status
integrasi berdasarkan bukti yang tersedia**, bukan pernyataan bahwa
seluruh kriteria integrasi Sprint 2 telah lulus.

## 8. Lokasi artefak sumber

-   `results/122450033/ablation_A1/seed_1/metrics_validation.json`
-   `results/122450033/ablation_A1/seed_2/metrics_validation.json`
-   `results/122450033/ablation_A1/seed_3/metrics_validation.json`
-   `results/122450058/metrics_lstm.json`
-   `results/122450058/metrics_gru.json`
-   `results/122450100/metrics.json`
-   `results/123450119/metrics_seed1.json`
-   `results/123450119/metrics_seed2.json`
-   `results/123450119/metrics_seed3.json`
-   `results/baseline/metrics.json`
-   `results/random_forest/metrics.json`
