# Tim 05 — Sistem Klasifikasi Postur Duduk Berbasis Pose Primer

> **Capstone Deep Learning** · Pembimbing: Ahmad Luky Ramdani  
> **Sprint 2** | Semester Ganjil 2026/2027 · Penjaga Data & Jalur 1D-CNN: **NIM `122450100`**

---

## 1. Identitas & Ruang Lingkup Proyek

| Komponen | Keterangan |
|---|---|
| **Kasus** | Penilaian postur duduk otomatis berbasis urutan *pose keypoints* dari kamera meja |
| **Tugas Utama (`TUGAS`)** | Klasifikasi **5 kelas postur duduk**: `tegak`, `membungkuk`, `bersandar`, `condong ke kiri`, `condong ke kanan` |
| **Tugas Sekunder** | Regresi skor ergonomi **RULA** via `muat_rula()` (aktif apabila berkas `rula.csv` / target `y_rula` tersedia) |
| **Peran Anggota (`122450100`)** | Penjaga Data & Protokol (**Tiket #27**) serta pengembang jalur model **1D-CNN / ResSE-1DCNN** (**Tiket #22**) |
| **Metrik Utama** | `F1-Score Macro` (klasifikasi 5 kelas) dan `MAE` (skor RULA bila tersedia), dievaluasi pada 3 seed (`1, 2, 3`) |
| **Integritas Data (`data_hash`)** | `6a054983ab2322fbc9e6305fa9e863d8` (sesuai `data/MANIFEST.json` & `SEED_SPLIT = 2026`) |

---

## 2. Struktur Direktori & File

```text
deeplearning_capstone_kelompok5/
├── README.md                              # Dokumentasi utama proyek & panduan reproduksi
├── AI_LOG.md                              # Catatan penggunaan AI (NIM 122450100, tiket #27 & #22)
├── requirements.txt                       # Dependensi Python (diuji pada Python 3.10.9)
├── run_all.py                             # Skrip reproduksi satu perintah (baseline + models/<nim>/run.py)
│
├── data/
│   ├── MANIFEST.json                      # Manifes berkas data primer terproses untuk hitung data_hash
│   └── processed/
│       ├── pose.npz                       # Ekstraksi 33 landmark MediaPipe Pose [8943, 33, 4] float32
│       ├── dataset_kondisi.npz            # Dataset tersegmentasi k+2 [64, 70, 132] + X_fitur [64, 255]
│       ├── label_bersih.csv               # Metadata 64 kondisi valid pasca penyelarasan k+2
│       └── split_indices.npz              # Indeks split deterministik Train/Val/Test
│
├── src/
│   ├── __init__.py
│   ├── common/                            # Modul starter baku (jangan diubah)
│   │   ├── baseline.py                    # Baseline regresi logistik / ridge starter
│   │   ├── evaluate.py                    # Penilai resmi (menulis metrics.json + data_hash)
│   │   ├── manifest.py                    # Penghitung sha256 data_hash dari data/MANIFEST.json
│   │   └── split.py                       # Konstanta SEED_SPLIT = 2026
│   ├── protokol/                          # Protokol resmi tim (Tiket #27)
│   │   ├── __init__.py                    # Lazy export modul data (bebas RuntimeWarning)
│   │   ├── PROTOKOL.md                    # Spesifikasi resmi pemrosesan & split data tim
│   │   ├── data.py                        # Loader & pemotong jendela standar untuk semua jalur model
│   │   └── contoh_fashion_mnist.py        # Referensi contoh protokol starter
│   ├── dataset_loader.py                  # Wrapper kompatibilitas yang meneruskan ke src/protokol/data.py
│   ├── 01_extract_pose.py                 # Ekstraksi 33 landmark MediaPipe Pose dari frame kamera
│   ├── 02_prepare_dataset.py              # Pemotongan kondisi k+2, buang 1 detik awal, fitur statistik
│   ├── _03_cnn_model.py                   # Arsitektur CNN1D, ResSE-1DCNN, & loop pelatihan bersama
│   ├── 03_train_cnn.py                    # Skrip pelatihan 1D-CNN Sprint 1
│   ├── 04_baseline_rf.py                  # Baseline non-DL (Random Forest, SVM, LDA) pada X_fitur
│   ├── 05_evaluate_cnn.py                 # Evaluasi & visualisasi confusion matrix / kurva pelatihan
│   ├── 06_compare_models.py               # Perbandingan lintas jalur (CNN, RF, RNN, Transformer, AE)
│   ├── 07_cnn_sprint2_ablation.py         # Eksperimen Sprint 2: ablasi >= 2 & evaluasi 3 seed (Tiket #22)
│   ├── template_ae.py                     # Template jalur Autoencoder (memakai protokol terpadu)
│   ├── template_rnn.py                    # Template jalur RNN/LSTM (memakai protokol terpadu)
│   └── template_transformer.py            # Template jalur Transformer (memakai protokol terpadu)
│
├── models/
│   ├── README.md                          # Kontrak wrapper models/<nim>/run.py
│   └── 122450100/
│       ├── run.py                         # Wrapper resmi 1D-CNN NIM 122450100 untuk run_all.py
│       └── catatan.md                     # Catatan optimizer, regularisasi, ablasi, dan hasil 3 seed
│
├── results/
│   ├── 122450100/                         # Output resmi NIM 122450100 (Tiket #22)
│   │   ├── metrics.json                   # Keluaran resmi src.common.evaluate (seed 3 --final + data_hash)
│   │   ├── multi_seed_summary.json        # Metrik per seed (1, 2, 3) & mean ± std (F1, Acc, RULA=null)
│   │   ├── ablation_cnn.csv               # Tabel hasil 8 varian ablasi (F1-Macro, Acc, MAE RULA)
│   │   ├── ablation_cnn.json              # Detail JSON hasil studi ablasi lengkap dengan data_hash
│   │   ├── ablation_comparison.png        # Grafik perbandingan Val & Test F1-Macro antar varian ablasi
│   │   ├── confusion_matrix.png           # Confusion matrix akhir pada Test set (absolut & ternormalisasi)
│   │   ├── training_curves.png            # Kurva loss, Val F1-Macro, dan Val Accuracy per epoch
│   │   ├── classification_report.txt      # Laporan presisi, recall, dan F1 per kelas
│   │   ├── training_history.json          # Riwayat pelatihan per epoch
│   │   ├── tambahan.json                  # Metadata hiperparameter, arsitektur, dan ringkasan multi-seed
│   │   ├── pred_val.npy                   # Prediksi validasi (16 kondisi)
│   │   └── pred_test.npy                  # Prediksi uji (16 kondisi, mode --final)
│   ├── cnn/                               # Ringkasan jalur CNN tersinkronisasi (untuk 06_compare_models.py)
│   ├── baseline/                          # Hasil baseline starter (src.common.baseline)
│   ├── random_forest/                     # Hasil baseline non-DL (src/04_baseline_rf.py)
│   ├── perbandingan_model.csv / .md / .png
│   └── ae/, rnn/, transformer/            # Folder jalur anggota tim lainnya
│
├── reports/
│   ├── hasil_komparasi.md                 # Tabel komparasi otomatis dari run_all.py
│   └── tim.md                             # Kerangka laporan tim
│
├── notebooks/
│   └── 01_Eksplorasi_Data.ipynb
│
└── sprint/
    └── README.md
```

---

## 3. Protokol Pemrosesan Data (Tiket #27)

Detail resmi tersedia di [`src/protokol/PROTOKOL.md`](src/protokol/PROTOKOL.md) dan diimplementasikan seragam di [`src/protokol/data.py`](src/protokol/data.py):

1. **Akuisisi Video & Kamera:**
   - Resolusi kamera `640×480` piksel dengan interval pengambilan `0.1 detik` (`10 fps`), durasi `8 detik` per kondisi (`~80 frame` teoritis). Total terekam `8.943` frame pada `8` partisipan (`P01–P08`).
2. **Ekstraksi 33 Landmark MediaPipe Pose (`src/01_extract_pose.py`):**
   - Setiap frame diekstrak menjadi `33` titik *keypoint* tubuh × `4` nilai `(x, y, z, visibility)` = **`132` fitur** per frame (`data/processed/pose.npz`: `[8943, 33, 4]` float32).
   - Frame yang gagal terdeteksi diisi `0.0` dengan flag `deteksi_ok = False` (bebas `NaN`/`Inf`), lalu di-*forward-fill* saat pemotongan jendela.
3. **Aturan Pemotongan Jendela `k+2` & Pembuangan 1 Detik Awal (`src/02_prepare_dataset.py` & `src/protokol/data.py`):**
   - Berdasarkan temuan sinkronisasi isyarat rekaman, postur target untuk label kondisi `k` muncul pada rentang waktu kondisi **`k+2`** (`GESER_KONDISI = 2`) di dalam partisipan dan blok yang sama. Dua kondisi akhir tiap partisipan tidak memiliki pasangan `k+2`, sehingga dari `80` kondisi awal diperoleh **`64` kondisi valid** (`8` kondisi × `8` partisipan).
   - Dari tiap jendela kondisi `k+2` (`~80` frame), **`10` frame pertama (`1` detik awal)** dibuang untuk mengeliminasi fase transisi antar-postur, lalu panjang urutan distandardisasi menjadi tepat **`70` frame valid** per kondisi (`X_pose` shape: `[64, 70, 132]`).
4. **Pembagian Split Tanpa Kebocoran (*Subject-Independent Split*, `SEED_SPLIT = 2026`):**
   - Seluruh kondisi milik satu partisipan berada tepat pada satu partisi agar model diuji pada individu yang belum pernah dilihat saat pelatihan:

| Partisi | Partisipan | Jumlah Kondisi | Proporsi |
|---|---|---:|---:|
| **Train** | `P04, P05, P06, P07` | `32` | `50%` |
| **Validasi** | `P02, P03` | `16` | `25%` |
| **Uji (Test)** | `P01, P08` | `16` | `25%` |

5. **Aturan Normalisasi & Kontrak Impor Seragam:**
   - `src.protokol.data.muat()` mengembalikan `(X_tr, y_tr, X_va, y_va, X_te, y_te)` mentah (`[N, 70, 132]`) untuk kontrak penilai `src.common.evaluate` dan `src.common.baseline`.
   - `get_numpy_splits()` dan `get_dataloaders()` mem-fit parameter normalisasi (`mean`, `std`) **hanya dari data Train** (`skema_norm="per_kanal"` untuk sekuens pose), lalu menerapkannya ke Validasi dan Uji.
   - Modul `src.protokol.data` mendukung format `(B, C, T)` untuk **CNN / AE** (`format_cnn=True`), `(B, T, C)` untuk **RNN / Transformer / TL** (`format_cnn=False`), serta fitur tabular `255` dimensi (`mode="fitur"`) untuk **Random Forest / baseline non-DL**.
6. **Verifikasi Integritas `data_hash`:**
   - `data/MANIFEST.json` mendaftarkan berkas terproses (`data/processed/dataset_kondisi.npz`, `data/processed/label_bersih.csv`, `data/processed/pose.npz`).
   - Nilai `data_hash` dihitung deterministik via `src.common.manifest.data_hash(f"split:{split.SEED_SPLIT}".encode())` menghasilkan **`6a054983ab2322fbc9e6305fa9e863d8`**.
   - Catatan RULA: berkas `rula.csv` belum tersedia saat ekstraksi sehingga `ada_rula() == False` dan metrik `MAE RULA` tercatat sebagai `null` hingga data penilai RULA ditambahkan.

---

## 4. Metodologi Penyempurnaan & Studi Ablasi 1D-CNN (Tiket #22)

### A. Penyempurnaan Arsitektur & Representasi Fitur
Pada Sprint 1, `CNN1D` mentah (`480.389` parameter, normalisasi `per_fitur` atas `9.240` dimensi sekaligus) mengalami *overfitting* terhadap posisi absolut partisipan di kamera (`Val F1 = 0.5676`, `Test F1 = 0.2467`). Pada Sprint 2 ([`src/_03_cnn_model.py`](src/_03_cnn_model.py)), dilakukan penyempurnaan menjadi **`ResSE-1DCNN`**:
- **Representasi `pose_relatif` (`231` kanal):** koordinat `(x, y, z)` dipusatkan ke titik tengah pinggul (landmark 23 & 24) dan diskalakan oleh panjang torso (jarak tengah bahu 11–12 ke tengah pinggul), lalu digabung dengan kecepatan antar-frame ($\Delta$ posisi relatif) dan nilai `visibility` (`33 × 7 = 231` kanal).
- **Normalisasi `per_kanal` (*Train-only*):** menghitung statistik `mean` dan `std` per kanal across `(batch, time)` hanya pada partisi Train.
- **Arsitektur Kompak `ResSE-1DCNN` (`215.573` parameter):** 3 blok konvolusi (`64 → 128 → 128`, kernel `(5, 5, 3)`) yang masing-masing dilengkapi **BatchNorm1d**, **Residual Skip Connection**, **Squeeze-and-Excitation (`SEBlock1D`)**, **MaxPool1d**, **Dropout**, diikuti `AdaptiveAvgPool1d(1)` dan kepala klasifikasi (`Linear 128→64→5`), dioptimasi dengan **AdamW** (`lr=1e-3`) + **CosineAnnealingLR** (`50` epoch).

### B. Hasil Studi Ablasi (8 Varian × 3 Seed, Perangkat `cuda`)

| Varian | Grup | #Params | Val F1-Macro | Test F1-Macro | MAE RULA |
|---|---|---:|:---:|:---:|:---:|
| `baseline_s1` | Baseline Sprint 1 (`128-256-256`, `per_fitur`, `drop=0.2`) | 480,389 | `0.7344 ± 0.0476` | `0.7875 ± 0.0279` | `null` |
| `ablasi1a_compact_k3` | Ablasi 1: Arsitektur & Kernel (`64-128-128`, `k=3-3-3`, `per_kanal`) | 108,613 | `0.6752 ± 0.0890` | `0.7777 ± 0.1085` | `null` |
| `ablasi1b_compact_k5` | Ablasi 1: Arsitektur & Kernel (`64-128-128`, `k=5-5-3`, `per_kanal`) | 141,893 | `0.7512 ± 0.0285` | `0.7975 ± 0.0154` | `null` |
| `ablasi1c_res_se` | Ablasi 1: + Residual & `SE1D` (pose mentah) | 177,557 | `0.6506 ± 0.1442` | `0.7072 ± 0.1332` | `null` |
| **`ablasi1d_res_se_relpose`** | **Ablasi 1: `ResSE-1DCNN` + `pose_relatif`** *(Terpilih)* | **215,573** | **`0.8317 ± 0.0301`** | **`0.8285 ± 0.0877`** | **`null`** |
| `ablasi2a_reg_nocw` | Ablasi 2: + `drop=0.3`, `wd=1e-2`, `label_smoothing=0.05` | 215,573 | `0.8206 ± 0.0158` | `0.7711 ± 0.0442` | `null` |
| `ablasi2b_reg_cw` | Ablasi 2: `ablasi2a` + `class_weights` | 215,573 | `0.8175 ± 0.0188` | `0.7563 ± 0.0487` | `null` |
| `ablasi2c_reg_cw_aug` | Ablasi 2: `ablasi2b` + augmentasi temporal (*Train-only*) | 215,573 | `0.8108 ± 0.0228` | `0.8183 ± 0.0236` | `null` |

> Pemilihan konfigurasi terbaik dilakukan murni berdasarkan `Val F1-Macro` tertinggi (`ablasi1d_res_se_relpose`), tanpa menyentuh partisi Test selama proses seleksi.

### C. Evaluasi 3 Seed Konfigurasi Akhir (`ablasi1d_res_se_relpose`)

Sumber resmi: [`results/122450100/multi_seed_summary.json`](results/122450100/multi_seed_summary.json) dan [`results/122450100/metrics.json`](results/122450100/metrics.json) (`data_hash = 6a054983ab2322fbc9e6305fa9e863d8`):

| Seed | Val Accuracy | Val F1-Macro | Test Accuracy | Test F1-Macro | MAE RULA |
|---:|---:|---:|---:|---:|---:|
| `1` | `0.8750` | `0.8743` | `0.9375` | `0.9378` | `null` |
| `2` | `0.8125` | `0.8114` | `0.6875` | `0.7231` | `null` |
| `3` | `0.8125` | `0.8095` | `0.8125` | `0.8248` | `null` |
| **Mean ± Std** | **`0.8333 ± 0.0295`** | **`0.8317 ± 0.0301`** | **`0.8125 ± 0.1021`** | **`0.8285 ± 0.0877`** | **`null`** |

Perbandingan terhadap pembanding non-DL & baseline starter (`results/perbandingan_model.md` & `results/baseline/metrics.json`):
- **ResSE-1DCNN (Sprint 2, Seed 3):** Val F1 = `0.8095` | Test F1 = `0.8248` (3-seed mean: Val `0.8317 ± 0.0301`, Test `0.8285 ± 0.0877`)
- **Random Forest (`src/04_baseline_rf.py`, Seed 1):** Val F1 = `0.6133` | Test F1 = `0.6788`
- **Baseline Logistik Starter (`src.common.baseline`, Seed 1):** Val F1 = `0.0632`

---

## 5. Panduan Reproduksi Satu Perintah (*One-Command Reproduction*)

### Prasyarat & Instalasi Dependensi
Pastikan menggunakan **Python 3.10** (diuji pada Python `3.10.9` dengan PyTorch `2.7.1+cu118`):

```bash
py -3.10 -m pip install -r requirements.txt
```

### Urutan Eksekusi Lengkap

```bash
# 1. Verifikasi protokol data, split anti-kebocoran, dan data_hash MANIFEST.json
py -3.10 -m src.protokol.data

# 2. Jalankan studi ablasi (>= 2) dan evaluasi 3 seed konfigurasi akhir 1D-CNN
py -3.10 src/07_cnn_sprint2_ablation.py

# 3. Reproduksi resmi satu perintah (baseline + models/122450100/run.py untuk seed 1, 2, 3 --final)
py -3.10 run_all.py --seeds 1 2 3 --final

# 4. (Opsional) Evaluasi ulang & perbarui tabel perbandingan lintas jalur model
py -3.10 src/05_evaluate_cnn.py
py -3.10 src/06_compare_models.py
```

*(Jika skrip dijalankan dari awal dari gambar kamera mentah `dataset_gambar/`, jalankan terlebih dahulu `py -3.10 src/01_extract_pose.py` lalu `py -3.10 src/02_prepare_dataset.py` sebelum langkah 1 di atas.)*

---

## 11. Purwarupa Model dan Contoh Inferensi (Sprint 2)

### Model Terpilih

Model Transformer dipilih sebagai jalur purwarupa berdasarkan hasil evaluasi pada data validasi. Pemilihan mempertimbangkan performa klasifikasi, ukuran artefak, dan latensi inferensi.

| Komponen | Hasil |
|---|---:|
| Akurasi validasi | 87,50% |
| Macro F1 validasi | 86,92% |
| Format model | ONNX |
| Ukuran ONNX | 611,83 KB |
| Latensi CPU (model saja) | 0,8906 ms/inferensi |

Latensi tersebut hanya mengukur proses inferensi model Transformer dan belum mencakup ekstraksi pose menggunakan MediaPipe.

### Artefak Purwarupa

Artefak disimpan pada folder `artifacts/transformer/`.

| File | Keterangan |
|---|---|
| `transformer.onnx` | Model hasil ekspor ONNX |
| `normalisasi.npz` | Parameter normalisasi data |
| `contoh_validasi.csv` | Contoh hasil prediksi data validasi |
| `hasil_purwarupa.json` | Ringkasan metrik dan pengukuran purwarupa |

### Contoh Prediksi Data Validasi

Berikut lima contoh prediksi dari validation set.

| No. | Label Aktual | Prediksi | Hasil |
|---:|---|---|---|
| 1 | bersandar | bersandar | Benar |
| 2 | membungkuk | membungkuk | Benar |
| 3 | tegak | bersandar | Salah |
| 4 | condong ke kiri | condong ke kiri | Benar |
| 5 | bersandar | bersandar | Benar |

### Catatan Batasan Purwarupa

- Model saat ini menerima sekuens 70 frame dengan 132 fitur pose per frame.
- Input 4 frame atau sekitar 1 detik belum didukung oleh model saat ini.
- Pengukuran latensi belum mencakup proses ekstraksi pose MediaPipe.
- Hasil prediksi merupakan klasifikasi postur, bukan diagnosis medis.
- Skor RULA belum diimplementasikan pada purwarupa ini.

### Cara Menjalankan Pembuatan Artefak

```bash
python src/05_purwarupa.py
```

Artefak akan dibuat pada `artifacts/transformer/`.