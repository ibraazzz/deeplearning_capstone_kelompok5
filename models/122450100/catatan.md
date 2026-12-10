# Catatan model 122450100 — Jalur 1D-CNN (Sprint 2)

## Alasan optimizer
- Menggunakan **AdamW** (`lr = 1e-3`) dipadukan dengan penjadwalan **CosineAnnealingLR** (`T_max = 50`) dan `gradient clipping (max_norm = 1.0)`.
- Pada dataset sekuens pose berdimensi tinggi (`231` kanal × `70` frame) dengan ukuran latih kecil (`32` kondisi), AdamW menstabilkan pembaruan parameter adaptif tiap kanal tanpa lonjakan gradien dibandingkan SGD polos.

## Regularisasi & Representasi Fitur
- **Representasi `pose_relatif` (231 kanal):** Koordinat `(x, y, z)` dipusatkan ke titik tengah pinggul (landmark 23 & 24) dan diskalakan dengan panjang torso (jarak tengah bahu ke tengah pinggul), ditambah kecepatan antar-frame dan nilai `visibility`. Parameter normalisasi `per_kanal` (mean & std) di-fit **hanya pada data Train** (`P04–P07`).
- **Arsitektur kompak (`ResSE-1DCNN`):** Kapasitas dikurangi dari `480.389` parameter (`128→256→256`) menjadi `215.573` parameter (`64→128→128`) dengan koneksi **Residual** dan atensi kanal **Squeeze-and-Excitation (`SE1D`)** + **Dropout (`0.2`–`0.3`)** untuk mencegah overfitting terhadap identitas partisipan.

## Pencarian hyperparameter & Studi Ablasi (>= 2, rata-rata ± std 3 seed)

| Varian | Grup | #Params | Val F1-Macro | Test F1-Macro |
|---|---|---:|:---:|:---:|
| `baseline_s1` | Baseline Sprint 1 | 480,389 | `0.7344 ± 0.0476` | `0.7875 ± 0.0279` |
| `ablasi1a_compact_k3` | Ablasi 1: Arsitektur & Kernel | 108,613 | `0.6752 ± 0.0890` | `0.7777 ± 0.1085` |
| `ablasi1b_compact_k5` | Ablasi 1: Arsitektur & Kernel | 141,893 | `0.7512 ± 0.0285` | `0.7975 ± 0.0154` |
| `ablasi1c_res_se` | Ablasi 1: Arsitektur & Kernel | 177,557 | `0.6506 ± 0.1442` | `0.7072 ± 0.1332` |
| **`ablasi1d_res_se_relpose`** | **Ablasi 1: Arsitektur & Kernel** | **215,573** | **`0.8317 ± 0.0301`** | **`0.8285 ± 0.0877`** |
| `ablasi2a_reg_nocw` | Ablasi 2: Regularisasi & Optimasi | 215,573 | `0.8206 ± 0.0158` | `0.7711 ± 0.0442` |
| `ablasi2b_reg_cw` | Ablasi 2: Regularisasi & Optimasi | 215,573 | `0.8175 ± 0.0188` | `0.7563 ± 0.0487` |
| `ablasi2c_reg_cw_aug` | Ablasi 2: Regularisasi & Optimasi | 215,573 | `0.8108 ± 0.0228` | `0.8183 ± 0.0236` |

## Hasil 3 seed konfigurasi akhir (`ablasi1d_res_se_relpose`, `data_hash = 6a054983ab2322fbc9e6305fa9e863d8`)

| Seed | Val Acc | Val F1-Macro | Test Acc | Test F1-Macro | MAE RULA |
|---:|---:|---:|---:|---:|---:|
| 1 | `0.8750` | `0.8743` | `0.9375` | `0.9378` | `N/A` (`y_rula` belum tersedia) |
| 2 | `0.8125` | `0.8114` | `0.6875` | `0.7231` | `N/A` (`y_rula` belum tersedia) |
| 3 | `0.8125` | `0.8095` | `0.8125` | `0.8248` | `N/A` (`y_rula` belum tersedia) |
| **Mean ± Std** | **`0.8333 ± 0.0295`** | **`0.8317 ± 0.0301`** | **`0.8125 ± 0.1021`** | **`0.8285 ± 0.0877`** | **`N/A`** |
