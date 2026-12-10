# Protokol Resmi Pemrosesan Data & Evaluasi Tim 05 — Penilaian Postur Duduk

> **Status:** Diperbarui pada **Sprint 2 (Tiket #27 — Koreksi Protokol Sprint 1)** untuk menyelaraskan dokumentasi dan modul pemuat `src/protokol/` dengan data rekaman aktual di `data/processed/` serta `data/MANIFEST.json`.

## 1. Ringkasan Spesifikasi Protokol

| Butir | Spesifikasi Resmi |
|---|---|
| **Kasus** | Penilaian postur duduk dari urutan pose tubuh (5 kelas postur utama + kepala regresi RULA sekunder) |
| **Input Kamera** | Resolusi `640×480` piksel, interval pengambilan `0.1 detik` (`10 fps`), durasi `8 detik` per kondisi (`~80 frame`) |
| **Ekstraksi Pose** | **MediaPipe Pose** `33` landmark × `4` nilai (`x, y, z, visibility`) = `132` kanal per frame (`pose.npz`: `[8943, 33, 4]` float32) |
| **Penyelarasan Jendela (`k+2`)** | Label kondisi `k` dipasangkan dengan rentang rekaman kondisi `k+2` (`GESER_KONDISI = 2`) pada partisipan dan blok yang sama. Dua kondisi terakhir per partisipan dibuang karena tidak memiliki pasangan `k+2` → **64 kondisi valid** dari 80 kondisi awal (`8 partisipan × 8 kondisi`) |
| **Pembuangan 1 Detik Awal** | `10 frame` pertama (`1 detik` fase transisi antar-postur) wajib dibuang dari setiap jendela kondisi, lalu di-resample/forward-fill tepat menjadi **70 frame valid** per kondisi (`X_pose` shape: `[64, 70, 132]` float32) |
| **Jenis Tugas (`TUGAS`)** | `"klasifikasi"` (5 kelas postur: `0: tegak`, `1: membungkuk`, `2: bersandar`, `3: condong ke kiri`, `4: condong ke kanan`). Tugas sekunder: regresi skor RULA via `muat_rula()` (aktif apabila `y_rula` tersedia pada `dataset_kondisi.npz`) |
| **Pembagian Split (Anti-Kebocoran)** | **Subject-independent split** berbasis partisipan, deterministik tanpa pengacakan jendela (`SEED_SPLIT = 2026`):<br>• **Train:** `P04, P05, P06, P07` (**32 kondisi**)<br>• **Validasi:** `P02, P03` (**16 kondisi**)<br>• **Uji (Test):** `P01, P08` (**16 kondisi**) |
| **Aturan Normalisasi** | Parameter normalisasi (`mean`, `std`, atau transformasi statistik lain) **wajib di-fit pada data Train saja**, lalu diterapkan ke Validasi dan Uji. Dilarang memakai statistik Validasi/Uji maupun mengacak jendela antar-partisipan |
| **Metrik Utama** | `macro-F1` (klasifikasi 5 postur) dan `MAE` (skor RULA apabila tersedia), dilengkapi `accuracy`. Evaluasi multi-seed menggunakan `seed = 1, 2, 3` (`mean ± std`) |
| **Verifikasi `data_hash`** | Dihitung deterministik oleh `src.common.manifest.data_hash(f"split:{SEED_SPLIT}".encode())` atas berkas yang tercantum di `data/MANIFEST.json` |

---

## 2. Alur Pemotongan Jendela (`k+2` & Pembuangan 1 Detik Pertama)

1. **Ekstraksi Pose (`src/01_extract_pose.py`):**
   - Setiap frame `640×480` pada `10 fps` diekstrak menjadi `33` landmark `(x, y, z, visibility)`.
   - Jika MediaPipe gagal mendeteksi pose, koordinat diisi `0.0` dan ditandai `deteksi_ok = False` (tidak menghasilkan `NaN`/`Inf`).
2. **Penyelarasan Isyarat `k+2` & Pembuangan Fase Transisi (`src/02_prepare_dataset.py` & `src/protokol/data.py`):**
   - Partisipan berpindah ke postur target `k` setelah isyarat kondisi tampil, sehingga postur stabil kondisi `k` berada pada rentang waktu `[t_mulai_host, t_selesai_host]` milik kondisi `k+2` dalam blok dan partisipan yang sama.
   - Dari jendela kondisi `k+2` (`~80 frame` @ `10 fps`), **`BUANG_FRAME = 10` frame pertama (1 detik awal)** dibuang untuk menghilangkan gerakan transisi.
   - Frame gagal (`deteksi_ok=False`) diisi forward-fill, lalu panjang urutan disamakan menjadi tepat **`FRAME_VALID = 70` frame** (`[64, 70, 132]`).
3. **Fitur Tabular Non-DL (`X_fitur`):**
   - Selain tensor urutan pose `[64, 70, 132]`, tersedia `X_fitur` (`[64, 255]`) berupa statistik sudut 6 sendi utama (`24`), kecepatan 33 landmark (`99`), dan statistik posisi `x, y` (`132`) untuk jalur baseline non-DL (Random Forest / SVM / LDA).

---

## 3. Aturan Anti-Kebocoran & Integritas Split

- Satu partisipan memiliki seluruh kondisinya berada tepat di satu partisi (**Train**, **Val**, atau **Test**).
- Tidak ada pemisahan antar-frame dalam satu kondisi ataupun pembagian ulangan satu partisipan antara Train dan Val/Test, sehingga model benar-benar diuji pada **partisipan baru yang belum pernah dilihat saat pelatihan**.
- Pemilihan konfigurasi dan ablasi dilakukan menggunakan skor **Validasi** (`P02, P03`), sedangkan partisi **Test** (`P01, P08`) digunakan untuk evaluasi akhir sesuai prosedur evaluasi tim.

---

## 4. Kontrak Impor Seragam (`src.protokol.data`)

Seluruh jalur model (**CNN**, **AE**, **Transformer**, **TL**, **RNN**, dan **baseline/RF**) wajib memuat data melalui `src.protokol.data`:

```python
from src.protokol import data

# 1. Kontrak starter untuk evaluator & baseline (raw float32 [N, 70, 132])
X_tr, y_tr, X_va, y_va, X_te, y_te = data.muat()

# 2. Kontrak DataLoader & NumPy terstandar (normalisasi fit di Train saja)
#    - CNN / AE : format_cnn=True  -> (B, 132, 70)
#    - RNN / Transformer / TL : format_cnn=False -> (B, 70, 132)
#    - Non-DL (RF / MLP)      : mode="fitur"       -> (N, 255)
dl_tr, dl_va, dl_te, info = data.get_dataloaders(batch_size=16, format_cnn=True)
X_tr, y_tr, X_va, y_va, X_te, y_te = data.get_numpy_splits(mode="pose", format_cnn=False)

# 3. Verifikasi protokol & hash manifest
data_hash = data.get_data_hash()
```

---

## 5. Verifikasi `data_hash` dan `data/MANIFEST.json`

`data/MANIFEST.json` mendaftarkan berkas primer hasil pemrosesan yang dilacak repositori:
- `data/processed/dataset_kondisi.npz`
- `data/processed/label_bersih.csv`
- `data/processed/pose.npz`

Untuk memverifikasi integritas split, bentuk tensor, ketiadaan `NaN`/`Inf`, ketidakbocoran partisipan, dan kecocokan `data_hash`:

```bash
py -3.10 -m src.protokol.data
```

Catatan RULA: `src/protokol/data.py` menyediakan `ada_rula()` dan `muat_rula()` untuk regresi skor RULA sekunder. Apabila berkas `rula.csv` belum tersedia saat ekstraksi `02_prepare_dataset.py`, `ada_rula()` bernilai `False` dan metrik MAE RULA dicatat sebagai `null` (tidak tersedia) hingga data penilai RULA ditambahkan.
