# AI_LOG — Tim 05 (Penilaian Postur Duduk)

Satu baris per pemakaian AI yang bermakna (ChatGPT, Claude, Copilot, Bravais, dan sejenisnya).
Ringkas dan jujur; transkrip penuh tidak diminta. Yang dinilai bukan "pakai AI atau tidak",
melainkan "mengerti atau tidak" — isi kolom terakhir dengan apa yang Anda ubah dari keluarannya.

| Tanggal | Siapa (NIM) | Alat | Kartu | Untuk apa (Ringkasan Prompt) | Ringkasan Keluaran AI | Apa yang diubah dari keluarannya |
|---|---|---|---|---|---|---|
| 2026-11-03 | 12345678 | Copilot | — | kerangka DataLoader | kerangka dasar DataLoader dan transformasi batch | ganti normalisasi, tambah seed worker |
| 2026-11-27 | 122450100 | Gemini | — | Kerangka preprocessing & training 1D-CNN | Skrip ekstraksi pose awal dan pelatihan 1D-CNN | Perbaikan offset `k+2`, split *subject-independent*, dan kriteria *early stopping* F1-Macro. |
| 2026-11-27 | 122450058 | DeepSeek | — | Membantu debugging error path `data.py`, penyesuaian arsitektur RNN, pembuatan skrip `train_rnn.py`, dan perbaikan `06_compare_models.py`. | Kerangka skrip `train_rnn.py`, opsi model RNN, dan pembaruan parser metrik. | Mengganti path dari `pose.npz` ke `dataset_kondisi.npz`, menambahkan argumen `--model` (LSTM/GRU), membuat grafik otomatis (training curves & confusion matrix), dan memperbaiki format pembacaan `metrics.json` agar LSTM/GRU muncul di grafik perbandingan. |
| 2026-12-02 | 123450119 | Claude | #1, #16 | Membaca papan sprint dan aturan penilaian baru, memeriksa kelengkapan kartu #1 dan #16, serta meninjau README, isi `rencana.yaml`, dan `AI_LOG`. | Ringkasan pemeriksaan kelengkapan kartu sprint dan aturan penilaian baru. | Menambahkan tautan `run.py` dan penjelasan jalur `src/train_transformer.py` di kartu #16 setelah mengecek kodenya sendiri. |
| 2026-12-10 | 122450100 | Antigravity (Gemini 4 Hydrogen) | #27 | Koreksi protokol Sprint 1 (`src/protokol/PROTOKOL.md`, `src/protokol/data.py`, `data/MANIFEST.json`) agar terintegrasi dengan `data/processed/`, aturan `k+2`, pembuangan 1 detik pertama, split anti-kebocoran `P04-07/P02-03/P01,P08`, dan verifikasi `data_hash`. | Menyarankan modul `src/protokol/data.py` seragam, pembaruan `MANIFEST.json` ke `data/processed/`, delegasi `src/dataset_loader.py`, dan perbaikan pemanggilan `src.common.baseline` di `run_all.py`. | Mengganti `__init__.py` memakai lazy `__getattr__` agar tidak memunculkan `RuntimeWarning` saat `python -m src.protokol.data`, mengeluarkan `split_indices.npz` dari `MANIFEST.json` supaya `data_hash` stabil, serta memastikan `ada_rula()` / `muat_rula()` aman saat `y_rula` belum tersedia. |
| 2026-12-10 | 122450100 | Antigravity (Gemini 4 Hydrogen) | #22 | Penyempurnaan 1D-CNN (`ResSE-1DCNN`), studi ablasi >= 2 (arsitektur/kernel & regularisasi/optimasi), evaluasi 3 seed (`1, 2, 3`), integrasi `models/122450100/run.py` dengan `run_all.py`, serta ekspor metrik & grafik di `results/122450100/`. | Menghasilkan `ResSE-1DCNN` di `src/_03_cnn_model.py`, skrip `src/07_cnn_sprint2_ablation.py`, dan wrapper `models/122450100/run.py`. | Menyesuaikan `KONFIG_FINAL_SPRINT2` agar cocok dengan pemenang seleksi validasi berbasis GPU (`ablasi1d_res_se_relpose`), mengganti padding augmentasi dari `torch.roll` menjadi edge-padding agar ujung sekuens tidak melingkar, dan mencatat `MAE RULA = null` secara eksplisit karena `rula.csv` belum tersedia. |
Satu baris untuk setiap penggunaan AI yang bermakna (ChatGPT, Claude, Gemini, DeepSeek, Copilot, Bravais, dan sejenisnya).

Pencatatan dilakukan secara ringkas dan jujur. Transkrip percakapan lengkap tidak diperlukan. Setiap anggota bertanggung jawab mencatat penggunaan AI serta menjelaskan pemeriksaan, penyesuaian, atau perubahan yang dilakukan terhadap keluarannya.

| Tanggal | Siapa (NIM) | Alat | Untuk apa | Apa yang diubah dari keluarannya |
|---|---|---|---|---|
| 2026-11-27 | 122450100 | Gemini | Membantu penyusunan kerangka preprocessing dan training 1D-CNN. | Memperbaiki offset `k+2`, split *subject-independent*, dan kriteria *early stopping* berdasarkan F1-Macro. |
| 2026-11-27 | 122450058 | DeepSeek | Membantu debugging error path `data.py`, penyesuaian arsitektur RNN, pembuatan skrip `train_rnn.py`, dan perbaikan `06_compare_models.py`. | Mengganti path dari `pose.npz` ke `dataset_kondisi.npz`, menambahkan argumen `--model` (LSTM/GRU), membuat grafik *training curves* dan *confusion matrix*, serta memperbaiki pembacaan `metrics.json` untuk grafik perbandingan. |
| 2026-12-02 | 123450119 | Claude | Membaca papan sprint dan aturan penilaian baru, memeriksa kelengkapan kartu #1 dan #16, serta meninjau README, `rencana.yaml`, dan AI_LOG. | Menambahkan tautan `run.py` atau penjelasan jalur `src/train_transformer.py` pada kartu #16 setelah memeriksa kode secara mandiri. |
| 2026-12-10 | 122450033 | ChatGPT | Membantu pekerjaan integrasi repositori, peninjauan dan penyusunan README, pemeriksaan konfigurasi `.gitignore`, audit kebersihan Git, serta perapian dokumentasi proyek. | Menyesuaikan README dengan struktur dan hasil eksperimen repositori, memeriksa status pelacakan berkas menggunakan perintah Git, mempertahankan `data/MANIFEST.json`, serta memastikan data preprocessing dan artefak eksperimen tidak ikut dilacak Git. |

## Catatan

1. Setiap anggota bertanggung jawab atas kebenaran informasi penggunaan AI yang dicatat atas namanya.
2. Keluaran AI perlu diperiksa dan disesuaikan dengan kode, data, protokol, serta kebutuhan proyek.
3. Penggunaan AI sebagai alat bantu tidak menggantikan pemahaman dan tanggung jawab anggota terhadap hasil pekerjaan.
4. Catatan ini diperbarui apabila terdapat penggunaan AI bermakna lainnya selama pengerjaan proyek.
