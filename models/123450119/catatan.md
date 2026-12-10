\# Catatan Transformer (123450119) - Sprint 2



\## Model

Transformer Encoder kecil: patch waktu 5 frame (14 patch) + token CLS, d\_model 64, 2 lapis, 4 head, dropout 0,3, AdamW (lr 1e-3), bobot kelas, early stopping pada F1-makro validasi.



\## Ablation 1 - geser label (seed 1, validasi P02-P03)

| Varian | N latih | N val | F1-makro val | Akurasi val |

|---|---|---|---|---|

| A0: tanpa geser (kondisi k) | 40 | 20 | 0,286 | 0,350 |

| A1: geser k+2 (Sprint 1) | 32 | 16 | 0,869 | 0,875 |



Kesimpulan: tanpa geser F1 mendekati tebakan acak, dengan geser k+2 F1 naik jauh; koreksi label wajib.



\## Ablation 2 - representasi masukan (seed 1, data A1)

| Varian | Parameter | F1-makro val | Akurasi val |

|---|---|---|---|

| P0: keypoint mentah (132 dim) | 109.765 | 0,869 | 0,875 |

| P1: token sudut pose (12 dim) | 71.365 | 0,869 | 0,875 |



Kesimpulan: kinerja sama pada validasi 16 sampel, tetapi sudut pose memakai model sekitar 35% lebih kecil sehingga dipilih sebagai konfigurasi akhir. Kedua varian sama persis pada seed 1 (14 dari 16 benar), sehingga perbedaan keduanya belum dapat disimpulkan dari satu seed.



\## Konfigurasi akhir

Token sudut pose, seed 1, 2, 3 lewat penilai dosen (`models/123450119/run.py --fitur sudut`).

Hasil (rerata ± simpangan baku): val F1-makro \[...] ± \[...], val akurasi \[...] ± \[...] (lihat `results/123450119/ringkasan\_seed.json`).



\## Batas data

\- Validasi hanya 16 sampel (2 partisipan), jadi selisih kecil antar varian tidak bermakna.

\- `data.muat()` pada `main` masih pembagian sementara; ablation memakai pembagian per partisipan sendiri (latih P04-P07, validasi P02-P03, data uji tidak dipakai).

\- Data olahan tidak memuat skor RULA, sehingga bagian regresi (MAE) belum dikerjakan.

