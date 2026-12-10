# Audit Integrasi AE (Read-only)

Audit ini tidak melatih ulang model dan tidak mengubah file bersama.

## Keberadaan berkas

| Berkas | Ada | Ukuran (byte) |
|---|---:|---:|
| `manifest` | True | 636 |
| `dataset_kondisi` | True | 2004611 |
| `label_bersih` | True | 4728 |
| `split_indices` | True | 2160 |
| `pose` | True | 3942127 |

## Pemeriksaan

- **manifest_expected_files:** `["data/pose.npz", "data/label.csv"]`
- **manifest_paths_exist:** `{"data/pose.npz": false, "data/label.csv": false}`
- **label_rows:** `64`
- **label_columns:** `["no", "no_target_rekaman", "partisipan", "postur", "label_idx", "t_mulai_host", "t_selesai_host", "n_frame_asli", "n_frame_valid", "deteksi_persen"]`
- **participant_counts:** `{"P01": 8, "P02": 8, "P03": 8, "P04": 8, "P05": 8, "P06": 8, "P07": 8, "P08": 8}`
- **label_idx_counts:** `{"0": 13, "1": 14, "2": 12, "3": 12, "4": 13}`
- **has_repetition_column:** `false`
- **dataset_keys_shapes:** `{"X_pose": [64, 70, 132], "X_fitur": [64, 255], "y_postur": [64], "kelas": [5]}`
- **dataset_label_count:** `64`
- **dataset_label_count_matches_csv:** `true`
- **dataset_labels_match_csv:** `true`
- **split_shapes:** `{"idx_train": [32], "idx_val": [16], "idx_test": [16], "partisipan_train": [4], "partisipan_val": [2], "partisipan_test": [2]}`
- **idx_train_count:** `32`
- **idx_val_count:** `16`
- **idx_test_count:** `16`
- **split_overlap:** `{"train_val": [], "train_test": [], "val_test": []}`
- **split_total:** `64`
- **train_participants_match_indices:** `true`
- **train_participants_from_indices:** `["P04", "P05", "P06", "P07"]`
- **val_participants_match_indices:** `true`
- **val_participants_from_indices:** `["P02", "P03"]`
- **test_participants_match_indices:** `true`
- **test_participants_from_indices:** `["P01", "P08"]`

## Prediksi validation

- **seed_1:** ada=True, jumlah=16
- **seed_2:** ada=True, jumlah=16
- **seed_3:** ada=True, jumlah=16

## Batasan

- Audit ini tidak membuat metrics.json resmi dan tidak menghitung data_hash.
- Jika manifest menunjuk data/pose.npz dan data/label.csv yang tidak tersedia, evaluator resmi belum dapat dinyatakan valid.
