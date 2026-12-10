"""
src/dataset_loader.py
=====================
Tim 05 – Penilaian Postur Duduk
Wrapper kompatibilitas yang meneruskan pemuatan & pemisahan data ke protokol resmi
tim di ``src/protokol/data.py`` (Tiket #27).

Semua jalur model (CNN, AE, RNN, Transformer, TL, dan baseline RF) dapat mengimpor
langsung dari ``src.protokol.data`` maupun melalui modul ini dengan hasil identik.
"""
from __future__ import annotations

from src.protokol.data import (  # noqa: F401
    DATASET_NPZ,
    KELAS,
    LABEL_CSV,
    N_KELAS,
    PARTISIPAN_TEST,
    PARTISIPAN_TRAIN,
    PARTISIPAN_VAL,
    SEED,
    SPLIT_NPZ,
    SplitInfo,
    _validasi_split,
    get_data_hash,
    get_dataloaders,
    get_numpy_splits,
    normalisasi_train_only,
    split_per_partisipan,
    verifikasi_split,
)

if __name__ == "__main__":
    verifikasi_split()
