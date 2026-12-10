"""Pemuat data kasus tim — Penilaian postur duduk."""
from __future__ import annotations

import numpy as np
from src.common import manifest

TUGAS = "klasifikasi"
FPS = 10
DURASI_S = 8
FRAME = FPS * DURASI_S
BUANG_FRAME = FPS
PARTISIPAN = tuple(f"P{i:02d}" for i in range(1, 9))
POSTUR = ("tegak", "membungkuk", "bersandar", "condong ke kiri", "condong ke kanan")
UJI_PARTISIPAN = ("P07", "P08")
VAL_ULANGAN = 2

_POSE = manifest.AKAR / "data" / "processed" / "dataset_kondisi.npz"
_SPLIT = manifest.AKAR / "data" / "processed" / "split_indices.npz"

def _muat_semua():
    with np.load(_POSE, allow_pickle=True) as arsip:
        X = np.asarray(arsip["X_pose"], dtype=np.float32)
        y = np.asarray(arsip["y_postur"], dtype=np.int64)

    with np.load(_SPLIT, allow_pickle=True) as split:
        idx_train = split["idx_train"].astype(int)
        idx_val = split["idx_val"].astype(int)
        idx_test = split["idx_test"].astype(int)

    return (
        X[idx_train], y[idx_train],
        X[idx_val], y[idx_val],
        X[idx_test], y[idx_test],
    )

def muat():
    return _muat_semua()

def muat_rula():
    raise NotImplementedError("Regresi RULA belum diimplementasikan di dataset_kondisi.npz")
