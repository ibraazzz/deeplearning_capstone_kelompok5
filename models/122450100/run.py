"""Wrapper resmi model 1D-CNN (NIM: 122450100) untuk evaluasi & ``run_all.py``.

Penggunaan:
    python models/122450100/run.py --seed 1
    python models/122450100/run.py --seed 3 --final
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

AKAR = Path(__file__).resolve().parents[2]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src._03_cnn_model import KONFIG_FINAL_SPRINT2, latih_dan_evaluasi_konfigurasi  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "cnn"


def latih_dan_prediksi(seed: int, final: bool) -> tuple[np.ndarray, np.ndarray | None]:
    """Latih ResSE-1DCNN Sprint 2 pada data protokol dan kembalikan (pred_val, pred_test|None)."""
    # Pastikan protokol terverifikasi sebelum pelatihan
    data.split_per_partisipan()
    hasil = latih_dan_evaluasi_konfigurasi(KONFIG_FINAL_SPRINT2, seed=seed)
    pred_val = np.asarray(hasil["pred_val"], dtype=np.int64)
    pred_test = np.asarray(hasil["pred_test"], dtype=np.int64) if final else None
    return pred_val, pred_test


def main() -> None:
    perangkat_default = "cuda" if torch.cuda.is_available() else "cpu laptop"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: evaluasi data uji sekali")
    ap.add_argument("--perangkat", default=perangkat_default)
    a = ap.parse_args()

    t0 = time.perf_counter()
    pred_val, pred_test = latih_dan_prediksi(a.seed, a.final)
    durasi = time.perf_counter() - t0

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    pred_val_path = out / "pred_val.npy"
    np.save(pred_val_path, pred_val)

    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM,
        "--model", JALUR,
        "--seed", str(a.seed),
        "--pred-val", str(pred_val_path),
        "--durasi", f"{durasi:.1f}",
        "--perangkat", a.perangkat,
    ]
    if pred_test is not None:
        pred_test_path = out / "pred_test.npy"
        np.save(pred_test_path, pred_test)
        perintah += ["--pred-test", str(pred_test_path)]

    subprocess.run(perintah, check=True, cwd=AKAR)


if __name__ == "__main__":
    main()
