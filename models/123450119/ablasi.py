"""ablasi.py - ablation Sprint 2 jalur Transformer (satu seed, tanpa data uji).

Taruh di models/<NIM>/ablasi.py (satu folder dengan run.py), jalankan dari akar repo:

    python models/<NIM>/ablasi.py

Tiga percobaan, semuanya seed 1, dievaluasi pada partisipan validasi P02-P03 dan dilatih pada
P04-P07 (pembagian per partisipan, sama untuk semua varian). Data uji (P01, P08) TIDAK dipakai.

  Ablation 1  A0: bingkai di dalam kondisi k (tanpa geser)   vs   A1: bingkai kondisi k+2 (Sprint 1)
  Ablation 2  P0: keypoint mentah (132 dimensi)              vs   P1: token sudut pose (12 dimensi)
              (keduanya pada data A1)

Hasil dicetak, lalu ditulis ke results/<NIM>/ablation.json dan results/<NIM>/ablation.md
(tabel siap disalin ke models/<NIM>/catatan.md).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R  # noqa: E402  (model, latih, fitur_sudut dari run.py)

NIM = R.NIM
TRAIN_P = ["P04", "P05", "P06", "P07"]
VAL_P = ["P02", "P03"]
SEED = 1
KELAS = ["tegak", "membungkuk", "bersandar", "condong ke kiri", "condong ke kanan"]


def muat_prep():
    """Muat src/02_prepare_dataset.py (namanya diawali angka, jadi lewat importlib)."""
    spec = importlib.util.spec_from_file_location("prep", AKAR / "src" / "02_prepare_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bangun(prep, geser: int):
    """Susun dataset kondisi dengan label kondisi k dipasangkan dengan bingkai kondisi k+geser."""
    pose = AKAR / "data" / "pose.npz"
    if not pose.exists():
        pose = AKAR / "data" / "processed" / "pose.npz"
    with np.load(pose) as z:
        kp, t, ok = z["keypoints"], z["t_host"], z["deteksi_ok"]
    df = pd.read_csv(AKAR / "data" / "label.csv").sort_values("t_mulai_host").reset_index(drop=True)

    X, y, p = [], [], []
    for i in range(len(df)):
        j = i + geser
        if j >= len(df):
            continue
        a, b = df.iloc[i], df.iloc[j]
        if b["partisipan"] != a["partisipan"] or b["blok"] != a["blok"]:
            continue
        kp_valid, _, _ = prep.potong_frame_kondisi(t, kp, ok, float(b["t_mulai_host"]),
                                                   float(b["t_selesai_host"]))
        X.append(kp_valid.reshape(prep.N_VALID, -1))
        y.append(KELAS.index(a["postur"]))
        p.append(a["partisipan"])
    return np.stack(X).astype(np.float32), np.array(y), np.array(p)


def bagi(X, y, p):
    tr = np.isin(p, TRAIN_P)
    va = np.isin(p, VAL_P)
    return X[tr], y[tr], X[va], y[va]


def jalankan(nama: str, X, y, p, fitur: str) -> dict:
    Xtr, ytr, Xva, yva = bagi(X, y, p)
    if fitur == "sudut":
        Xtr, Xva = R.fitur_sudut(Xtr), R.fitur_sudut(Xva)
    pred_val, _, f1, riwayat, n_param = R.latih(Xtr, ytr, Xva, yva, SEED)
    acc = float((pred_val == yva).mean())
    hasil = {"varian": nama, "n_latih": int(len(ytr)), "n_val": int(len(yva)),
             "val_f1_macro": round(float(f1), 4), "val_acc": round(acc, 4),
             "epoch_jalan": len(riwayat), "parameter": int(n_param)}
    print(f"  {nama:<34} latih={hasil['n_latih']:>3} val={hasil['n_val']:>3} "
          f"F1-makro={hasil['val_f1_macro']:.3f} akurasi={hasil['val_acc']:.3f}")
    return hasil


def tabel(judul: str, baris: list[dict]) -> str:
    out = [f"**{judul}**", "", "| Varian | N latih | N val | F1-makro val | Akurasi val |",
           "|---|---|---|---|---|"]
    for b in baris:
        out.append(f"| {b['varian']} | {b['n_latih']} | {b['n_val']} | {b['val_f1_macro']:.3f} | "
                   f"{b['val_acc']:.3f} |")
    return "\n".join(out)


def main() -> None:
    prep = muat_prep()
    print("Menyusun data A0 (tanpa geser) dan A1 (k+2) ...")
    X0, y0, p0 = bangun(prep, 0)
    X1, y1, p1 = bangun(prep, 2)
    print(f"  A0: {len(y0)} kondisi | A1: {len(y1)} kondisi (Sprint 1 = 64)")

    print("\nAblation 1: geser label")
    a0 = jalankan("A0: tanpa geser (kondisi k)", X0, y0, p0, "mentah")
    a1 = jalankan("A1: geser k+2 (Sprint 1)", X1, y1, p1, "mentah")
    print("\nAblation 2: representasi masukan (data A1)")
    p0_ = a1 | {"varian": "P0: keypoint mentah (132 dim)"}
    p1_ = jalankan("P1: token sudut pose (12 dim)", X1, y1, p1, "sudut")

    keluar = AKAR / "results" / NIM
    keluar.mkdir(parents=True, exist_ok=True)
    semua = {"seed": SEED, "split": {"latih": TRAIN_P, "val": VAL_P},
             "ablation_1": [a0, a1], "ablation_2": [p0_, p1_]}
    (keluar / "ablation.json").write_text(json.dumps(semua, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    md = (tabel("Ablation 1 - geser label (seed 1)", [a0, a1]) + "\n\n" +
          tabel("Ablation 2 - representasi masukan (seed 1)", [p0_, p1_]) + "\n")
    (keluar / "ablation.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Disimpan: {keluar / 'ablation.json'} dan {keluar / 'ablation.md'}")


if __name__ == "__main__":
    main()
