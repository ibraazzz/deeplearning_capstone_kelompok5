"""run.py jalur Transformer (Transformer Encoder kecil atas patch waktu).

Taruh file ini di  models/<NIM>/run.py  (nama folder = NIM kamu), lalu jalankan dari akar repo:

    python models/<NIM>/run.py --seed 1            # latih + prediksi validasi
    python models/<NIM>/run.py --seed 1 --final    # sprint terakhir: + prediksi data uji (sekali)

Sesuai models/README.md: data lewat src.protokol.data.muat(), seed dari --seed,
prediksi ditulis ke results/<NIM>/, metrik dihitung penilai dosen (src.common.evaluate).
"""
from __future__ import annotations

import argparse
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))
from src.protokol import data  # noqa: E402

NIM = Path(__file__).resolve().parent.name
JALUR = "trf"  # nama jalur yang dikenal penilai: cnn | tl | rnn | trf | ae | baseline

# Hyperparameter awal (data kecil, jadi model dibuat ringan). Catat hasil pencarian di catatan.md.
HIPER = dict(patch=5, d_model=64, n_head=4, n_layer=2, ff=128, dropout=0.3,
             lr=1e-3, weight_decay=1e-2, batch=16, epoch=80, sabar=15, noise=0.02)


class PosisiSinus(nn.Module):
    """Positional encoding sinus (tanpa parameter latih)."""

    def __init__(self, d_model: int, maks: int = 512):
        super().__init__()
        pos = torch.arange(maks).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(maks, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class ModelTransformer(nn.Module):
    """Masukan (B, T, F) -> potong jadi patch waktu -> encoder -> token CLS -> 5 kelas."""

    def __init__(self, n_fitur: int, n_kelas: int, patch: int, d_model: int, n_head: int,
                 n_layer: int, ff: int, dropout: float):
        super().__init__()
        self.patch = patch
        self.proyeksi = nn.Linear(patch * n_fitur, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.posisi = PosisiSinus(d_model)
        lapis = nn.TransformerEncoderLayer(d_model, n_head, ff, dropout, batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(lapis, n_layer)
        self.norm = nn.LayerNorm(d_model)
        self.kepala = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_kelas))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, f = x.shape
        n = t // self.patch                                  # 70 frame / 5 = 14 patch
        x = x[:, : n * self.patch].reshape(b, n, self.patch * f)
        x = self.proyeksi(x)
        x = torch.cat([self.cls.expand(b, -1, -1), x], dim=1)
        x = self.encoder(self.posisi(x))
        return self.kepala(self.norm(x[:, 0]))


def macro_f1(y: np.ndarray, p: np.ndarray, n_kelas: int) -> float:
    f1 = []
    for c in range(n_kelas):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1))


def latih_dan_prediksi(seed: int, final: bool):
    torch.manual_seed(seed)
    np.random.seed(seed)
    h = HIPER

    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    n_kelas = len(data.POSTUR)

    # Normalisasi dari data latih saja (aturan PROTOKOL), diterapkan apa adanya ke val/uji.
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    norm = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)  # noqa: E731
    Ttr, Tva = norm(Xtr), norm(Xva)
    Tte = norm(Xte) if (final and Xte is not None) else None
    Ytr = torch.tensor(ytr, dtype=torch.long)

    model = ModelTransformer(Xtr.shape[2], n_kelas, h["patch"], h["d_model"], h["n_head"],
                             h["n_layer"], h["ff"], h["dropout"])
    # Bobot kelas (kebalikan frekuensi) untuk ketidakseimbangan kelas.
    jumlah = np.bincount(ytr, minlength=n_kelas).astype(np.float32)
    bobot = torch.tensor(jumlah.sum() / (n_kelas * np.maximum(jumlah, 1)), dtype=torch.float32)
    kriteria = nn.CrossEntropyLoss(weight=bobot, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=h["lr"], weight_decay=h["weight_decay"])
    jadwal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=h["epoch"])

    terbaik, state, sabar = -1.0, None, 0
    riwayat = []
    for ep in range(h["epoch"]):
        model.train()
        urut = torch.randperm(len(Ttr))
        total = 0.0
        for i in range(0, len(Ttr), h["batch"]):
            idx = urut[i : i + h["batch"]]
            xb = Ttr[idx] + h["noise"] * torch.randn_like(Ttr[idx])   # augmentasi derau ringan
            opt.zero_grad()
            loss = kriteria(model(xb), Ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(idx)
        jadwal.step()

        model.eval()
        with torch.no_grad():
            pv = model(Tva).argmax(1).numpy()
        f1 = macro_f1(np.asarray(yva), pv, n_kelas)
        riwayat.append((ep + 1, total / len(Ttr), f1))
        if f1 > terbaik:                                 # early stopping berdasarkan F1 macro val
            terbaik, sabar = f1, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            sabar += 1
            if sabar >= h["sabar"]:
                break

    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred_val = model(Tva).argmax(1).numpy()
        pred_test = model(Tte).argmax(1).numpy() if Tte is not None else None
    n_param = sum(p.numel() for p in model.parameters())
    return pred_val, pred_test, terbaik, riwayat, n_param


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--final", action="store_true", help="sprint terakhir: tulis juga pred_test")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    t0 = time.time()
    pred_val, pred_test, f1_val, riwayat, n_param = latih_dan_prediksi(a.seed, a.final)
    durasi = time.time() - t0

    keluar = AKAR / "results" / NIM
    keluar.mkdir(parents=True, exist_ok=True)
    np.save(keluar / "pred_val.npy", pred_val)

    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR,
                "--seed", str(a.seed), "--pred-val", str(keluar / "pred_val.npy"),
                "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat]
    if pred_test is not None:
        np.save(keluar / "pred_test.npy", pred_test)
        perintah += ["--pred-test", str(keluar / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)   # metrik dihitung penilai dosen

    print(f"epoch jalan: {len(riwayat)} | val F1 macro terbaik: {f1_val:.3f} | "
          f"parameter: {n_param:,} | durasi: {durasi:.1f} dtk")


if __name__ == "__main__":
    main()