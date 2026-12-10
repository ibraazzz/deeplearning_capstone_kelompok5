"""run.py jalur Transformer (Transformer Encoder kecil atas patch waktu) - Sprint 2.

Taruh di  models/<NIM>/run.py  (nama folder = NIM), jalankan dari akar repo:

    python models/<NIM>/run.py --seed 1                    # fitur keypoint mentah (Sprint 1)
    python models/<NIM>/run.py --seed 1 --fitur sudut      # token sudut pose
    python models/<NIM>/run.py --rangkum                   # rerata +- simpangan baku dari seed yang ada

Sesuai models/README.md: data lewat src.protokol.data.muat(), seed dari --seed,
prediksi ke results/<NIM>/, metrik dihitung penilai dosen (src.common.evaluate).
Hasil tiap seed disimpan di metrics_seed<N>.json; metrics.json selalu salinan seed 1.
JANGAN memakai --final pada Sprint 2 (data uji belum boleh dibuka).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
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

HIPER = dict(patch=5, d_model=64, n_head=4, n_layer=2, ff=128, dropout=0.3,
             lr=1e-3, weight_decay=1e-2, batch=16, epoch=80, sabar=15, noise=0.02)


# ---------------------------------------------------------------- fitur sudut pose
def _sudut(a: np.ndarray, v: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sudut (radian) di titik v antara arah v->a dan v->b."""
    p, q = a - v, b - v
    cos = (p * q).sum(-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1) + 1e-6)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def fitur_sudut(X: np.ndarray) -> np.ndarray:
    """(N, 70, 132) keypoint mentah -> (N, 70, 12) fitur sudut dan rasio pose per frame."""
    kp = np.asarray(X, dtype=np.float32).reshape(X.shape[0], X.shape[1], 33, 4)
    xy, z = kp[..., :2], kp[..., 2]
    ls, rs, lh, rh = xy[:, :, 11], xy[:, :, 12], xy[:, :, 23], xy[:, :, 24]
    ms, mh = (ls + rs) / 2, (lh + rh) / 2
    lebar = np.linalg.norm(rs - ls, axis=-1) + 1e-6          # lebar bahu
    batang = ms - mh                                         # pinggul -> bahu
    panjang = np.linalg.norm(batang, axis=-1) + 1e-6
    f = [
        np.arctan2(rs[..., 1] - ls[..., 1], rs[..., 0] - ls[..., 0]),    # kemiringan bahu
        np.arctan2(rh[..., 1] - lh[..., 1], rh[..., 0] - lh[..., 0]),    # kemiringan pinggul
        np.arctan2(batang[..., 0], -batang[..., 1]),                     # condong badan ke samping
        ((z[:, :, 11] + z[:, :, 12]) / 2 - (z[:, :, 23] + z[:, :, 24]) / 2) / panjang,  # depan-belakang
        (xy[:, :, 0, 0] - ms[..., 0]) / lebar,                           # kepala geser ke samping
        (xy[:, :, 0, 1] - ms[..., 1]) / lebar,                           # kepala naik/turun
        panjang / lebar,                                                 # rasio batang terhadap bahu
        _sudut(xy[:, :, 11], xy[:, :, 13], xy[:, :, 15]),                # siku kiri
        _sudut(xy[:, :, 12], xy[:, :, 14], xy[:, :, 16]),                # siku kanan
        _sudut(xy[:, :, 11], xy[:, :, 23], xy[:, :, 25]),                # pinggul kiri
        _sudut(xy[:, :, 12], xy[:, :, 24], xy[:, :, 26]),                # pinggul kanan
        lebar,                                                           # lebar bahu (jarak ke kamera)
    ]
    return np.stack(f, axis=-1).astype(np.float32)


# ---------------------------------------------------------------- model
class PosisiSinus(nn.Module):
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
    """Masukan (B, T, F) -> patch waktu -> encoder -> token CLS -> kelas."""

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


def latih(Xtr, ytr, Xva, yva, seed: int, Xte=None):
    """Latih dengan early stopping pada F1 macro validasi. Kembalikan prediksi dan F1 terbaik."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    h = HIPER
    n_kelas = len(data.POSTUR)

    mu = Xtr.mean(axis=(0, 1), keepdims=True)                 # normalisasi dari data latih saja
    sd = Xtr.std(axis=(0, 1), keepdims=True) + 1e-6
    norm = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)  # noqa: E731
    Ttr, Tva = norm(Xtr), norm(Xva)
    Tte = norm(Xte) if Xte is not None else None
    Ytr = torch.tensor(ytr, dtype=torch.long)

    model = ModelTransformer(Xtr.shape[2], n_kelas, h["patch"], h["d_model"], h["n_head"],
                             h["n_layer"], h["ff"], h["dropout"])
    jumlah = np.bincount(ytr, minlength=n_kelas).astype(np.float32)
    bobot = torch.tensor(jumlah.sum() / (n_kelas * np.maximum(jumlah, 1)), dtype=torch.float32)
    kriteria = nn.CrossEntropyLoss(weight=bobot, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=h["lr"], weight_decay=h["weight_decay"])
    jadwal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=h["epoch"])

    terbaik, state, sabar, riwayat = -1.0, None, 0, []
    for ep in range(h["epoch"]):
        model.train()
        urut = torch.randperm(len(Ttr))
        total = 0.0
        for i in range(0, len(Ttr), h["batch"]):
            idx = urut[i: i + h["batch"]]
            xb = Ttr[idx] + h["noise"] * torch.randn_like(Ttr[idx])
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
        if f1 > terbaik:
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


def latih_dan_prediksi(seed: int, final: bool, fitur: str):
    Xtr, ytr, Xva, yva, Xte, yte = data.muat()
    if fitur == "sudut":
        Xtr, Xva = fitur_sudut(Xtr), fitur_sudut(Xva)
        Xte = fitur_sudut(Xte) if Xte is not None else None
    return latih(Xtr, ytr, Xva, yva, seed, Xte if (final and Xte is not None) else None)


# ---------------------------------------------------------------- ringkasan seed
def rangkum(keluar: Path) -> None:
    berkas = sorted(keluar.glob("metrics_seed*.json"))
    if not berkas:
        sys.exit("Belum ada metrics_seed*.json. Jalankan run.py dengan --seed 1, 2, 3 dulu.")
    hasil = [json.loads(b.read_text(encoding="utf-8")) for b in berkas]
    hash_unik = {h.get("data_hash") for h in hasil}
    ringkas = {"seed": [h["seed"] for h in hasil], "data_hash_sama": len(hash_unik) == 1}
    for k in ("val_acc", "val_macro_f1"):
        v = np.array([h["metrik"][k] for h in hasil], dtype=float)
        sd = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        ringkas[k] = {"rerata": round(float(v.mean()), 4), "simpangan_baku": round(sd, 4),
                      "nilai": [round(float(x), 4) for x in v]}
    (keluar / "ringkasan_seed.json").write_text(json.dumps(ringkas, indent=2) + "\n", encoding="utf-8")
    print(f"seed: {ringkas['seed']} | data_hash sama: {ringkas['data_hash_sama']}")
    for k in ("val_acc", "val_macro_f1"):
        print(f"{k}: {ringkas[k]['rerata']:.4f} +- {ringkas[k]['simpangan_baku']:.4f}  {ringkas[k]['nilai']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--fitur", choices=["mentah", "sudut"], default="mentah")
    ap.add_argument("--final", action="store_true", help="JANGAN dipakai pada Sprint 2")
    ap.add_argument("--rangkum", action="store_true", help="rerata +- simpangan baku semua seed")
    ap.add_argument("--perangkat", default="cpu laptop")
    a = ap.parse_args()

    keluar = AKAR / "results" / NIM
    keluar.mkdir(parents=True, exist_ok=True)
    if a.rangkum:
        rangkum(keluar)
        return
    if a.seed is None:
        ap.error("--seed wajib (atau pakai --rangkum)")

    t0 = time.time()
    pred_val, pred_test, f1_val, riwayat, n_param = latih_dan_prediksi(a.seed, a.final, a.fitur)
    durasi = time.time() - t0

    np.save(keluar / "pred_val.npy", pred_val)
    out = keluar / f"metrics_seed{a.seed}.json"
    perintah = [sys.executable, "-m", "src.common.evaluate", "--nim", NIM, "--model", JALUR,
                "--seed", str(a.seed), "--pred-val", str(keluar / "pred_val.npy"),
                "--durasi", f"{durasi:.1f}", "--perangkat", a.perangkat, "--out", str(out)]
    if pred_test is not None:
        np.save(keluar / "pred_test.npy", pred_test)
        perintah += ["--pred-test", str(keluar / "pred_test.npy")]
    subprocess.run(perintah, check=True, cwd=AKAR)           # metrik dihitung penilai dosen
    if a.seed == 1:
        shutil.copy(out, keluar / "metrics.json")             # metrics.json = seed 1

    print(f"fitur: {a.fitur} | epoch jalan: {len(riwayat)} | val F1 macro terbaik: {f1_val:.3f} | "
          f"parameter: {n_param:,} | durasi: {durasi:.1f} dtk")


if __name__ == "__main__":
    main()
