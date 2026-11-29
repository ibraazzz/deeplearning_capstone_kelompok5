"""src/train_transformer.py — jalur Transformer (cara tim: dataset_loader + results/transformer/).

Jalankan dari akar repo:
    python src/train_transformer.py --seed 1

Keluaran di results/transformer/:
    best_transformer.pt (tidak masuk Git), metrics.json, tambahan.json,
    classification_report.txt, confusion_matrix.png, training_curves.png
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))
from src.dataset_loader import KELAS, get_dataloaders  # noqa: E402

OUT = AKAR / "results" / "transformer"
N_KELAS = len(KELAS)

# Hyperparameter awal (data kecil, jadi model dibuat ringan).
HIPER = dict(patch=5, d_model=64, n_head=4, n_layer=2, ff=128, dropout=0.3,
             lr=1e-3, weight_decay=1e-2, batch=16, epoch=80, sabar=15, noise=0.02)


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
    """(B, 70, 132) -> patch waktu -> Linear -> +posisi -> Encoder -> token CLS -> 5 kelas."""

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


def kumpul(dl):
    xs, ys = zip(*[(x, y) for x, y in dl])
    return torch.cat(xs), torch.cat(ys)


def prediksi(model, X):
    model.eval()
    with torch.no_grad():
        return model(X).argmax(1).numpy()


def ringkas(y, p):
    lab = list(range(N_KELAS))
    return {
        "acc": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=lab, average="macro", zero_division=0)),
        "precision": float(precision_score(y, p, labels=lab, average="macro", zero_division=0)),
        "recall": float(recall_score(y, p, labels=lab, average="macro", zero_division=0)),
        "f1_rinci": {k: float(v) for k, v in zip(
            KELAS, f1_score(y, p, labels=lab, average=None, zero_division=0))},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    h = HIPER
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    t0 = time.time()

    dl_tr, dl_va, dl_te, info = get_dataloaders(batch_size=h["batch"], format_cnn=False)
    Xtr, ytr = kumpul(dl_tr)
    Xva, yva = kumpul(dl_va)
    Xte, yte = kumpul(dl_te)

    model = ModelTransformer(Xtr.shape[2], N_KELAS, h["patch"], h["d_model"], h["n_head"],
                             h["n_layer"], h["ff"], h["dropout"])
    jumlah = np.bincount(ytr.numpy(), minlength=N_KELAS).astype(np.float32)
    bobot = torch.tensor(jumlah.sum() / (N_KELAS * np.maximum(jumlah, 1)), dtype=torch.float32)
    kriteria = nn.CrossEntropyLoss(weight=bobot, label_smoothing=0.1)   # penanganan class imbalance
    opt = torch.optim.AdamW(model.parameters(), lr=h["lr"], weight_decay=h["weight_decay"])
    jadwal = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=h["epoch"])

    terbaik, state, ep_terbaik, sabar = -1.0, None, 0, 0
    riwayat = []
    for ep in range(1, h["epoch"] + 1):
        model.train()
        total = 0.0
        for xb, yb in dl_tr:
            xb = xb + h["noise"] * torch.randn_like(xb)         # augmentasi derau ringan
            opt.zero_grad()
            loss = kriteria(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(yb)
        jadwal.step()

        f1 = ringkas(yva.numpy(), prediksi(model, Xva))["macro_f1"]
        riwayat.append({"epoch": ep, "loss": total / len(ytr), "val_f1": f1})
        if f1 > terbaik:                                         # early stopping: Validation F1-Macro
            terbaik, ep_terbaik, sabar = f1, ep, 0
            state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            sabar += 1
            if sabar >= h["sabar"]:
                break

    model.load_state_dict(state)
    pv, pt = prediksi(model, Xva), prediksi(model, Xte)
    rv, rt = ringkas(yva.numpy(), pv), ringkas(yte.numpy(), pt)
    durasi = time.time() - t0
    n_param = sum(p.numel() for p in model.parameters())

    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(state, OUT / "best_transformer.pt")

    metrics = {
        "metrik": {
            # kunci yang dibaca 06_compare_models.py (format tim)
            "val_acc": rv["acc"], "val_macro_f1": rv["macro_f1"],
            "test_acc": rt["acc"], "test_macro_f1": rt["macro_f1"],
            # kunci sesuai prompt tim (precision/recall = macro pada data uji)
            "val_f1_macro": rv["macro_f1"], "test_f1_macro": rt["macro_f1"],
            "val_accuracy": rv["acc"], "test_accuracy": rt["acc"],
            "precision": rt["precision"], "recall": rt["recall"],
        },
        "seed": a.seed, "perangkat": "cpu laptop", "model": "transformer",
        "n_val": int(len(yva)), "n_test": int(len(yte)), "durasi_detik": round(durasi, 1),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    tambahan = {"jalur": "transformer", "seed": a.seed, "hiper": h, "parameter": int(n_param),
                "epoch_terbaik": ep_terbaik, "val_f1_makro": rv["macro_f1"],
                "val_f1_rinci": rv["f1_rinci"], "test_f1_makro": rt["macro_f1"],
                "test_f1_rinci": rt["f1_rinci"], "riwayat": riwayat}
    (OUT / "tambahan.json").write_text(json.dumps(tambahan, indent=2) + "\n", encoding="utf-8")

    lab = list(range(N_KELAS))
    with open(OUT / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("=== VALIDASI ===\n" + classification_report(
            yva.numpy(), pv, labels=lab, target_names=KELAS, zero_division=0))
        f.write("\n=== UJI ===\n" + classification_report(
            yte.numpy(), pt, labels=lab, target_names=KELAS, zero_division=0))

    cm = confusion_matrix(yte.numpy(), pt, labels=lab)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ConfusionMatrixDisplay(cm, display_labels=KELAS).plot(ax=ax, cmap="Blues", xticks_rotation=40,
                                                          colorbar=False)
    ax.set_title("Transformer - Confusion Matrix (Uji)")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot([r["epoch"] for r in riwayat], [r["loss"] for r in riwayat], color="tab:red")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss latih", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot([r["epoch"] for r in riwayat], [r["val_f1"] for r in riwayat], color="tab:blue")
    ax2.set_ylabel("Val F1-Macro", color="tab:blue")
    ax1.set_title("Transformer - Training Curves")
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=150)
    plt.close(fig)

    print(f"Val F1-Macro: {rv['macro_f1']:.3f} | Test F1-Macro: {rt['macro_f1']:.3f} | "
          f"epoch terbaik: {ep_terbaik} | parameter: {n_param:,} | durasi: {durasi:.1f} dtk")
    print(f"Hasil disimpan di {OUT}")


if __name__ == "__main__":
    main()