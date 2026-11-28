
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)
from torch.utils.data import DataLoader, TensorDataset

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

RESULTS_DIR = AKAR / "results" / "ae"

KELAS = [
    "tegak",
    "membungkuk",
    "bersandar",
    "condong ke kiri",
    "condong ke kanan",
]
N_KELAS = len(KELAS)


# =====================================================
# 1. ARSITEKTUR AUTOENCODER
# =====================================================

class ModelAE(nn.Module):

    def __init__(
        self,
        in_channels=132,
        laten_dim=32,
        dropout=0.3,
        n_kelas=N_KELAS,
    ):
        super().__init__()

        self.laten_dim = laten_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.GroupNorm(8, 64),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(64, 96, kernel_size=3, padding=1),
            nn.GroupNorm(8, 96),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(8),
        )

        self.fc_laten = nn.Linear(96 * 8, laten_dim)

        # Decoder
        self.fc_decode = nn.Linear(laten_dim, 96 * 8)

        self.decoder = nn.Sequential(
            nn.Conv1d(96, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(64, in_channels, kernel_size=3, padding=1),
        )

        # Classifier
        self.kepala = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(laten_dim, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, n_kelas),
        )

    def encode(self, x):
        h = self.encoder(x)
        z = self.fc_laten(h.flatten(1))
        return z

    def decode(self, z):
        h = F.relu(self.fc_decode(z))
        h = h.view(-1, 96, 8)
        h = F.interpolate(
            h,
            size=70,
            mode="linear",
            align_corners=False,
        )
        return self.decoder(h)

    def forward(self, x):
        z = self.encode(x)
        logits = self.kepala(z)
        rekon = self.decode(z)

        return logits, rekon


# =====================================================
# 2. FUNGSI EVALUASI
# =====================================================

@torch.no_grad()
def evaluasi(model, loader, device):

    model.eval()

    semua_pred = []
    semua_true = []

    for X, y in loader:

        X = X.to(device)

        logits, _ = model(X)
        pred = logits.argmax(dim=1)

        semua_pred.extend(pred.cpu().numpy())
        semua_true.extend(y.numpy())

    y_true = np.asarray(semua_true)
    y_pred = np.asarray(semua_pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "y_true": y_true,
        "y_pred": y_pred,
    }


# =====================================================
# 3. TRAINING
# =====================================================

def latih_ae(
    seed=1,
    epoch=100,
    lr=1e-3,
    batch=8,
    wd=1e-4,
    dropout=0.3,
    patience=20,
    lambda_rekon=0.5,
):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\n[TRAINING AUTOENCODER]")
    print("Device:", device)
    print("Seed:", seed)

    from src.dataset_loader import get_numpy_splits

    X_tr, y_tr, X_va, y_va, X_te, y_te = get_numpy_splits(
        mode="pose",
        format_cnn=True,
    )

    print("Train:", X_tr.shape)
    print("Val  :", X_va.shape)
    print("Test :", X_te.shape)

    # DataLoader
    def buat_loader(X, y, shuffle=False):

        dataset = TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.long),
        )

        generator = torch.Generator()
        generator.manual_seed(seed)

        return DataLoader(
            dataset,
            batch_size=batch,
            shuffle=shuffle,
            generator=generator if shuffle else None,
            num_workers=0,
        )

    dl_train = buat_loader(X_tr, y_tr, True)
    dl_val = buat_loader(X_va, y_va)
    dl_test = buat_loader(X_te, y_te)

    # Class weights: dihitung dari train saja
    jumlah = np.bincount(y_tr, minlength=N_KELAS)

    bobot = len(y_tr) / (
        N_KELAS * np.maximum(jumlah, 1)
    )

    bobot_kelas = torch.tensor(
        bobot,
        dtype=torch.float32,
        device=device,
    )

    print("Distribusi kelas:", jumlah)
    print("Bobot kelas:", bobot)

    # Model
    model = ModelAE(dropout=dropout).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=wd,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epoch,
    )

    terbaik = {
        "f1": -1,
        "epoch": 0,
        "state": None,
    }

    riwayat = []
    tanpa_perbaikan = 0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    waktu_mulai = time.perf_counter()

    # Training loop
    for e in range(1, epoch + 1):

        model.train()

        total_loss = 0
        total_rekon = 0
        total_cls = 0
        jumlah_data = 0

        for X, y in dl_train:

            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits, rekon = model(X)

            loss_cls = F.cross_entropy(
                logits,
                y,
                weight=bobot_kelas,
            )

            loss_rekon = F.mse_loss(rekon, X)

            loss = loss_cls + lambda_rekon * loss_rekon

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            n = len(X)

            total_loss += loss.item() * n
            total_rekon += loss_rekon.item() * n
            total_cls += loss_cls.item() * n
            jumlah_data += n

        scheduler.step()

        train_loss = total_loss / jumlah_data
        rekon_loss = total_rekon / jumlah_data
        cls_loss = total_cls / jumlah_data

        metrik_val = evaluasi(model, dl_val, device)

        f1_val = metrik_val["f1_macro"]

        riwayat.append({
            "epoch": e,
            "train_loss": train_loss,
            "reconstruction_loss": rekon_loss,
            "classification_loss": cls_loss,
            "val_f1_macro": f1_val,
            "val_accuracy": metrik_val["accuracy"],
        })

        if f1_val > terbaik["f1"]:

            terbaik["f1"] = f1_val
            terbaik["epoch"] = e
            terbaik["state"] = copy.deepcopy(
                model.state_dict()
            )

            tanpa_perbaikan = 0

        else:
            tanpa_perbaikan += 1

        print(
            f"Epoch {e:03d}/{epoch} | "
            f"Loss={train_loss:.4f} | "
            f"Recon={rekon_loss:.4f} | "
            f"Val F1={f1_val:.4f}"
        )

        if tanpa_perbaikan >= patience:
            print("Early stopping.")
            break

    durasi = time.perf_counter() - waktu_mulai

    # Muat model terbaik
    model.load_state_dict(terbaik["state"])

    print("\nEpoch terbaik:", terbaik["epoch"])
    print("Validation F1:", round(terbaik["f1"], 4))

    # Evaluasi final
    hasil_val = evaluasi(model, dl_val, device)
    hasil_test = evaluasi(model, dl_test, device)

    # Simpan bobot
    torch.save(
        {
            "state_dict": model.state_dict(),
            "epoch_terbaik": terbaik["epoch"],
            "val_f1_macro": terbaik["f1"],
            "seed": seed,
            "laten_dim": 32,
        },
        RESULTS_DIR / "best_ae.pt",
    )

    # Metrik
    metrik = {
        "val_f1_macro": float(hasil_val["f1_macro"]),
        "test_f1_macro": float(hasil_test["f1_macro"]),
        "val_accuracy": float(hasil_val["accuracy"]),
        "test_accuracy": float(hasil_test["accuracy"]),
        "val_precision": float(hasil_val["precision"]),
        "val_recall": float(hasil_val["recall"]),
        "precision": float(hasil_test["precision"]),
        "recall": float(hasil_test["recall"]),
        "seed": seed,
        "best_epoch": terbaik["epoch"],
        "device": str(device),
        "duration_seconds": round(durasi, 2),
    }

    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(metrik, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Classification report
    laporan = classification_report(
        hasil_test["y_true"],
        hasil_test["y_pred"],
        labels=list(range(N_KELAS)),
        target_names=KELAS,
        zero_division=0,
        digits=4,
    )

    (RESULTS_DIR / "classification_report.txt").write_text(
        laporan,
        encoding="utf-8",
    )

    # Confusion matrix
    cm = confusion_matrix(
        hasil_test["y_true"],
        hasil_test["y_pred"],
        labels=list(range(N_KELAS)),
    )

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=KELAS,
    )

    fig, ax = plt.subplots(figsize=(9, 7))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=35)
    ax.set_title("Confusion Matrix - Autoencoder")
    fig.tight_layout()
    fig.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=200,
    )
    plt.close(fig)

    # Training curves
    epochs = [r["epoch"] for r in riwayat]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(
        epochs,
        [r["train_loss"] for r in riwayat],
        label="Total Training Loss",
    )
    axes[0].plot(
        epochs,
        [r["reconstruction_loss"] for r in riwayat],
        label="Reconstruction Loss",
    )
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(
        epochs,
        [r["val_f1_macro"] for r in riwayat],
        label="Validation F1-Macro",
    )
    axes[1].set_title("Validation Performance")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(
        RESULTS_DIR / "training_curves.png",
        dpi=200,
    )
    plt.close(fig)

    # Riwayat training
    (RESULTS_DIR / "training_history.json").write_text(
        json.dumps(riwayat, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n[EVALUASI TEST]")
    print("Accuracy :", round(hasil_test["accuracy"], 4))
    print("Precision:", round(hasil_test["precision"], 4))
    print("Recall   :", round(hasil_test["recall"], 4))
    print("F1-Macro :", round(hasil_test["f1_macro"], 4))

    print("\nClassification Report:")
    print(laporan)

    print("\nSemua hasil tersimpan di:", RESULTS_DIR)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epoch", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--lambda-rekon", type=float, default=0.5)

    args = parser.parse_args()

    latih_ae(
        seed=args.seed,
        epoch=args.epoch,
        lr=args.lr,
        batch=args.batch,
        patience=args.patience,
        lambda_rekon=args.lambda_rekon,
    )
