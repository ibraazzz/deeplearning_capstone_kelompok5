
from __future__ import annotations

import argparse
import copy
import json
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

# =====================================================
# 1. KONFIGURASI
# =====================================================

AKAR = Path(__file__).resolve().parents[2]

if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.template_ae import ModelAE, N_KELAS

NIM = Path(__file__).resolve().parent.name
JALUR = "ae"


# =====================================================
# 2. EVALUASI VALIDASI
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

    return (
        np.asarray(semua_true),
        np.asarray(semua_pred),
    )


# =====================================================
# 3. PENGUJIAN DATA SIMULASI
# =====================================================

def uji_simulasi(seed: int = 1):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Dimensi sesuai arsitektur ModelAE
    batch = 10
    channels = 132
    frames = 70

    # Membuat data sintetis untuk pengujian pipeline
    X = torch.randn(batch, channels, frames)
    y = torch.arange(batch) % N_KELAS

    X = X.to(device)
    y = y.to(device)

    model = ModelAE().to(device)

    # Forward pass
    model.train()
    logits, reconstruction = model(X)

    # Pemeriksaan dimensi output
    assert logits.shape == (batch, N_KELAS), (
        f"Dimensi logits tidak sesuai: {logits.shape}"
    )

    assert reconstruction.shape == X.shape, (
        f"Dimensi reconstruction tidak sesuai: "
        f"{reconstruction.shape}"
    )

    # Pemeriksaan nilai numerik
    assert torch.isfinite(logits).all(), (
        "Logits mengandung NaN atau Inf"
    )

    assert torch.isfinite(reconstruction).all(), (
        "Reconstruction mengandung NaN atau Inf"
    )

    # Satu langkah training
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    loss_cls = F.cross_entropy(logits, y)
    loss_rekon = F.mse_loss(reconstruction, X)

    lambda_rekon = 0.5
    loss = loss_cls + lambda_rekon * loss_rekon

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Menyimpan hasil pengujian
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    hasil = {
        "status": "berhasil",
        "mode": "simulasi_sintetis",
        "seed": seed,
        "input_shape": list(X.shape),
        "logits_shape": list(logits.shape),
        "reconstruction_shape": list(reconstruction.shape),
        "jumlah_kelas": N_KELAS,
        "classification_loss": float(loss_cls.item()),
        "reconstruction_loss": float(loss_rekon.item()),
        "total_loss": float(loss.item()),
        "training_step": "berhasil",
        "device": str(device),
    }

    path_hasil = out / "simulation_check.json"

    path_hasil.write_text(
        json.dumps(
            hasil,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n========== PENGUJIAN SIMULASI AE ==========")
    print("Status          : BERHASIL")
    print("Input           :", tuple(X.shape))
    print("Output logits   :", tuple(logits.shape))
    print("Reconstruction  :", tuple(reconstruction.shape))
    print("Classification  :", round(loss_cls.item(), 6))
    print("Reconstruction  :", round(loss_rekon.item(), 6))
    print("Total loss      :", round(loss.item(), 6))
    print("Training step   : BERHASIL")
    print("Perangkat       :", device)
    print("Hasil           :", path_hasil)
    print("===========================================\n")


# =====================================================
# 4. TRAINING AUTOENCODER DATA PRIMER
# =====================================================

def latih_dan_prediksi(
    seed: int,
    final: bool,
    epoch: int = 100,
    batch: int = 8,
    patience: int = 20,
    lambda_rekon: float = 0.5,
):

    # Reproducibility
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Memuat dataset primer dengan split subject-independent
    from src.dataset_loader import get_numpy_splits

    Xtr, ytr, Xva, yva, Xte, yte = get_numpy_splits(
        mode="pose",
        format_cnn=True,
    )

    print("\n[PEMBAGIAN DATASET]")
    print("Train:", Xtr.shape, ytr.shape)
    print("Val  :", Xva.shape, yva.shape)
    print("Test :", Xte.shape, yte.shape)
    print("Device:", device)
    print("Seed:", seed)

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

    dl_train = buat_loader(Xtr, ytr, shuffle=True)
    dl_val = buat_loader(Xva, yva)

    # Test hanya diproses pada tahap final
    dl_test = buat_loader(Xte, yte) if final else None

    # Class weights berdasarkan data train
    jumlah = np.bincount(ytr, minlength=N_KELAS)

    bobot = len(ytr) / (
        N_KELAS * np.maximum(jumlah, 1)
    )

    bobot_kelas = torch.tensor(
        bobot,
        dtype=torch.float32,
        device=device,
    )

    # Model Autoencoder
    model = ModelAE().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epoch,
    )

    criterion = nn.CrossEntropyLoss(
        weight=bobot_kelas
    )

    terbaik = {
        "f1": -1.0,
        "epoch": 0,
        "state": None,
    }

    tanpa_perbaikan = 0
    riwayat = []

    waktu_mulai = time.perf_counter()

    # Training loop
    print("\n[TRAINING AUTOENCODER]")

    for e in range(1, epoch + 1):

        model.train()

        total_loss = 0.0
        total_data = 0

        for X, y in dl_train:

            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            logits, rekon = model(X)

            loss_cls = criterion(logits, y)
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
            total_data += n

        scheduler.step()

        train_loss = total_loss / total_data

        # Evaluasi validasi
        y_true, y_pred = evaluasi(
            model,
            dl_val,
            device,
        )

        val_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )

        riwayat.append({
            "epoch": e,
            "train_loss": float(train_loss),
            "val_f1_macro": float(val_f1),
        })

        print(
            f"Epoch {e:03d}/{epoch} | "
            f"Loss={train_loss:.4f} | "
            f"Val F1={val_f1:.4f}"
        )

        # Early stopping
        if val_f1 > terbaik["f1"]:

            terbaik["f1"] = val_f1
            terbaik["epoch"] = e

            terbaik["state"] = copy.deepcopy(
                model.state_dict()
            )

            tanpa_perbaikan = 0

        else:
            tanpa_perbaikan += 1

        if tanpa_perbaikan >= patience:
            print("Early stopping.")
            break

    durasi = time.perf_counter() - waktu_mulai

    # Memuat model terbaik
    model.load_state_dict(terbaik["state"])

    print("\nEpoch terbaik:", terbaik["epoch"])
    print("Validation F1:", round(terbaik["f1"], 4))

    # Prediksi validasi
    y_val, pred_val = evaluasi(
        model,
        dl_val,
        device,
    )

    # Prediksi test hanya ketika --final digunakan
    pred_test = None

    if final:
        y_test, pred_test = evaluasi(
            model,
            dl_test,
            device,
        )

    return (
        model,
        pred_val,
        pred_test,
        durasi,
        riwayat,
    )


# =====================================================
# 5. MAIN PIPELINE
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description="Autoencoder - Tim Capstone"
    )

    parser.add_argument(
        "--seed",
        type=int,
        required=True,
    )

    parser.add_argument(
        "--simulasi",
        action="store_true",
        help="Menguji pipeline AE menggunakan data sintetis",
    )

    parser.add_argument(
        "--final",
        action="store_true",
        help="Menghasilkan prediksi test pada tahap final",
    )

    parser.add_argument(
        "--perangkat",
        default="cpu laptop",
    )

    parser.add_argument(
        "--epoch",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--lambda-rekon",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--skip-evaluate",
        action="store_true",
        help="Melewati evaluator resmi untuk pengujian lokal",
    )

    args = parser.parse_args()

    # Mode simulasi tidak menjalankan training data primer
    if args.simulasi:
        uji_simulasi(seed=args.seed)
        return

    # Training data primer
    model, pred_val, pred_test, durasi, riwayat = (
        latih_dan_prediksi(
            seed=args.seed,
            final=args.final,
            epoch=args.epoch,
            batch=args.batch,
            patience=args.patience,
            lambda_rekon=args.lambda_rekon,
        )
    )

    # Folder hasil utama
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)

    # Folder khusus setiap seed
    out_seed = out / f"seed_{args.seed}"
    out_seed.mkdir(parents=True, exist_ok=True)

    # Simpan prediksi validasi
    path_val = out_seed / "pred_val.npy"

    np.save(
        path_val,
        np.asarray(pred_val),
    )

    # Simpan prediksi test hanya jika final
    path_test = None

    if pred_test is not None:

        path_test = out_seed / "pred_test.npy"

        np.save(
            path_test,
            np.asarray(pred_test),
        )

    # Simpan model terbaik
    torch.save(
        {
            "state_dict": model.state_dict(),
            "seed": args.seed,
        },
        out_seed / "best_ae.pt",
    )

    # Simpan riwayat training
    (out_seed / "training_history.json").write_text(
        json.dumps(
            riwayat,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nHasil tersimpan di:", out_seed)

    # Pengujian lokal tanpa evaluator resmi
    if args.skip_evaluate:

        print(
            "Evaluator resmi dilewati. "
            "Ini hanya pengujian lokal."
        )

        return

    # Evaluator resmi tim
    perintah = [
        sys.executable,
        "-m",
        "src.common.evaluate",
        "--nim",
        NIM,
        "--model",
        JALUR,
        "--seed",
        str(args.seed),
        "--pred-val",
        str(path_val),
        "--durasi",
        f"{durasi:.1f}",
        "--perangkat",
        args.perangkat,
    ]

    if path_test is not None:

        perintah += [
            "--pred-test",
            str(path_test),
        ]

    subprocess.run(
        perintah,
        check=True,
        cwd=AKAR,
    )


if __name__ == "__main__":
    main()
