
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# =====================================================
# 1. KONFIGURASI
# =====================================================

AKAR = Path(__file__).resolve().parents[2]

if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src.template_ae import ModelAE
from src.dataset_loader import get_numpy_splits

NIM = "122450033"
SEEDS = [1, 2, 3]
BATCH_SIZE = 8


# =====================================================
# 2. PREDIKSI TEST
# =====================================================

@torch.no_grad()
def prediksi_test(model, X_test, device):
    model.eval()

    semua_pred = []

    for awal in range(0, len(X_test), BATCH_SIZE):
        akhir = awal + BATCH_SIZE

        X = torch.tensor(
            X_test[awal:akhir],
            dtype=torch.float32,
            device=device,
        )

        logits, reconstruction = model(X)

        if not torch.isfinite(logits).all():
            raise ValueError("Logits mengandung NaN atau Inf.")

        pred = logits.argmax(dim=1)
        semua_pred.extend(pred.cpu().numpy().tolist())

    return np.asarray(semua_pred, dtype=np.int64)


# =====================================================
# 3. MEMUAT CHECKPOINT
# =====================================================

def muat_checkpoint(path, device):
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint tidak ditemukan: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        checkpoint = torch.load(
            path,
            map_location=device,
        )

    if "state_dict" not in checkpoint:
        raise ValueError(
            f"Format checkpoint tidak sesuai: {path}"
        )

    model = ModelAE().to(device)
    model.load_state_dict(checkpoint["state_dict"])

    return model


# =====================================================
# 4. EVALUASI SEMUA SEED
# =====================================================

def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    folder_hasil = AKAR / "results" / NIM
    folder_hasil.mkdir(parents=True, exist_ok=True)

    print("\n========== EVALUASI TEST AUTOENCODER ==========")
    print("Perangkat:", device)

    # Mengambil test split yang sama dengan pipeline AE
    _, _, _, _, X_test, y_test = get_numpy_splits(
        mode="pose",
        format_cnn=True,
    )

    print("Bentuk X_test:", X_test.shape)
    print("Bentuk y_test:", y_test.shape)

    if len(X_test) != len(y_test):
        raise ValueError("Jumlah data dan label test berbeda.")

    if len(X_test) == 0:
        raise ValueError("Test set kosong.")

    seluruh_hasil = []

    for seed in SEEDS:
        print(f"\n--- Evaluasi seed {seed} ---")

        folder_seed = folder_hasil / f"seed_{seed}"
        checkpoint_path = folder_seed / "best_ae.pt"

        model = muat_checkpoint(checkpoint_path, device)

        pred_test = prediksi_test(
            model,
            X_test,
            device,
        )

        # Simpan prediksi test
        path_pred = folder_seed / "pred_test.npy"
        np.save(path_pred, pred_test)

        accuracy = accuracy_score(y_test, pred_test)
        macro_f1 = f1_score(
            y_test,
            pred_test,
            average="macro",
            zero_division=0,
        )

        hasil_seed = {
            "seed": seed,
            "n_test": int(len(y_test)),
            "accuracy": float(accuracy),
            "macro_f1": float(macro_f1),
            "confusion_matrix": confusion_matrix(
                y_test,
                pred_test,
            ).tolist(),
            "classification_report": classification_report(
                y_test,
                pred_test,
                output_dict=True,
                zero_division=0,
            ),
        }

        seluruh_hasil.append(hasil_seed)

        print("Accuracy :", f"{accuracy:.4f}")
        print("Macro-F1 :", f"{macro_f1:.4f}")
        print("Prediksi :", path_pred)

        del model

    # =================================================
    # 5. RINGKASAN TIGA SEED
    # =================================================

    accuracy_values = [
        item["accuracy"] for item in seluruh_hasil
    ]

    f1_values = [
        item["macro_f1"] for item in seluruh_hasil
    ]

    laporan = {
        "status": "evaluasi_test_lokal_nonresmi",
        "model": "ae",
        "nim": NIM,
        "split_source": "src.dataset_loader.get_numpy_splits",
        "evaluation": "test_only",
        "n_test": int(len(y_test)),
        "seeds": seluruh_hasil,
        "summary_mean_and_sample_sd": {
            "accuracy_mean": float(np.mean(accuracy_values)),
            "accuracy_sd_sample": float(
                np.std(accuracy_values, ddof=1)
            ),
            "macro_f1_mean": float(np.mean(f1_values)),
            "macro_f1_sd_sample": float(
                np.std(f1_values, ddof=1)
            ),
        },
        "limitations": [
            "Laporan ini merupakan evaluasi lokal, bukan metrics.json resmi Workbench.",
            "Evaluasi menggunakan test split dari src.dataset_loader.",
            "Validitas hasil bergantung pada kesesuaian dataset dan protokol split yang digunakan.",
        ],
    }

    path_laporan = (
        folder_hasil / "ae_test_report_local.json"
    )

    path_laporan.write_text(
        json.dumps(
            laporan,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n========== RINGKASAN TEST AE ==========")
    print(
        "Accuracy:",
        f"{np.mean(accuracy_values):.4f}",
        "+/-",
        f"{np.std(accuracy_values, ddof=1):.4f}",
    )
    print(
        "Macro-F1:",
        f"{np.mean(f1_values):.4f}",
        "+/-",
        f"{np.std(f1_values, ddof=1):.4f}",
    )
    print("Laporan:", path_laporan)
    print("=======================================\n")


if __name__ == "__main__":
    main()
