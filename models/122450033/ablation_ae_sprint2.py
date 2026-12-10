from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    classification_report,
)

ROOT = Path(__file__).resolve().parents[2]

if str(ROOT) not in __import__("sys").path:
    __import__("sys").path.insert(0, str(ROOT))

from src.template_ae import ModelAE, KELAS, N_KELAS


N_FRAME = 70
N_FITUR = 132
SEED_DEFAULT = 1


# =====================================================
# 1. REPRODUCIBILITY
# =====================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================
# 2. MEMUAT DATA
# =====================================================

def load_raw():

    pose_path = ROOT / "data" / "processed" / "pose.npz"
    label_path = ROOT / "data" / "label.csv"
    clean_path = ROOT / "data" / "processed" / "label_bersih.csv"
    split_path = ROOT / "data" / "processed" / "split_indices.npz"

    for p in (pose_path, label_path, clean_path, split_path):
        if not p.exists():
            raise FileNotFoundError(
                f"File tidak ditemukan: {p}"
            )

    with np.load(pose_path, allow_pickle=False) as z:
        kp_all = np.asarray(
            z["keypoints"],
            dtype=np.float32
        )

        t_all = np.asarray(
            z["t_host"],
            dtype=np.float64
        )

        ok_all = np.asarray(
            z["deteksi_ok"],
            dtype=bool
        )

    labels = pd.read_csv(label_path)
    labels = labels.sort_values(
        "t_mulai_host"
    ).reset_index(drop=True)

    clean = pd.read_csv(clean_path)

    with np.load(split_path, allow_pickle=False) as z:

        idx_train = np.asarray(
            z["idx_train"],
            dtype=np.int64
        )

        idx_val = np.asarray(
            z["idx_val"],
            dtype=np.int64
        )

        participants_train = tuple(
            str(x) for x in z["partisipan_train"]
        )

        participants_val = tuple(
            str(x) for x in z["partisipan_val"]
        )

        participants_test = tuple(
            str(x) for x in z["partisipan_test"]
        )

    if len(clean) != 64:
        raise ValueError(
            f"label_bersih.csv seharusnya 64 baris; "
            f"ditemukan {len(clean)}"
        )

    raw_by_no = labels.set_index(
        "no",
        drop=False
    )

    records = []

    for _, row in clean.iterrows():

        no = int(row["no"])

        if no not in raw_by_no.index:
            raise ValueError(
                f"Nomor kondisi {no} tidak ditemukan."
            )

        raw = raw_by_no.loc[no]

        if isinstance(raw, pd.DataFrame):
            raise ValueError(
                f"Nomor kondisi {no} duplikat."
            )

        postur = str(row["postur"]).strip()

        if postur not in KELAS:
            raise ValueError(
                f"Label tidak dikenal: {postur}"
            )

        records.append({
            "no": no,
            "partisipan": str(row["partisipan"]),
            "postur": postur,
            "y": KELAS.index(postur),
            "t_start": float(raw["t_mulai_host"]),
            "t_end": float(raw["t_selesai_host"]),
        })

    # Validasi split
    all_idx = np.concatenate([
        idx_train,
        idx_val
    ])

    if len(np.unique(all_idx)) != len(all_idx):
        raise ValueError(
            "Indeks train dan validation tumpang tindih."
        )

    if np.any(all_idx < 0) or np.any(all_idx >= len(records)):
        raise ValueError(
            "Indeks split di luar rentang sampel."
        )

    if set(participants_train) != {
        "P04", "P05", "P06", "P07"
    }:
        raise ValueError(
            f"Partisipan train tidak sesuai: {participants_train}"
        )

    if set(participants_val) != {
        "P02", "P03"
    }:
        raise ValueError(
            f"Partisipan validation tidak sesuai: {participants_val}"
        )

    if set(participants_test) != {
        "P01", "P08"
    }:
        raise ValueError(
            f"Partisipan test tidak sesuai: {participants_test}"
        )

    # Urutkan timestamp
    order = np.argsort(
        t_all,
        kind="stable"
    )

    t_all = t_all[order]
    kp_all = kp_all[order]
    ok_all = ok_all[order]

    return (
        kp_all,
        t_all,
        ok_all,
        records,
        idx_train,
        idx_val,
    )


# =====================================================
# 3. PENANGANAN FRAME GAGAL
# =====================================================

def fill_failed_frames(
    kp: np.ndarray,
    ok: np.ndarray
):

    kp = kp.copy()
    ok = ok.copy()

    for i in range(len(kp)):

        if not ok[i]:

            if i > 0:
                kp[i] = kp[i - 1]
                ok[i] = ok[i - 1]

    return kp, ok


# =====================================================
# 4. RESAMPLING DAN PADDING
# =====================================================

def resample_to_70(kp: np.ndarray) -> np.ndarray:
    """
    Mengikuti preprocessing:
    - >=70 frame: resampling menjadi 70 frame.
    - <70 frame: padding menggunakan frame terakhir.
    """

    if len(kp) == 0:
        return np.zeros(
            (N_FRAME, 33, 4),
            dtype=np.float32
        )

    if len(kp) >= N_FRAME:

        idx_resample = np.round(
            np.linspace(
                0,
                len(kp) - 1,
                N_FRAME
            )
        ).astype(int)

        return kp[idx_resample].astype(
            np.float32
        )

    padding = N_FRAME - len(kp)

    kp_padding = np.repeat(
        kp[-1:],
        padding,
        axis=0
    )

    return np.concatenate(
        [kp, kp_padding],
        axis=0
    ).astype(np.float32)


# =====================================================
# 5. MEMBENTUK DATASET A0 DAN A1
# =====================================================

def build_variant(
    name,
    kp_all,
    t_all,
    ok_all,
    records
):

    X = np.zeros(
        (len(records), N_FRAME, N_FITUR),
        dtype=np.float32
    )

    audit = []

    for i, rec in enumerate(records):

        if name == "A0":

            # Kondisi k tanpa pergeseran.
            # Satu detik pertama dibuang mengikuti
            # protokol preprocessing tim.

            start = rec["t_start"] + 1.0
            end = rec["t_end"]

        elif name == "A1":

            # Jendela 17,5 sampai 21 detik
            # sejak awal kondisi k.

            start = rec["t_start"] + 17.5
            end = rec["t_start"] + 21.0

        else:
            raise ValueError(name)

        mask = (
            (t_all >= start) &
            (t_all < end)
        )

        ids = np.flatnonzero(mask)

        kp = kp_all[ids].copy()
        ok = ok_all[ids].copy()

        n_raw = len(ids)
        n_detected = int(ok.sum())

        if n_raw:

            kp, ok = fill_failed_frames(
                kp,
                ok
            )

            seq = resample_to_70(kp)

        else:

            seq = np.zeros(
                (N_FRAME, 33, 4),
                dtype=np.float32
            )

        X[i] = seq.reshape(
            N_FRAME,
            N_FITUR
        )

        audit.append({
            "sample_index": i,
            "no": rec["no"],
            "partisipan": rec["partisipan"],
            "postur": rec["postur"],
            "window_start": start,
            "window_end": end,
            "raw_frames": n_raw,
            "detected_frames_before_fill": n_detected,
            "detection_rate_before_fill": (
                n_detected / n_raw
                if n_raw else 0.0
            ),
        })

    y = np.asarray(
        [r["y"] for r in records],
        dtype=np.int64
    )

    return X, y, pd.DataFrame(audit)


# =====================================================
# 6. NORMALISASI DATA
# =====================================================

def normalize_train_only(
    X_train,
    X_val
):

    tr = X_train.reshape(
        len(X_train),
        -1
    ).astype(np.float32).copy()

    va = X_val.reshape(
        len(X_val),
        -1
    ).astype(np.float32).copy()

    # Normalisasi XYZ.
    # Visibility tidak dinormalisasi.

    idx_xyz = np.array([
        i
        for i in range(tr.shape[1])
        if i % 4 != 3
    ])

    mean = tr[:, idx_xyz].mean(axis=0)

    std = np.maximum(
        tr[:, idx_xyz].std(axis=0),
        1e-4
    )

    tr[:, idx_xyz] = (
        tr[:, idx_xyz] - mean
    ) / std

    va[:, idx_xyz] = (
        va[:, idx_xyz] - mean
    ) / std

    tr = tr.reshape(
        -1,
        N_FRAME,
        N_FITUR
    )

    va = va.reshape(
        -1,
        N_FRAME,
        N_FITUR
    )

    def zero_no_detection(X):

        no_detection = np.all(
            X[:, :, 3::4] == 0,
            axis=(1, 2)
        )

        X[no_detection] = 0.0

        return X

    tr = zero_no_detection(tr)
    va = zero_no_detection(va)

    return (
        tr.transpose(0, 2, 1),
        va.transpose(0, 2, 1),
    )


# =====================================================
# 7. PREDIKSI
# =====================================================

@torch.no_grad()
def predict(
    model,
    loader,
    device
):

    model.eval()

    truth = []
    pred = []

    for X, y in loader:

        X = X.to(device)

        logits, _ = model(X)

        truth.extend(
            y.numpy().tolist()
        )

        pred.extend(
            logits.argmax(dim=1)
            .cpu()
            .numpy()
            .tolist()
        )

    return (
        np.asarray(truth),
        np.asarray(pred),
    )


# =====================================================
# 8. TRAINING MODEL
# =====================================================

def train_variant(
    name,
    X,
    y,
    idx_train,
    idx_val,
    seed,
    epochs,
    batch,
    patience,
    lam
):

    set_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    Xtr, Xva = normalize_train_only(
        X[idx_train],
        X[idx_val]
    )

    ytr = y[idx_train]
    yva = y[idx_val]

    def loader(
        a,
        b,
        shuffle=False
    ):

        ds = TensorDataset(
            torch.tensor(
                a,
                dtype=torch.float32
            ),
            torch.tensor(
                b,
                dtype=torch.long
            )
        )

        gen = torch.Generator()
        gen.manual_seed(seed)

        return DataLoader(
            ds,
            batch_size=batch,
            shuffle=shuffle,
            generator=gen if shuffle else None,
            num_workers=0,
        )

    dl_train = loader(
        Xtr,
        ytr,
        shuffle=True
    )

    dl_val = loader(
        Xva,
        yva
    )

    # Class weights dari data train

    counts = np.bincount(
        ytr,
        minlength=N_KELAS
    )

    weights = len(ytr) / (
        N_KELAS * np.maximum(counts, 1)
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )

    # Model Autoencoder

    model = ModelAE().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    best_f1 = -1.0
    best_epoch = 0
    best_state = None

    no_improve = 0
    history = []

    start_time = time.perf_counter()

    print(
        f"\n[TRAINING {name}]"
    )

    for epoch in range(1, epochs + 1):

        model.train()

        total_loss = 0.0
        total_n = 0

        for xb, yb in dl_train:

            xb = xb.to(device)
            yb = yb.to(device)

            optimizer.zero_grad()

            logits, recon = model(xb)

            loss_cls = criterion(
                logits,
                yb
            )

            loss_recon = F.mse_loss(
                recon,
                xb
            )

            loss = (
                loss_cls +
                lam * loss_recon
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += (
                float(loss.item()) * len(xb)
            )

            total_n += len(xb)

        scheduler.step()

        train_loss = (
            total_loss / max(total_n, 1)
        )

        # Evaluasi validation

        y_true, y_pred = predict(
            model,
            dl_val,
            device
        )

        val_f1 = f1_score(
            y_true,
            y_pred,
            average="macro",
            zero_division=0
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_f1_macro": float(val_f1),
        })

        print(
            f"[{name}] "
            f"Epoch {epoch:03d}/{epochs} | "
            f"Loss={train_loss:.4f} | "
            f"Val F1={val_f1:.4f}"
        )

        # Early stopping

        if val_f1 > best_f1:

            best_f1 = float(val_f1)
            best_epoch = epoch

            best_state = copy.deepcopy(
                model.state_dict()
            )

            no_improve = 0

        else:

            no_improve += 1

        if no_improve >= patience:

            print(
                f"[{name}] Early stopping."
            )

            break

    duration = (
        time.perf_counter() - start_time
    )

    if best_state is None:
        raise RuntimeError(
            "Model terbaik tidak ditemukan."
        )

    model.load_state_dict(best_state)

    # Prediksi validation terbaik

    y_true, y_pred = predict(
        model,
        dl_val,
        device
    )

    # Folder output

    out = (
        ROOT
        / "results"
        / "122450033"
        / f"ablation_{name}"
        / f"seed_{seed}"
    )

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    np.save(
        out / "y_val.npy",
        y_true
    )

    np.save(
        out / "pred_val.npy",
        y_pred
    )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "seed": seed,
        },
        out / "best_ae.pt"
    )

    with open(
        out / "training_history.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            history,
            f,
            indent=2,
            ensure_ascii=False
        )

    # Metrik validation

    metrics = {

        "experiment": name,

        "seed": seed,

        "validation_only": True,

        "test_evaluated": False,

        "best_epoch": best_epoch,

        "val_accuracy": float(
            accuracy_score(
                y_true,
                y_pred
            )
        ),

        "val_macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "duration_seconds": duration,

        "device": str(device),

        "train_class_counts": counts.tolist(),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=list(range(N_KELAS)),
            target_names=KELAS,
            output_dict=True,
            zero_division=0
        ),
    }

    with open(
        out / "metrics_validation.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\n[{name}] "
        f"Validation Macro-F1: "
        f"{metrics['val_macro_f1']:.4f}"
    )

    print(
        f"[{name}] Hasil: {out}"
    )

    return metrics


# =====================================================
# 9. MAIN PROGRAM
# =====================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Ablation A0 vs A1 untuk Autoencoder "
            "tanpa evaluasi test."
        )
    )

    parser.add_argument(
        "--variant",
        choices=["A0", "A1", "both"],
        default="both"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED_DEFAULT
    )

    parser.add_argument(
        "--epoch",
        type=int,
        default=100
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=8
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=20
    )

    parser.add_argument(
        "--lambda-rekon",
        type=float,
        default=0.5
    )

    args = parser.parse_args()

    (
        kp_all,
        t_all,
        ok_all,
        records,
        idx_train,
        idx_val,
    ) = load_raw()

    summaries = []

    if args.variant == "both":
        variants = ["A0", "A1"]
    else:
        variants = [args.variant]

    for name in variants:

        X, y, audit = build_variant(
            name,
            kp_all,
            t_all,
            ok_all,
            records
        )

        base = (
            ROOT
            / "results"
            / "122450033"
            / f"ablation_{name}"
        )

        base.mkdir(
            parents=True,
            exist_ok=True
        )

        audit.to_csv(
            base / "window_audit.csv",
            index=False
        )

        metrics = train_variant(
            name,
            X,
            y,
            idx_train,
            idx_val,
            args.seed,
            args.epoch,
            args.batch,
            args.patience,
            args.lambda_rekon
        )

        metrics["window_audit_summary"] = {

            "samples": int(len(audit)),

            "mean_raw_frames": float(
                audit["raw_frames"].mean()
            ),

            "min_raw_frames": int(
                audit["raw_frames"].min()
            ),

            "samples_with_zero_frames": int(
                (audit["raw_frames"] == 0).sum()
            ),

            "mean_detection_rate_before_fill": float(
                audit[
                    "detection_rate_before_fill"
                ].mean()
            ),
        }

        with open(
            base
            / f"seed_{args.seed}"
            / "metrics_validation.json",
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                metrics,
                f,
                indent=2,
                ensure_ascii=False
            )

        summaries.append(metrics)

    # Perbandingan A0 dan A1

    comparison = {

        "purpose": (
            "Ablation waktu A0 vs A1 untuk AE; "
            "pemilihan berdasarkan validation Macro-F1."
        ),

        "seed": args.seed,

        "test_used": False,

        "results": [
            {
                "experiment": m["experiment"],
                "val_macro_f1": m["val_macro_f1"],
                "val_accuracy": m["val_accuracy"],
                "best_epoch": m["best_epoch"],
                "window_audit_summary": (
                    m["window_audit_summary"]
                ),
            }
            for m in summaries
        ],
    }

    out_root = (
        ROOT
        / "results"
        / "122450033"
    )

    with open(
        out_root / "ablation_comparison.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            comparison,
            f,
            indent=2,
            ensure_ascii=False
        )

    # Catatan eksperimen

    marker = "## Ablation A0 vs A1 (Sprint 2)"

    note = f"""
{marker}

### Tujuan
Membandingkan pengaruh penyelarasan waktu terhadap
klasifikasi postur menggunakan Autoencoder.

### Definisi eksperimen

- **A0:** frame kondisi k tanpa pergeseran.
  Satu detik pertama dibuang mengikuti protokol
  preprocessing tim.
- **A1:** frame pada interval 17,5 sampai 21 detik
  sejak awal kondisi k.
- Label tetap menggunakan label kondisi k.
- Split subject-independent menggunakan
  split_indices.npz.
- Train: P04, P05, P06, P07.
- Validation: P02, P03.
- Test: P01 dan P08 tidak digunakan.

### Pengolahan sekuens

- Jika jumlah frame minimal 70, dilakukan resampling
  menjadi 70 frame.
- Jika jumlah frame kurang dari 70, dilakukan padding
  menggunakan frame terakhir.
- Frame gagal deteksi ditangani dengan forward-fill.
- Normalisasi XYZ dihitung berdasarkan data train saja.
- Visibility tidak dinormalisasi.

### Pengaturan model

- Model: Autoencoder.
- Optimizer: AdamW.
- Learning rate: 0,001.
- Weight decay: 0,0001.
- Batch size: 8.
- Maksimum epoch: 100.
- Patience: 20.
- Scheduler: Cosine Annealing.
- Loss: CrossEntropy + 0,5 x MSE.
- Early stopping berdasarkan Validation Macro-F1.

### Hasil

Lihat:
- results/122450033/ablation_comparison.json
- results/122450033/ablation_A0/
- results/122450033/ablation_A1/

Eksperimen menggunakan seed {args.seed}.

### Batasan

Eksperimen menggunakan satu seed dan hanya validation set.
Hasil digunakan sebagai analisis diagnostik, bukan
estimasi performa final. Test set tidak dievaluasi.
"""

    catatan_path = (
        ROOT
        / "models"
        / "122450033"
        / "catatan.md"
    )

    if catatan_path.exists():

        existing = catatan_path.read_text(
            encoding="utf-8"
        )

        if marker not in existing:

            with catatan_path.open(
                "a",
                encoding="utf-8"
            ) as f:

                f.write(
                    "\n\n" + note
                )

    else:

        catatan_path.write_text(
            note.strip() + "\n",
            encoding="utf-8"
        )

    print(
        "\nSelesai. Ringkasan:",
        out_root / "ablation_comparison.json"
    )


if __name__ == "__main__":
    main()