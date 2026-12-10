"""
src/07_cnn_sprint2_ablation.py
==============================
Tim 05 – Penilaian Postur Duduk (NIM: 122450100, Tiket #22 Sprint 2)

Menjalankan eksperimen Sprint 2 untuk jalur 1D-CNN secara terstruktur:
1. Studi ablasi >= 2 kelompok pada data primer meja (validasi & test, 3 seed tiap varian):
   - Baseline Sprint 1 (3 blok Conv1d 128->256->256, lr=0.001, dropout=0.2, norm per_fitur)
   - Ablasi 1 (Arsitektur, ukuran kernel, & representasi pose):
       a) Compact 64->128->128 kernel=(3,3,3) + norm per_kanal
       b) Compact 64->128->128 kernel=(5,5,3) + norm per_kanal
       c) Penambahan Residual + Squeeze-and-Excitation (SE1D)
       d) ResSE-1DCNN + pose relatif (hip-centered, torso-scaled, kecepatan, visibility)
   - Ablasi 2 (Regularisasi & optimasi pada arsitektur terbaik Ablasi 1):
       a) dropout=0.3 + AdamW(wd=1e-2) + label_smoothing=0.05 + CosineAnnealingLR
       b) + class_weights (inverse class frequency)
       c) + class_weights + augmentasi temporal ringan (Train-only)
2. Pemilihan konfigurasi terbaik berdasarkan Val F1-Macro tertinggi (tanpa menyentuh Test).
3. Evaluasi 3 seed (seed = 1, 2, 3) untuk konfigurasi akhir, pemanggilan penilai resmi
   ``src.common.evaluate``, penyimpanan laporan & grafik di ``results/122450100/``,
   dan sinkronisasi ringkasan ke ``results/cnn/``.

Penggunaan:
    py -3.10 src/07_cnn_sprint2_ablation.py
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report

AKAR = Path(__file__).resolve().parents[1]
if str(AKAR) not in sys.path:
    sys.path.insert(0, str(AKAR))

from src._03_cnn_model import CNNConfig, latih_dan_evaluasi_konfigurasi  # noqa: E402
from src.protokol import data  # noqa: E402

NIM = "122450100"
OUT_NIM = AKAR / "results" / NIM
OUT_CNN = AKAR / "results" / "cnn"
KELAS = list(data.KELAS)
N_KELAS = data.N_KELAS
SEEDS_DEFAULT = (1, 2, 3)


def _bangun_varian_ablasi() -> list[CNNConfig]:
    """Daftar varian untuk Baseline Sprint 1, Ablasi 1 (Arsitektur), dan Ablasi 2 (Regularisasi)."""
    return [
        CNNConfig(
            nama="baseline_s1",
            grup="Baseline Sprint 1",
            deskripsi="3 blok Conv1d (128-256-256), k=(5,5,3), lr=1e-3, dropout=0.2, norm per_fitur",
            mode="pose",
            skema_norm="per_fitur",
            channels=(128, 256, 256),
            kernels=(5, 5, 3),
            use_se=False,
            use_res=False,
            head_hidden=128,
            epochs=50,
            batch_size=32,
            lr=1e-3,
            weight_decay=0.0,
            dropout=0.2,
            label_smoothing=0.0,
            use_class_weights=False,
            use_aug=False,
            use_scheduler=False,
            patience=50,
        ),
        CNNConfig(
            nama="ablasi1a_compact_k3",
            grup="Ablasi 1: Arsitektur & Kernel",
            deskripsi="Compact 3 blok (64-128-128), k=(3,3,3), norm per_kanal, dropout=0.2",
            mode="pose",
            skema_norm="per_kanal",
            channels=(64, 128, 128),
            kernels=(3, 3, 3),
            use_se=False,
            use_res=False,
            head_hidden=64,
            epochs=50,
            batch_size=16,
            lr=1e-3,
            weight_decay=0.0,
            dropout=0.2,
            label_smoothing=0.0,
            use_class_weights=False,
            use_aug=False,
            use_scheduler=True,
            patience=50,
        ),
        CNNConfig(
            nama="ablasi1b_compact_k5",
            grup="Ablasi 1: Arsitektur & Kernel",
            deskripsi="Compact 3 blok (64-128-128), k=(5,5,3), norm per_kanal, dropout=0.2",
            mode="pose",
            skema_norm="per_kanal",
            channels=(64, 128, 128),
            kernels=(5, 5, 3),
            use_se=False,
            use_res=False,
            head_hidden=64,
            epochs=50,
            batch_size=16,
            lr=1e-3,
            weight_decay=0.0,
            dropout=0.2,
            label_smoothing=0.0,
            use_class_weights=False,
            use_aug=False,
            use_scheduler=True,
            patience=50,
        ),
        CNNConfig(
            nama="ablasi1c_res_se",
            grup="Ablasi 1: Arsitektur & Kernel",
            deskripsi="Compact (64-128-128), k=(5,5,3) + Residual + Squeeze-and-Excitation (SE1D)",
            mode="pose",
            skema_norm="per_kanal",
            channels=(64, 128, 128),
            kernels=(5, 5, 3),
            use_se=True,
            use_res=True,
            head_hidden=64,
            epochs=50,
            batch_size=16,
            lr=1e-3,
            weight_decay=0.0,
            dropout=0.2,
            label_smoothing=0.0,
            use_class_weights=False,
            use_aug=False,
            use_scheduler=True,
            patience=50,
        ),
        CNNConfig(
            nama="ablasi1d_res_se_relpose",
            grup="Ablasi 1: Arsitektur & Kernel",
            deskripsi="ResSE-1DCNN + representasi pose relatif (hip-centered, torso-scaled, vel, vis)",
            mode="pose_relatif",
            skema_norm="per_kanal",
            channels=(64, 128, 128),
            kernels=(5, 5, 3),
            use_se=True,
            use_res=True,
            head_hidden=64,
            epochs=50,
            batch_size=16,
            lr=1e-3,
            weight_decay=0.0,
            dropout=0.2,
            label_smoothing=0.0,
            use_class_weights=False,
            use_aug=False,
            use_scheduler=True,
            patience=50,
        ),
        CNNConfig(
            nama="ablasi2a_reg_nocw",
            grup="Ablasi 2: Regularisasi & Optimasi",
            deskripsi="ResSE-1DCNN + pose_relatif + dropout=0.3 + wd=1e-2 + label_smoothing=0.05",
            mode="pose_relatif",
            skema_norm="per_kanal",
            channels=(64, 128, 128),
            kernels=(5, 5, 3),
            use_se=True,
            use_res=True,
            head_hidden=64,
            epochs=50,
            batch_size=16,
            lr=1e-3,
            weight_decay=1e-2,
            dropout=0.3,
            label_smoothing=0.05,
            use_class_weights=False,
            use_aug=False,
            use_scheduler=True,
            patience=50,
        ),
        CNNConfig(
            nama="ablasi2b_reg_cw",
            grup="Ablasi 2: Regularisasi & Optimasi",
            deskripsi="ablasi2a + class_weights (inverse frequency) untuk ketidakseimbangan kelas",
            mode="pose_relatif",
            skema_norm="per_kanal",
            channels=(64, 128, 128),
            kernels=(5, 5, 3),
            use_se=True,
            use_res=True,
            head_hidden=64,
            epochs=50,
            batch_size=16,
            lr=1e-3,
            weight_decay=1e-2,
            dropout=0.3,
            label_smoothing=0.05,
            use_class_weights=True,
            use_aug=False,
            use_scheduler=True,
            patience=50,
        ),
        CNNConfig(
            nama="ablasi2c_reg_cw_aug",
            grup="Ablasi 2: Regularisasi & Optimasi",
            deskripsi="ablasi2b + augmentasi temporal ringan (jitter Gaussian + time-shift Train-only)",
            mode="pose_relatif",
            skema_norm="per_kanal",
            channels=(64, 128, 128),
            kernels=(5, 5, 3),
            use_se=True,
            use_res=True,
            head_hidden=64,
            epochs=50,
            batch_size=16,
            lr=1e-3,
            weight_decay=1e-2,
            dropout=0.3,
            label_smoothing=0.05,
            use_class_weights=True,
            use_aug=True,
            use_scheduler=True,
            patience=50,
        ),
    ]


def _mean_std(vals: list[float | None]) -> tuple[float | None, float | None]:
    valid = [float(v) for v in vals if v is not None]
    if not valid:
        return None, None
    arr = np.asarray(valid, dtype=np.float64)
    return round(float(arr.mean()), 6), round(float(arr.std(ddof=0)), 6)


def _format_pm(mean: float | None, std: float | None, digits: int = 4) -> str | None:
    if mean is None or std is None:
        return None
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def _plot_ablation(rows: list[dict[str, Any]], save_path: Path) -> None:
    labels = [r["variant"] for r in rows]
    val_m = [r["val_macro_f1_mean"] for r in rows]
    val_s = [r["val_macro_f1_std"] for r in rows]
    test_m = [r["test_macro_f1_mean"] for r in rows]
    test_s = [r["test_macro_f1_std"] for r in rows]

    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    ax.bar(x - width / 2, val_m, width, yerr=val_s, capsize=4, label="Val F1-Macro (mean ± std)", color="#2b6cb0")
    ax.bar(x + width / 2, test_m, width, yerr=test_s, capsize=4, label="Test F1-Macro (mean ± std)", color="#dd6b20")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("F1-Score Macro")
    ax.set_ylim(0.0, 1.08)
    ax.axhline(0.80, color="gray", linestyle="--", linewidth=1.0, alpha=0.7, label="Target 0.80")
    ax.set_title("Tim 05 (122450100) – Studi Ablasi 1D-CNN Sprint 2 (3 Seed)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

    for i, (vm, tm) in enumerate(zip(val_m, test_m)):
        ax.text(i - width / 2, vm + val_s[i] + 0.015, f"{vm:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + width / 2, tm + test_s[i] + 0.015, f"{tm:.2f}", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()


def _simpan_ablation_csv(rows: list[dict[str, Any]], csv_path: Path) -> None:
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _sinkronkan_ke_cnn(berkas_list: list[Path]) -> None:
    OUT_CNN.mkdir(parents=True, exist_ok=True)
    for src_path in berkas_list:
        if src_path.exists():
            shutil.copy2(src_path, OUT_CNN / src_path.name)


def jalankan_eksperimen(seeds: tuple[int, ...] = SEEDS_DEFAULT) -> None:
    eval_mod = importlib.import_module("src.05_evaluate_cnn")
    info = data.verifikasi_split()
    data_hash = info.data_hash
    ada_rula = info.ada_rula

    OUT_NIM.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[07_cnn_sprint2_ablation] Device={device} | Seeds={list(seeds)} | data_hash={data_hash}")

    varian_list = _bangun_varian_ablasi()
    ablation_rows: list[dict[str, Any]] = []
    runs_by_variant: dict[str, list[dict[str, Any]]] = {}

    for cfg in varian_list:
        seed_runs = [latih_dan_evaluasi_konfigurasi(cfg, seed=s, device=device) for s in seeds]
        runs_by_variant[cfg.nama] = seed_runs

        vf1_m, vf1_s = _mean_std([r["val_macro_f1"] for r in seed_runs])
        vacc_m, vacc_s = _mean_std([r["val_acc"] for r in seed_runs])
        tf1_m, tf1_s = _mean_std([r["test_macro_f1"] for r in seed_runs])
        tacc_m, tacc_s = _mean_std([r["test_acc"] for r in seed_runs])
        vmae_m, vmae_s = _mean_std([r["val_mae_rula"] for r in seed_runs])
        tmae_m, tmae_s = _mean_std([r["test_mae_rula"] for r in seed_runs])

        row = {
            "variant": cfg.nama,
            "grup": cfg.grup,
            "deskripsi": cfg.deskripsi,
            "mode": cfg.mode,
            "skema_norm": cfg.skema_norm,
            "channels": "-".join(map(str, cfg.channels)),
            "kernels": "-".join(map(str, cfg.kernels)),
            "use_se": cfg.use_se,
            "use_res": cfg.use_res,
            "lr": cfg.lr,
            "dropout": cfg.dropout,
            "weight_decay": cfg.weight_decay,
            "label_smoothing": cfg.label_smoothing,
            "use_class_weights": cfg.use_class_weights,
            "use_aug": cfg.use_aug,
            "n_params": seed_runs[0]["n_params"],
            "val_macro_f1_mean": vf1_m,
            "val_macro_f1_std": vf1_s,
            "val_acc_mean": vacc_m,
            "val_acc_std": vacc_s,
            "test_macro_f1_mean": tf1_m,
            "test_macro_f1_std": tf1_s,
            "test_acc_mean": tacc_m,
            "test_acc_std": tacc_s,
            "val_mae_rula_mean": vmae_m,
            "val_mae_rula_std": vmae_s,
            "test_mae_rula_mean": tmae_m,
            "test_mae_rula_std": tmae_s,
            "ada_rula": ada_rula,
            "data_hash": data_hash,
        }
        ablation_rows.append(row)
        print(
            f"  [{cfg.nama:24s}] Val F1={vf1_m:.4f}±{vf1_s:.4f} | "
            f"Test F1={tf1_m:.4f}±{tf1_s:.4f} | Params={seed_runs[0]['n_params']:,}",
            flush=True,
        )

    # Simpan ablation_cnn.csv & ablation_cnn.json
    csv_path = OUT_NIM / "ablation_cnn.csv"
    json_path = OUT_NIM / "ablation_cnn.json"
    plot_abl_path = OUT_NIM / "ablation_comparison.png"

    _simpan_ablation_csv(ablation_rows, csv_path)
    ablation_payload = {
        "nim": NIM,
        "tiket": "#22",
        "data_hash": data_hash,
        "ada_rula": ada_rula,
        "catatan_rula": (
            "Skor RULA tersedia dan dievaluasi."
            if ada_rula
            else "Data rula.csv / y_rula tidak tersedia pada dataset_kondisi.npz sehingga MAE RULA bernilai null."
        ),
        "seeds": list(seeds),
        "varian": ablation_rows,
    }
    json_path.write_text(json.dumps(ablation_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _plot_ablation(ablation_rows, plot_abl_path)

    # Pilih konfigurasi terbaik STRICTLY berdasarkan Validasi (Val F1-Macro tertinggi, std terendah)
    best_row = max(
        ablation_rows,
        key=lambda r: (r["val_macro_f1_mean"], -r["val_macro_f1_std"]),
    )
    best_name = best_row["variant"]
    best_cfg = next(c for c in varian_list if c.nama == best_name)
    best_runs = runs_by_variant[best_name]
    print(
        f"\n[07_cnn_sprint2_ablation] Konfigurasi terbaik (seleksi Val): {best_name} "
        f"(Val F1={best_row['val_macro_f1_mean']:.4f} ± {best_row['val_macro_f1_std']:.4f})"
    )

    # Ringkasan 3 seed konfigurasi akhir
    per_seed = [
        {
            "seed": r["seed"],
            "val_macro_f1": r["val_macro_f1"],
            "val_acc": r["val_acc"],
            "test_macro_f1": r["test_macro_f1"],
            "test_acc": r["test_acc"],
            "val_mae_rula": r["val_mae_rula"],
            "test_mae_rula": r["test_mae_rula"],
            "val_f1_rinci": r["val_f1_rinci"],
            "test_f1_rinci": r["test_f1_rinci"],
            "epoch_terbaik": r["epoch_terbaik"],
            "durasi_detik": r["durasi_detik"],
        }
        for r in best_runs
    ]

    summary_payload = {
        "nim": NIM,
        "model": "1d-cnn-res-se",
        "varian_terpilih": best_name,
        "data_hash": data_hash,
        "ada_rula": ada_rula,
        "catatan_rula": ablation_payload["catatan_rula"],
        "konfigurasi_akhir": best_cfg.to_dict(),
        "n_params": best_runs[0]["n_params"],
        "perangkat": str(device),
        "seeds": list(seeds),
        "per_seed": per_seed,
        "ringkasan": {
            "val_macro_f1_mean": best_row["val_macro_f1_mean"],
            "val_macro_f1_std": best_row["val_macro_f1_std"],
            "val_macro_f1_str": _format_pm(best_row["val_macro_f1_mean"], best_row["val_macro_f1_std"]),
            "val_acc_mean": best_row["val_acc_mean"],
            "val_acc_std": best_row["val_acc_std"],
            "val_acc_str": _format_pm(best_row["val_acc_mean"], best_row["val_acc_std"]),
            "test_macro_f1_mean": best_row["test_macro_f1_mean"],
            "test_macro_f1_std": best_row["test_macro_f1_std"],
            "test_macro_f1_str": _format_pm(best_row["test_macro_f1_mean"], best_row["test_macro_f1_std"]),
            "test_acc_mean": best_row["test_acc_mean"],
            "test_acc_std": best_row["test_acc_std"],
            "test_acc_str": _format_pm(best_row["test_acc_mean"], best_row["test_acc_std"]),
            "val_mae_rula_mean": best_row["val_mae_rula_mean"],
            "val_mae_rula_std": best_row["val_mae_rula_std"],
            "val_mae_rula_str": _format_pm(best_row["val_mae_rula_mean"], best_row["val_mae_rula_std"]),
            "test_mae_rula_mean": best_row["test_mae_rula_mean"],
            "test_mae_rula_std": best_row["test_mae_rula_std"],
            "test_mae_rula_str": _format_pm(best_row["test_mae_rula_mean"], best_row["test_mae_rula_std"]),
        },
    }
    summary_path = OUT_NIM / "multi_seed_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Artefak final dari seed terakhir (seed=3) untuk visualisasi & kompatibilitas penilai
    run_akhir = best_runs[-1]
    best_pt_path = OUT_NIM / "best_cnn.pt"
    torch.save(
        {
            "state_dict": run_akhir["state_dict"],
            "model_kwargs": run_akhir["model_kwargs"],
            "mode": best_cfg.mode,
            "skema_norm": best_cfg.skema_norm,
            "hyperparams": best_cfg.to_dict(),
            "n_params": run_akhir["n_params"],
            "ada_rula": ada_rula,
            "seed": run_akhir["seed"],
            "data_hash": data_hash,
        },
        best_pt_path,
    )

    history_path = OUT_NIM / "training_history.json"
    history_path.write_text(
        json.dumps(run_akhir["riwayat"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    tambahan_path = OUT_NIM / "tambahan.json"
    tambahan_payload = {
        "jalur": "cnn",
        "nim": NIM,
        "varian": best_name,
        "seed": run_akhir["seed"],
        "data_hash": data_hash,
        "hiper": best_cfg.to_dict(),
        "parameter": run_akhir["n_params"],
        "ada_rula": ada_rula,
        "epoch_terbaik": run_akhir["epoch_terbaik"],
        "val_f1_makro": run_akhir["val_macro_f1"],
        "val_f1_rinci": run_akhir["val_f1_rinci"],
        "test_f1_makro": run_akhir["test_macro_f1"],
        "test_f1_rinci": run_akhir["test_f1_rinci"],
        "multi_seed_ringkasan": summary_payload["ringkasan"],
        "riwayat": run_akhir["riwayat"],
        "arsitektur": run_akhir["arsitektur"],
    }
    tambahan_path.write_text(
        json.dumps(tambahan_payload, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )

    # Plot confusion matrix & training curves + classification report
    cm_path = OUT_NIM / "confusion_matrix.png"
    curves_path = OUT_NIM / "training_curves.png"
    eval_mod.plot_confusion_matrix(
        run_akhir["y_test"], run_akhir["pred_test"], cm_path, judul=f"Test Set (Seed {run_akhir['seed']})"
    )
    eval_mod.plot_training_curves(run_akhir["riwayat"], curves_path)

    rep_test = classification_report(
        run_akhir["y_test"],
        run_akhir["pred_test"],
        target_names=KELAS,
        labels=list(range(N_KELAS)),
        zero_division=0,
    )
    report_path = OUT_NIM / "classification_report.txt"
    report_path.write_text(
        f"=== Tim 05 – Sprint 2 ResSE-1DCNN (NIM {NIM}) ===\n"
        f"Varian Terbaik : {best_name}\n"
        f"Data Hash      : {data_hash}\n"
        f"3-Seed Val F1  : {summary_payload['ringkasan']['val_macro_f1_str']}\n"
        f"3-Seed Test F1 : {summary_payload['ringkasan']['test_macro_f1_str']}\n"
        f"Seed Akhir ({run_akhir['seed']}) Val  F1-Macro: {run_akhir['val_macro_f1']:.4f} | Acc: {run_akhir['val_acc']:.4f}\n"
        f"Seed Akhir ({run_akhir['seed']}) Test F1-Macro: {run_akhir['test_macro_f1']:.4f} | Acc: {run_akhir['test_acc']:.4f}\n\n"
        f"=== Classification Report (Test, Seed {run_akhir['seed']}) ===\n{rep_test}\n",
        encoding="utf-8",
    )

    # Panggil penilai resmi src.common.evaluate agar results/122450100/metrics.json valid & memiliki data_hash
    pred_val_path = OUT_NIM / "pred_val.npy"
    pred_test_path = OUT_NIM / "pred_test.npy"
    np.save(pred_val_path, np.asarray(run_akhir["pred_val"], dtype=np.int64))
    np.save(pred_test_path, np.asarray(run_akhir["pred_test"], dtype=np.int64))
    subprocess.run(
        [
            sys.executable, "-m", "src.common.evaluate",
            "--nim", NIM,
            "--model", "cnn",
            "--seed", str(run_akhir["seed"]),
            "--pred-val", str(pred_val_path),
            "--pred-test", str(pred_test_path),
            "--durasi", f"{run_akhir['durasi_detik']:.1f}",
            "--perangkat", str(device),
        ],
        check=True,
        cwd=AKAR,
    )

    # Sinkronkan hasil ringkasan ke results/cnn/ agar kompatibel dengan 06_compare_models.py
    metrics_path = OUT_NIM / "metrics.json"
    _sinkronkan_ke_cnn([
        metrics_path,
        tambahan_path,
        history_path,
        report_path,
        cm_path,
        curves_path,
        csv_path,
        json_path,
        plot_abl_path,
        summary_path,
        best_pt_path,
    ])

    print(f"\n[07_cnn_sprint2_ablation] Selesai! Artefak tersimpan di {OUT_NIM} & disinkronkan ke {OUT_CNN}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS_DEFAULT))
    args = ap.parse_args()
    jalankan_eksperimen(tuple(args.seeds))


if __name__ == "__main__":
    main()
