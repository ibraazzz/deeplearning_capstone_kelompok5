"""
src/run_non_dl.py
=================
Jalur Non-Deep Learning (Random Forest) - Sprint 2.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

AKAR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AKAR))

from src.dataset_loader import get_numpy_splits

# Folder hasil untuk Non-DL
OUT_DIR = AKAR / "results" / "baseline"
OUT_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_model(model, X_tr, y_tr, X_va, y_va):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_va)
    acc = accuracy_score(y_va, pred)
    f1 = f1_score(y_va, pred, average='macro', zero_division=0)
    return acc, f1

def main():
    print("=== MEMULAI EKSEKUSI NON-DL (RANDOM FOREST) ===")
    
    # Muat Data (mode="fitur")
    X_tr_f, y_tr_f, X_va_f, y_va_f, _, _ = get_numpy_splits(mode="fitur")
    
    # Muat Data (mode="pose") -> ratakan untuk ablation
    X_tr_p, y_tr_p, X_va_p, y_va_p, _, _ = get_numpy_splits(mode="pose")
    X_tr_p_flat = X_tr_p.reshape(len(X_tr_p), -1)
    X_va_p_flat = X_va_p.reshape(len(X_va_p), -1)

    # --- 1. ABLATION FITUR ---
    print("\n--- Ablation Fitur (1 Seed) ---")
    rf = RandomForestClassifier(n_estimators=100, random_state=1)
    
    # Pose Mentah
    acc_p, f1_p = evaluate_model(rf, X_tr_p_flat, y_tr_p, X_va_p_flat, y_va_p)
    print(f"Pose Mentah (Flattened) | Acc: {acc_p:.4f} | F1: {f1_p:.4f}")
    
    # Fitur Statistik
    acc_f, f1_f = evaluate_model(rf, X_tr_f, y_tr_f, X_va_f, y_va_f)
    print(f"Fitur Statistik        | Acc: {acc_f:.4f} | F1: {f1_f:.4f}")

    ablation_data = [
        {"varian": "Pose Mentah", "val_acc": round(acc_p, 4), "val_f1": round(f1_p, 4)},
        {"varian": "Fitur Statistik", "val_acc": round(acc_f, 4), "val_f1": round(f1_f, 4)}
    ]
    with open(OUT_DIR / "ablation_non_dl.json", "w") as f:
        json.dump(ablation_data, f, indent=2)

    # --- 2. KONFIGURASI AKHIR (3 SEED) ---
    print("\n--- Konfigurasi Akhir (3 Seed) ---")
    seeds = [1, 2, 3]
    results_3_seed = []
    
    for s in seeds:
        rf_final = RandomForestClassifier(n_estimators=100, random_state=s)
        acc, f1 = evaluate_model(rf_final, X_tr_f, y_tr_f, X_va_f, y_va_f)
        print(f"Seed {s} | Acc: {acc:.4f} | F1: {f1:.4f}")
        results_3_seed.append({"seed": s, "val_acc": round(acc, 4), "val_f1": round(f1, 4)})
        
    avg_acc = np.mean([r["val_acc"] for r in results_3_seed])
    avg_f1 = np.mean([r["val_f1"] for r in results_3_seed])
    
    # Simpan metrics.json
    final_metrics = {
        "metrik": {
            "val_acc": float(avg_acc),
            "val_macro_f1": float(avg_f1)
        },
        "seed": "1,2,3",
        "data_hash": "sesuai_manifest_tim"
    }
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"\nSelesai! File disimpan di {OUT_DIR}")

if __name__ == "__main__":
    main()