"""Model RNN LSTM/GRU untuk klasifikasi postur duduk (Final Terintegrasi)."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

# Path setup
AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.dataset_loader import get_dataloaders, N_KELAS

NIM = Path(__file__).resolve().parent.name
JALUR = "rnn"


class ModelRNN(nn.Module):
    def __init__(self, input_size=255, hidden=128, n_layer=2, dropout=0.3, n_kelas=N_KELAS, rnn_type="lstm"):
        super().__init__()
        if rnn_type == "lstm":
            self.rnn = nn.LSTM(input_size, hidden, n_layer, batch_first=True, bidirectional=True, dropout=dropout if n_layer > 1 else 0.0)
        elif rnn_type == "gru":
            self.rnn = nn.GRU(input_size, hidden, n_layer, batch_first=True, bidirectional=True, dropout=dropout if n_layer > 1 else 0.0)
        else:
            raise ValueError("Pilih lstm atau gru.")
            
        self.layer_norm = nn.LayerNorm(hidden * 2)
        self.kepala = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Linear(64, n_kelas)
        )

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        out, _ = self.rnn(x)
        feat = out[:, -1, :]
        feat = self.layer_norm(feat)
        return self.kepala(feat)


def uji_simulasi(seed=1, model_type="lstm"):
    torch.manual_seed(seed)
    np.random.seed(seed)
    print("\n========== PENGUJIAN SIMULASI RNN ==========")
    model = ModelRNN(rnn_type=model_type)
    X = torch.randn(10, 1, 255) # Simulasi fitur
    y = torch.randint(0, N_KELAS, (10,))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    model.train()
    optimizer.zero_grad()
    logits = model(X)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()
    print(f"Input: {tuple(X.shape)} | Output: {tuple(logits.shape)} | Status: BERHASIL")
    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"simulation_check_{model_type}.json", "w") as f:
        json.dump({"status": "BERHASIL", "loss": float(loss.item())}, f, indent=2)


def latih_dan_prediksi(seed, final=False, model_type="lstm", epoch=30):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Gunakan mode="fitur" sesuai hasil ablation terbaik
    dl_train, dl_val, dl_test, info = get_dataloaders(batch_size=32, mode="fitur", format_cnn=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelRNN(rnn_type=model_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    history = {"loss": [], "val_acc": []}
    
    for ep in range(epoch):
        model.train()
        for xb, yb in dl_train:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb in dl_val:
                xb, yb = xb.to(device), yb.to(device)
                all_preds.extend(model(xb).argmax(1).cpu().numpy())
                all_labels.extend(yb.cpu().numpy())
                
        val_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
        val_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        history["loss"].append(loss.item())
        history["val_acc"].append(val_acc)
        
        if (ep+1) % 5 == 0:
            print(f"Epoch {ep+1:02d}/{epoch} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

    model.eval()
    with torch.no_grad():
        pred_val = model(dl_val.dataset.tensors[0].to(device)).argmax(1).cpu().numpy()
        pred_test = model(dl_test.dataset.tensors[0].to(device)).argmax(1).cpu().numpy() if final else None

    return pred_val, pred_test, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--simulasi", action="store_true")
    parser.add_argument("--perangkat", default="cpu laptop")
    parser.add_argument("--model", default="lstm", choices=["lstm", "gru"])
    parser.add_argument("--epoch", type=int, default=30)
    args = parser.parse_args()

    if args.simulasi:
        uji_simulasi(args.seed, args.model)
        return

    mulai = time.time()
    pred_val, pred_test, history = latih_dan_prediksi(args.seed, args.final, args.model, args.epoch)
    durasi = time.time() - mulai

    out = AKAR / "results" / NIM / args.model
    out.mkdir(parents=True, exist_ok=True)

    file_val = out / "pred_val.npy"
    np.save(file_val, pred_val)

    # Evaluator selalu menyimpan di results/NIM/metrics.json
    perintah = [
        sys.executable, "-m", "src.common.evaluate",
        "--nim", NIM, "--model", JALUR, "--seed", str(args.seed),
        "--pred-val", str(file_val),
        "--durasi", f"{durasi:.1f}", "--perangkat", args.perangkat,
    ]

    if pred_test is not None:
        file_test = out / "pred_test.npy"
        np.save(file_test, pred_test)
        perintah += ["--pred-test", str(file_test)]

    subprocess.run(perintah, check=True, cwd=AKAR)

    # Pindahkan metrics.json ke subfolder agar tidak menimpa
    source_metrics = AKAR / "results" / NIM / "metrics.json"
    if source_metrics.exists():
        shutil.copy2(str(source_metrics), str(out / "metrics.json"))

    with open(out / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Hasil {args.model.upper()} disimpan di {out}")


if __name__ == "__main__":
    main()
