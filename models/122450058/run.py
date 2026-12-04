"""Model RNN LSTM/GRU untuk klasifikasi postur duduk (terintegrasi)."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Path setup
AKAR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(AKAR))

from src.dataset_loader import get_dataloaders, KELAS, N_KELAS

NIM = Path(__file__).resolve().parent.name
JALUR = "rnn"


class ModelRNN(nn.Module):
    def __init__(
        self,
        input_size=132,
        hidden=128,
        n_layer=2,
        dropout=0.3,
        n_kelas=N_KELAS,
        rnn_type="lstm",
    ):
        super().__init__()
        if rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden,
                num_layers=n_layer,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if n_layer > 1 else 0.0,
            )
        elif rnn_type == "gru":
            self.rnn = nn.GRU(
                input_size=input_size,
                hidden_size=hidden,
                num_layers=n_layer,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if n_layer > 1 else 0.0,
            )
        else:
            raise ValueError("Pilih lstm atau gru.")

        self.kepala = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 64),
            nn.ReLU(),
            nn.Linear(64, n_kelas),
        )

    def forward(self, x):
        output, _ = self.rnn(x)
        fitur = output[:, -1, :]
        return self.kepala(fitur)


def uji_simulasi(seed=1, model_type="lstm"):
    torch.manual_seed(seed)
    np.random.seed(seed)

    print("\n========== PENGUJIAN SIMULASI RNN ==========")
    model = ModelRNN(rnn_type=model_type)
    X = torch.randn(10, 70, 132)
    y = torch.randint(0, N_KELAS, (10,))

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    optimizer.zero_grad()
    logits = model(X)
    loss = criterion(logits, y)
    loss.backward()
    optimizer.step()

    print("Model           :", model_type.upper())
    print("Input           :", tuple(X.shape))
    print("Output logits   :", tuple(logits.shape))
    print(f"Loss            : {loss.item():.6f}")
    print("Training step   : BERHASIL")
    print("Status          : BERHASIL")

    out = AKAR / "results" / NIM
    out.mkdir(parents=True, exist_ok=True)
    hasil = {
        "mode": "simulasi_sintetis",
        "model": model_type,
        "seed": seed,
        "input_shape": list(X.shape),
        "output_shape": list(logits.shape),
        "loss": float(loss.item()),
        "status": "BERHASIL",
    }
    with open(out / f"simulation_check_{model_type}.json", "w", encoding="utf-8") as f:
        json.dump(hasil, f, indent=2)
    print("Hasil disimpan  :", out / f"simulation_check_{model_type}.json")
    print("============================================")


def latih_dan_prediksi(seed, final=False, model_type="lstm", epoch=30):
    torch.manual_seed(seed)
    np.random.seed(seed)

    # PERBAIKAN: Gunakan dataset_loader (mode="pose")
    dl_train, dl_val, dl_test, info = get_dataloaders(batch_size=32, mode="pose", format_cnn=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelRNN(rnn_type=model_type).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    history = {"loss": [], "val_acc": []}
    best_f1 = 0.0
    best_model_path = AKAR / "results" / NIM / model_type / f"best_{model_type}.pt"

    for ep in range(epoch):
        model.train()
        total_loss = 0.0
        jumlah_batch = 0

        for xb, yb in dl_train:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            jumlah_batch += 1

        # Validasi
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for xb, yb in dl_val:
                xb, yb = xb.to(device), yb.to(device)
                preds = model(xb).argmax(1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(yb.cpu().numpy())

        from sklearn.metrics import f1_score
        val_acc = float(np.mean(np.array(all_preds) == np.array(all_labels)))
        val_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        
        rata_loss = total_loss / max(jumlah_batch, 1)
        history["loss"].append(rata_loss)
        history["val_acc"].append(val_acc)

        print(f"Epoch {ep+1:02d}/{epoch} | Loss: {rata_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        # Simpan model terbaik
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), best_model_path)

    # Muat model terbaik untuk prediksi
    model.load_state_dict(torch.load(best_model_path))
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

    # Simpan riwayat training
    with open(out / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    print(f"Hasil {args.model.upper()} disimpan di {out}")


if __name__ == "__main__":
    main()