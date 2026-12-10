from pathlib import Path
import sys, json, time
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_transformer import ModelTransformer, HIPER
from src.dataset_loader import KELAS, _muat_data, split_per_partisipan, get_numpy_splits

OUT = ROOT / "artifacts" / "transformer"
CKPT = ROOT / "results" / "transformer" / "best_transformer.pt"
OUT.mkdir(parents=True, exist_ok=True)

def main():
    model = ModelTransformer(
        n_fitur=132, n_kelas=len(KELAS),
        patch=HIPER["patch"], d_model=HIPER["d_model"],
        n_head=HIPER["n_head"], n_layer=HIPER["n_layer"],
        ff=HIPER["ff"], dropout=HIPER["dropout"]
    )

    state = torch.load(CKPT, map_location="cpu")
    model.load_state_dict(state)
    model.eval()

    data = _muat_data()
    info = split_per_partisipan()
    X_train = data["X_pose"][info.idx_train].astype(np.float32)
    flat = X_train.reshape(len(X_train), -1)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0) + 1e-7
    np.savez(OUT / "normalisasi.npz", mean=mean, std=std)

    _, _, X_val, y_val, _, _ = get_numpy_splits(mode="pose", format_cnn=False)
    x = torch.from_numpy(X_val.astype(np.float32))

    with torch.no_grad():
        pred = model(x).argmax(dim=1).numpy()

    n = min(5, len(y_val))
    pd.DataFrame({
        "label_asli": [KELAS[int(i)] for i in y_val[:n]],
        "prediksi": [KELAS[int(i)] for i in pred[:n]],
        "benar": (y_val[:n] == pred[:n])
    }).to_csv(OUT / "contoh_validasi.csv", index=False)

    sample = x[:1]
    with torch.no_grad():
        for _ in range(10):
            model(sample)
        t0 = time.perf_counter()
        for _ in range(100):
            model(sample)
        latency = (time.perf_counter() - t0) / 100 * 1000

    onnx_path = OUT / "transformer.onnx"
    onnx_ok = False
    try:
        torch.onnx.export(
            model, sample, str(onnx_path),
            input_names=["pose"], output_names=["logits"],
            dynamic_axes={"pose": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17, dynamo=False
        )
        onnx_ok = True
    except Exception as e:
        print("Ekspor ONNX gagal:", repr(e))

    hasil = {
        "model": "Transformer",
        "validation_accuracy": float((pred == y_val).mean()),
        "checkpoint_size_kb": round(CKPT.stat().st_size / 1024, 2),
        "latency_cpu_model_only_ms": round(latency, 4),
        "onnx_exported": onnx_ok,
        "onnx_size_kb": round(onnx_path.stat().st_size / 1024, 2) if onnx_ok else None,
        "catatan": "Latency belum termasuk ekstraksi MediaPipe."
    }
    (OUT / "hasil_purwarupa.json").write_text(json.dumps(hasil, indent=2), encoding="utf-8")
    print(json.dumps(hasil, indent=2))
    print(pd.read_csv(OUT / "contoh_validasi.csv").to_string(index=False))

if __name__ == "__main__":
    main()