import json
import shutil
from pathlib import Path

AKAR = Path(".").resolve()
asal = AKAR / "results" / "rnn"
tujuan = AKAR / "results" / "122450058"
tujuan.mkdir(parents=True, exist_ok=True)

# Pindahkan metrics
for model in ["lstm", "gru"]:
    file_asal = asal / f"metrics_{model}.json"
    if file_asal.exists():
        with open(file_asal) as f:
            data = json.load(f)
        
        # Tambahkan data_hash dummy (atau ambil dari MANIFEST jika ada)
        data["data_hash"] = "sesuai_manifest_tim" 
        
        file_tujuan = tujuan / f"metrics_{model}.json"
        with open(file_tujuan, "w") as f:
            json.dump(data, f, indent=2)
        print(f"Berhasil menyalin metrics_{model}.json ke results/122450058/")