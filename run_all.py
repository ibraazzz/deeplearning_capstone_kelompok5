from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path

AKAR = Path(__file__).resolve().parent

def jalankan(perintah: list[str]) -> bool:
    print("\n$", " ".join(perintah), flush=True)
    hasil = subprocess.run(perintah, cwd=AKAR)
    if hasil.returncode != 0:
        print(f"[GAGAL] Exit code {hasil.returncode}", flush=True)
        return False
    return True

def ambil_metrik(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--hanya", nargs="*", default=None)
    ap.add_argument("--tanpa-baseline", action="store_true")
    a = ap.parse_args()

    gagal = []
    ringkas = {}

    if not a.tanpa_baseline:
        cmd = [sys.executable, "-m", "src.common.baseline",
               "--seed", str(a.seeds[0])]
        if not jalankan(cmd):
            gagal.append("baseline")

    anggota = sorted(
        p for p in (AKAR / "models").iterdir()
        if p.is_dir() and (p / "run.py").exists()
        and p.name != "TEMPLATE"
        and (a.hanya is None or p.name in a.hanya)
    )

    for m in anggota:
        for s in a.seeds:
            cmd = [sys.executable, str(m / "run.py"), "--seed", str(s)]
            if a.final and s == a.seeds[-1]:
                cmd.append("--final")

            if not jalankan(cmd):
                gagal.append(f"{m.name} seed {s}")
                continue

            data = ambil_metrik(AKAR / "results" / m.name / "metrics.json")
            if data is None or "metrik" not in data:
                print(f"[PERINGATAN] metrics.json {m.name} tidak valid.")
                gagal.append(f"{m.name} seed {s}: metrics.json")
                continue

            ringkas.setdefault(m.name, []).append(data)

    baris = [
        "| NIM | Model | seed | val_acc | val_macro_f1 | test_acc | durasi (s) | perangkat |",
        "|---|---|---:|---:|---:|---:|---:|---|"
    ]

    bl = ambil_metrik(AKAR / "results" / "baseline" / "metrics.json")
    if bl and "metrik" in bl:
        mt = bl["metrik"]
        baris.append(
            f"| baseline | mlp dosen | {bl.get('seed','-')} | "
            f"{mt.get('val_acc', float('nan')):.4f} | "
            f"{mt.get('val_macro_f1', float('nan')):.4f} | — | "
            f"{bl.get('durasi_detik',0):.1f} | {bl.get('perangkat','')} |"
        )

    for nim, daftar in ringkas.items():
        for h in daftar:
            mt = h["metrik"]
            baris.append(
                f"| {nim} | {h.get('model','')} | {h.get('seed','-')} | "
                f"{mt.get('val_acc',float('nan')):.4f} | "
                f"{mt.get('val_macro_f1',float('nan')):.4f} | "
                f"{mt.get('test_acc',float('nan')):.4f} | "
                f"{h.get('durasi_detik',0):.1f} | {h.get('perangkat','')} |"
            )

    (AKAR / "reports").mkdir(exist_ok=True)
    out = AKAR / "reports" / "hasil_komparasi.md"
    isi = "# Hasil komparasi\n\n" + "\n".join(baris)
    isi += "\n\n## Status pengujian\n"
    isi += f"\nJumlah model dengan hasil tercatat: {len(ringkas)}"
    isi += f"\nJumlah proses gagal: {len(gagal)}\n"
    if gagal:
        isi += "\n" + "\n".join(f"- {x}" for x in gagal)
    else:
        isi += "\nSeluruh proses yang dijalankan berhasil.\n"
    out.write_text(isi, encoding="utf-8")

    print("\n=== RINGKASAN ===")
    print(f"Model dengan hasil: {len(ringkas)}")
    print(f"Proses gagal: {len(gagal)}")
    print(f"Laporan: {out}")

if __name__ == "__main__":
    main()
