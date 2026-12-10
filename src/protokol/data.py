"""Pemuat dan pemotong jendela data standar Tim 05 — Penilaian Postur Duduk.

Diperbarui pada Sprint 2 (Tiket #27 — Koreksi Protokol Sprint 1) agar selaras dengan
data rekaman aktual di ``data/processed/`` serta ``data/MANIFEST.json``.

Spesifikasi protokol:
- Sumber primer : rekaman meja uji kamera 640x480 @ 0.1 s (10 fps), 8 detik/kondisi.
- Ekstraksi pose: 33 landmark MediaPipe Pose × (x, y, z, visibility) = 132 kanal.
- Pemotongan jendela:
  1. Penyelarasan isyarat ``k -> k+2`` (``GESER_KONDISI = 2``) dalam partisipan & blok sama,
     menghasilkan 64 kondisi valid dari 80 kondisi awal.
  2. Pembuangan ``1 detik`` pertama (``BUANG_FRAME = 10`` frame awal fase transisi),
     lalu disamakan menjadi ``FRAME_VALID = 70`` frame per kondisi (``[64, 70, 132]``).
- Pembagian split subject-independent deterministik (tanpa kebocoran antar-partisipan):
  - Train : P04, P05, P06, P07 (32 kondisi)
  - Val   : P02, P03           (16 kondisi)
  - Test  : P01, P08           (16 kondisi)
- Aturan normalisasi: ``muat()`` mengembalikan data mentah tanpa normalisasi (kontrak starter
  untuk ``evaluate.py`` dan ``baseline.py``). Fungsi ``get_numpy_splits()`` dan
  ``get_dataloaders()`` mem-fit parameter normalisasi HANYA pada data Train.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from src.common import manifest, split

TUGAS = "klasifikasi"

AKAR = manifest.AKAR
POSE_NPZ = AKAR / "data" / "processed" / "pose.npz"
DATASET_NPZ = AKAR / "data" / "processed" / "dataset_kondisi.npz"
SPLIT_NPZ = AKAR / "data" / "processed" / "split_indices.npz"
LABEL_CSV = AKAR / "data" / "processed" / "label_bersih.csv"

FPS = 10
DURASI_S = 8
FRAME_KONDISI = FPS * DURASI_S   # 80 frame per kondisi (teoritis)
BUANG_FRAME = FPS                # 1 detik pertama (10 frame) dibuang
FRAME_VALID = FRAME_KONDISI - BUANG_FRAME  # 70 frame valid per kondisi
GESER_KONDISI = 2                # Penyelarasan isyarat kondisi k -> k+2
N_LANDMARK = 33
N_KOORD = 4                      # (x, y, z, visibility)
N_FITUR_POSE = N_LANDMARK * N_KOORD  # 132

KELAS = ("tegak", "membungkuk", "bersandar", "condong ke kiri", "condong ke kanan")
N_KELAS = len(KELAS)

PARTISIPAN = tuple(f"P{i:02d}" for i in range(1, 9))
PARTISIPAN_TRAIN = ("P04", "P05", "P06", "P07")
PARTISIPAN_VAL = ("P02", "P03")
PARTISIPAN_TEST = ("P01", "P08")
SEED = split.SEED_SPLIT          # 2026


@dataclass
class SplitInfo:
    """Metadata pembagian data subject-independent."""

    idx_train: np.ndarray
    idx_val: np.ndarray
    idx_test: np.ndarray
    partisipan_train: list[str] = field(default_factory=lambda: list(PARTISIPAN_TRAIN))
    partisipan_val: list[str] = field(default_factory=lambda: list(PARTISIPAN_VAL))
    partisipan_test: list[str] = field(default_factory=lambda: list(PARTISIPAN_TEST))
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    ada_rula: bool = False
    fitur_shape: tuple[int, ...] = ()
    data_hash: str = ""


def get_data_hash() -> str:
    """Hitung ``data_hash`` sesuai ``data/MANIFEST.json`` dan ``SEED_SPLIT``."""
    return manifest.data_hash(f"split:{SEED}".encode())


def potong_frame_kondisi(
    t_host_all: np.ndarray,
    keypoints_all: np.ndarray,
    deteksi_ok_all: np.ndarray,
    t_mulai: float,
    t_selesai: float,
    n_buang: int = BUANG_FRAME,
    n_valid: int = FRAME_VALID,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Potong satu jendela kondisi dalam ``[t_mulai, t_selesai)`` dan buang 1 detik awal.

    Frame gagal deteksi (``deteksi_ok=False``) diisi dengan forward-fill. Panjang urutan
    kemudian di-resample atau di-pad tepat ke ``n_valid`` frame (bawaan 70).
    """
    mask = (t_host_all >= t_mulai) & (t_host_all < t_selesai)
    idx = np.where(mask)[0]
    n_asli = int(len(idx))

    if n_asli <= n_buang:
        return (
            np.zeros((n_valid, N_LANDMARK, N_KOORD), dtype=np.float32),
            np.zeros(n_valid, dtype=bool),
            n_asli,
        )

    idx_valid = idx[n_buang:]
    kp = keypoints_all[idx_valid].copy()
    ok = deteksi_ok_all[idx_valid].copy()

    for t in range(len(kp)):
        if not ok[t] and t > 0:
            kp[t] = kp[t - 1]
            ok[t] = ok[t - 1]

    n_sisa = len(kp)
    if n_sisa >= n_valid:
        idx_resample = np.round(np.linspace(0, n_sisa - 1, n_valid)).astype(int)
        kp_out = kp[idx_resample]
        ok_out = ok[idx_resample]
    else:
        pad = n_valid - n_sisa
        kp_out = np.concatenate([kp, np.tile(kp[-1:], (pad, 1, 1))], axis=0)
        ok_out = np.concatenate([ok, np.zeros(pad, dtype=bool)], axis=0)

    return kp_out.astype(np.float32), ok_out, n_asli


def _baca_partisipan_label(label_csv: Path = LABEL_CSV) -> np.ndarray:
    if not label_csv.exists():
        raise FileNotFoundError(
            f"label_bersih.csv tidak ditemukan di {label_csv}. "
            "Jalankan: python src/02_prepare_dataset.py"
        )
    with label_csv.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{label_csv} kosong.")
    return np.array([r["partisipan"].strip() for r in rows])


def _validasi_split(
    partisipan_arr: np.ndarray,
    idx_train: np.ndarray,
    idx_val: np.ndarray,
    idx_test: np.ndarray,
) -> None:
    """Pastikan tidak ada partisipan/sesi yang bocor antar split."""
    p_train = set(partisipan_arr[idx_train])
    p_val = set(partisipan_arr[idx_val])
    p_test = set(partisipan_arr[idx_test])

    bocor_tv = p_train & p_val
    bocor_tt = p_train & p_test
    bocor_vt = p_val & p_test
    if bocor_tv or bocor_tt or bocor_vt:
        raise AssertionError(
            f"KEBOCORAN SPLIT TERDETEKSI! "
            f"Train∩Val={bocor_tv}, Train∩Test={bocor_tt}, Val∩Test={bocor_vt}"
        )
    if not (len(idx_train) and len(idx_val) and len(idx_test)):
        raise AssertionError("Salah satu partisi split (Train/Val/Test) kosong.")


def _muat_arsip(dataset_npz: Path = DATASET_NPZ) -> dict[str, np.ndarray]:
    if not dataset_npz.exists():
        raise FileNotFoundError(
            f"dataset_kondisi.npz tidak ditemukan di {dataset_npz}. "
            "Jalankan: python src/02_prepare_dataset.py"
        )
    with np.load(dataset_npz, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def split_per_partisipan(
    dataset_npz: Path = DATASET_NPZ,
    label_csv: Path = LABEL_CSV,
    simpan_indeks: bool = False,
) -> SplitInfo:
    """Bangun indeks split deterministik per partisipan (P04-07 / P02-03 / P01,P08)."""
    partisipan_arr = _baca_partisipan_label(label_csv)
    idx_train = np.where(np.isin(partisipan_arr, PARTISIPAN_TRAIN))[0]
    idx_val = np.where(np.isin(partisipan_arr, PARTISIPAN_VAL))[0]
    idx_test = np.where(np.isin(partisipan_arr, PARTISIPAN_TEST))[0]

    _validasi_split(partisipan_arr, idx_train, idx_val, idx_test)

    with np.load(dataset_npz, allow_pickle=True) as z:
        ada_rula_flag = "y_rula" in z.files
        fitur_shape = tuple(z["X_fitur"].shape) if "X_fitur" in z.files else ()

    if simpan_indeks or not SPLIT_NPZ.exists():
        SPLIT_NPZ.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            SPLIT_NPZ,
            idx_train=idx_train,
            idx_val=idx_val,
            idx_test=idx_test,
            partisipan_train=np.array(PARTISIPAN_TRAIN),
            partisipan_val=np.array(PARTISIPAN_VAL),
            partisipan_test=np.array(PARTISIPAN_TEST),
        )

    return SplitInfo(
        idx_train=idx_train,
        idx_val=idx_val,
        idx_test=idx_test,
        n_train=int(len(idx_train)),
        n_val=int(len(idx_val)),
        n_test=int(len(idx_test)),
        ada_rula=ada_rula_flag,
        fitur_shape=fitur_shape,
        data_hash=get_data_hash(),
    )


def muat() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Kontrak starter untuk klasifikasi postur: ``(X_tr, y_tr, X_va, y_va, X_te, y_te)``.

    ``X_*`` bertipe float32 dengan bentuk ``(N, 70, 132)`` tanpa normalisasi.
    """
    arsip = _muat_arsip()
    info = split_per_partisipan()
    X = np.asarray(arsip["X_pose"], dtype=np.float32)
    y = np.asarray(arsip["y_postur"], dtype=np.int64)
    return (
        X[info.idx_train], y[info.idx_train],
        X[info.idx_val], y[info.idx_val],
        X[info.idx_test], y[info.idx_test],
    )


def ada_rula(dataset_npz: Path = DATASET_NPZ) -> bool:
    """Cek apakah target regresi RULA (``y_rula``) tersedia pada arsip dataset."""
    if not dataset_npz.exists():
        return False
    with np.load(dataset_npz, allow_pickle=True) as z:
        return "y_rula" in z.files


def muat_rula() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split regresi RULA sekunder dengan partisi yang identik dengan ``muat()``."""
    arsip = _muat_arsip()
    if "y_rula" not in arsip:
        raise RuntimeError(
            "Target 'y_rula' belum tersedia pada data/processed/dataset_kondisi.npz "
            "(berkas rula.csv belum tersedia saat preprocessing)."
        )
    info = split_per_partisipan()
    X = np.asarray(arsip["X_pose"], dtype=np.float32)
    yr = np.asarray(arsip["y_rula"], dtype=np.float32)
    return (
        X[info.idx_train], yr[info.idx_train],
        X[info.idx_val], yr[info.idx_val],
        X[info.idx_test], yr[info.idx_test],
    )


def ekstrak_pose_relatif(X_pose: np.ndarray) -> np.ndarray:
    """Ubah pose ``(N, T, 132)`` menjadi fitur invarian posisi/skala ``(N, T, 231)``.

    Koordinat ``(x, y, z)`` dipusatkan ke titik tengah pinggul (landmark 23 & 24)
    dan diskalakan oleh panjang torso (jarak tengah bahu 11-12 ke tengah pinggul),
    lalu digabungkan dengan kecepatan antar-frame dan nilai visibility (33×7 = 231).
    """
    N, T, _ = X_pose.shape
    P = X_pose.reshape(N, T, N_LANDMARK, N_KOORD).astype(np.float32)
    hip = 0.5 * (P[:, :, 23:24, :3] + P[:, :, 24:25, :3])
    sh = 0.5 * (P[:, :, 11:12, :3] + P[:, :, 12:13, :3])
    torso_len = np.linalg.norm(sh[:, :, :, :2] - hip[:, :, :, :2], axis=-1, keepdims=True)
    scale = np.clip(torso_len, 0.05, None)

    rel_xyz = (P[:, :, :, :3] - hip) / scale
    # Kondisi gagal deteksi total (seluruh frame nol) tetap dipertahankan nol
    frame_valid = (np.abs(P[:, :, :, :3]).sum(axis=(2, 3), keepdims=True) > 1e-6)
    rel_xyz = np.where(frame_valid, rel_xyz, 0.0)

    vel = np.zeros_like(rel_xyz)
    vel[:, 1:] = rel_xyz[:, 1:] - rel_xyz[:, :-1]
    vel[:, 1:] = np.where(frame_valid[:, 1:] & frame_valid[:, :-1], vel[:, 1:], 0.0)

    vis = P[:, :, :, 3:4]
    out = np.concatenate([rel_xyz, vel, vis], axis=-1)
    return out.reshape(N, T, -1).astype(np.float32)


def normalisasi_train_only(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    skema: str = "per_kanal",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalisasi Z-score dengan parameter (mean, std) di-fit hanya pada ``X_train``."""
    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    if skema == "none":
        zeros = np.zeros((1,), dtype=np.float32)
        ones = np.ones((1,), dtype=np.float32)
        return X_train, X_val, X_test, zeros, ones

    if skema == "per_kanal" and X_train.ndim == 3:
        mu = X_train.mean(axis=(0, 1), keepdims=True)
        sd = np.clip(X_train.std(axis=(0, 1), keepdims=True), 1e-5, None)
        return (X_train - mu) / sd, (X_val - mu) / sd, (X_test - mu) / sd, mu, sd

    if skema in ("per_fitur", "per_kanal"):
        X_flat = X_train.reshape(len(X_train), -1)
        mu = X_flat.mean(axis=0, keepdims=True)
        sd = np.clip(X_flat.std(axis=0, keepdims=True), 1e-5, None)
        def _apply(X: np.ndarray) -> np.ndarray:
            return ((X.reshape(len(X), -1) - mu) / sd).reshape(X.shape).astype(np.float32)
        return _apply(X_train), _apply(X_val), _apply(X_test), mu, sd

    raise ValueError(f"skema normalisasi tidak dikenal: '{skema}'")


def get_numpy_splits(
    dataset_npz: Path = DATASET_NPZ,
    mode: str = "pose",
    format_cnn: bool = True,
    normalisasi: bool = True,
    skema_norm: str = "per_kanal",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Muat split standar untuk semua jalur (CNN, AE, RNN, Transformer, TL, baseline).

    Args:
        mode: ``"pose"`` ``[N, 70, 132]``, ``"pose_relatif"`` ``[N, 70, 231]``,
              atau ``"fitur"`` ``[N, 255]``.
        format_cnn: Jika ``True`` untuk mode sekuens, transpose ke ``(N, C, T)``.
        normalisasi: Jika ``True``, lakukan Z-score fit pada data Train saja.
        skema_norm: ``"per_kanal"`` (disarankan), ``"per_fitur"``, atau ``"none"``.
    """
    arsip = _muat_arsip(dataset_npz)
    info = split_per_partisipan(dataset_npz)

    if mode == "pose":
        X_all = np.asarray(arsip["X_pose"], dtype=np.float32)
    elif mode == "pose_relatif":
        X_all = ekstrak_pose_relatif(np.asarray(arsip["X_pose"], dtype=np.float32))
    elif mode == "fitur":
        X_all = np.asarray(arsip["X_fitur"], dtype=np.float32)
    else:
        raise ValueError(f"mode harus 'pose', 'pose_relatif', atau 'fitur', bukan '{mode}'")

    y_all = np.asarray(arsip["y_postur"], dtype=np.int64)
    X_tr, X_va, X_te = X_all[info.idx_train], X_all[info.idx_val], X_all[info.idx_test]

    if normalisasi and skema_norm != "none":
        X_tr, X_va, X_te, _, _ = normalisasi_train_only(X_tr, X_va, X_te, skema=skema_norm)

    if mode in ("pose", "pose_relatif") and format_cnn:
        X_tr = X_tr.transpose(0, 2, 1)
        X_va = X_va.transpose(0, 2, 1)
        X_te = X_te.transpose(0, 2, 1)

    return (
        X_tr, y_all[info.idx_train],
        X_va, y_all[info.idx_val],
        X_te, y_all[info.idx_test],
    )


def get_dataloaders(
    dataset_npz: Path = DATASET_NPZ,
    batch_size: int = 16,
    mode: str = "pose",
    format_cnn: bool = True,
    normalisasi: bool = True,
    skema_norm: str = "per_kanal",
    num_workers: int = 0,
    pin_memory: bool = False,
):
    """Kembalikan ``(dl_train, dl_val, dl_test, info)`` PyTorch DataLoader."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    X_tr, y_tr, X_va, y_va, X_te, y_te = get_numpy_splits(
        dataset_npz=dataset_npz,
        mode=mode,
        format_cnn=format_cnn,
        normalisasi=normalisasi,
        skema_norm=skema_norm,
    )
    info = split_per_partisipan(dataset_npz)

    def _to_dl(X: np.ndarray, y: np.ndarray, shuffle: bool) -> DataLoader:
        ds = TensorDataset(
            torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(y, dtype=np.int64)),
        )
        return DataLoader(
            ds, batch_size=batch_size, shuffle=shuffle,
            num_workers=num_workers, pin_memory=pin_memory,
        )

    return _to_dl(X_tr, y_tr, True), _to_dl(X_va, y_va, False), _to_dl(X_te, y_te, False), info


def verifikasi_split(dataset_npz: Path = DATASET_NPZ) -> SplitInfo:
    """Jalankan verifikasi menyeluruh atas protokol, split, bentuk tensor, dan ``data_hash``."""
    arsip = _muat_arsip(dataset_npz)
    info = split_per_partisipan(dataset_npz)

    X = arsip["X_pose"]
    y = arsip["y_postur"]
    total = info.n_train + info.n_val + info.n_test
    assert total == 64, f"Total kondisi pasca k+2 seharusnya 64, dapat {total}"
    assert X.shape == (64, FRAME_VALID, N_FITUR_POSE), f"Bentuk X_pose {X.shape} tidak sesuai"
    assert not np.isnan(X).any() and not np.isinf(X).any(), "X_pose mengandung NaN/Inf"
    assert len(y) == 64, "Panjang y_postur tidak sesuai"

    print("[src.protokol.data] Verifikasi Protokol Tim 05 LOLOS")
    print(f"  data_hash : {info.data_hash}")
    print(f"  Split     : Train={info.n_train} {info.partisipan_train} | "
          f"Val={info.n_val} {info.partisipan_val} | Test={info.n_test} {info.partisipan_test}")
    print(f"  X_pose    : {X.shape} | ada_rula={info.ada_rula}")
    return info


if __name__ == "__main__":
    verifikasi_split()
