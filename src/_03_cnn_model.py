"""
src/_03_cnn_model.py
====================
Definisi arsitektur 1D-CNN (Sprint 1 & Sprint 2 ResSE-1DCNN) serta utilitas
pelatihan/evaluasi bersama yang dapat diimpor oleh ``03_train_cnn.py``,
``05_evaluate_cnn.py``, ``07_cnn_sprint2_ablation.py``, dan ``models/122450100/run.py``.
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from src.protokol import data

N_KELAS = data.N_KELAS
KELAS = list(data.KELAS)


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation 1D untuk pembobotan adaptif antar-kanal temporal."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x.mean(dim=-1)).unsqueeze(-1)
        return x * w


class Block1DCNN(nn.Module):
    """Blok konvolusi 1D dengan BN, ReLU, opsional SE & Residual, MaxPool, dan Dropout."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel: int = 5,
        pool: int = 2,
        dropout: float = 0.3,
        use_se: bool = False,
        use_res: bool = False,
    ):
        super().__init__()
        pad = kernel // 2
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, padding=pad)
        self.bn = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch) if use_se else nn.Identity()
        self.use_res = use_res
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if (use_res and in_ch != out_ch) else nn.Identity()
        self.pool = nn.MaxPool1d(pool) if pool > 1 else nn.Identity()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.se(F.relu(self.bn(self.conv(x))))
        if self.use_res:
            h = F.relu(h + self.skip(x))
        return self.drop(self.pool(h))


class CNN1D(nn.Module):
    """1D-CNN untuk klasifikasi postur duduk (dan opsional regresi RULA).

    Input: ``(Batch, in_channels, 70)`` -> ``(Channels, Time)``.
    """

    def __init__(
        self,
        n_kelas: int = N_KELAS,
        in_channels: int = 132,
        ada_rula: bool = False,
        dropout: float = 0.3,
        channels: tuple[int, int, int] = (128, 256, 256),
        kernels: tuple[int, int, int] = (5, 5, 3),
        use_se: bool = False,
        use_res: bool = False,
        head_hidden: int = 128,
    ):
        super().__init__()
        self.ada_rula = ada_rula
        c1, c2, c3 = channels
        k1, k2, k3 = kernels
        self.backbone = nn.Sequential(
            Block1DCNN(in_channels, c1, kernel=k1, pool=2, dropout=dropout, use_se=use_se, use_res=use_res),
            Block1DCNN(c1, c2, kernel=k2, pool=2, dropout=dropout, use_se=use_se, use_res=use_res),
            Block1DCNN(c2, c3, kernel=k3, pool=1, dropout=dropout, use_se=use_se, use_res=use_res),
            nn.AdaptiveAvgPool1d(1),
        )
        self.kepala_klasifikasi = nn.Sequential(
            nn.Dropout(dropout) if use_res else nn.Identity(),
            nn.Linear(c3, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, n_kelas),
        )
        if ada_rula:
            self.kepala_rula = nn.Sequential(
                nn.Linear(c3, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x).squeeze(-1)
        logits = self.kepala_klasifikasi(feat)
        if self.ada_rula:
            return logits, self.kepala_rula(feat).squeeze(-1)
        return logits


@dataclass(frozen=True)
class CNNConfig:
    """Konfigurasi eksperimen 1D-CNN."""

    nama: str = "ablasi1d_res_se_relpose"
    grup: str = "Ablasi 1: Arsitektur & Kernel"
    deskripsi: str = "ResSE-1DCNN + representasi pose relatif (hip-centered, torso-scaled, vel, vis)"
    mode: str = "pose_relatif"
    skema_norm: str = "per_kanal"
    channels: tuple[int, int, int] = (64, 128, 128)
    kernels: tuple[int, int, int] = (5, 5, 3)
    use_se: bool = True
    use_res: bool = True
    head_hidden: int = 64
    epochs: int = 50
    batch_size: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    dropout: float = 0.2
    label_smoothing: float = 0.0
    use_class_weights: bool = False
    use_aug: bool = False
    use_scheduler: bool = True
    patience: int = 50
    lambda_rula: float = 0.1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


KONFIG_FINAL_SPRINT2 = CNNConfig()


def _augment_batch(xb: torch.Tensor, rng: np.random.Generator, noise_std: float = 0.03) -> torch.Tensor:
    """Augmentasi ringan khusus data Train: jitter Gaussian & pergeseran temporal tepi."""
    xb = xb + noise_std * torch.randn_like(xb)
    shift = int(rng.integers(-3, 4))
    if shift > 0:
        pad = xb[:, :, :1].expand(-1, -1, shift)
        xb = torch.cat([pad, xb[:, :, :-shift]], dim=-1)
    elif shift < 0:
        s = -shift
        pad = xb[:, :, -1:].expand(-1, -1, s)
        xb = torch.cat([xb[:, :, s:], pad], dim=-1)
    return xb


def _prediksi_split(
    model: CNN1D,
    X: np.ndarray,
    device: torch.device,
    ada_rula: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).to(device)
        out = model(xt)
        if ada_rula:
            logits, rula_pred = out
            return logits.argmax(dim=1).cpu().numpy(), rula_pred.cpu().numpy()
        return out.argmax(dim=1).cpu().numpy(), None


def latih_dan_evaluasi_konfigurasi(
    cfg: CNNConfig,
    seed: int = 1,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Latih satu konfigurasi 1D-CNN untuk satu seed pada data protokol resmi.

    Pemilihan bobot terbaik dilakukan strictly berdasarkan Validasi (F1-Macro),
    tanpa menyentuh data Test selama pelatihan.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X_tr, y_tr, X_va, y_va, X_te, y_te = data.get_numpy_splits(
        mode=cfg.mode,
        format_cnn=True,
        normalisasi=True,
        skema_norm=cfg.skema_norm,
    )

    ada_rula = data.ada_rula()
    yr_tr = yr_va = yr_te = None
    if ada_rula:
        _, yr_tr_raw, _, yr_va_raw, _, yr_te_raw = data.muat_rula()
        mean_rula = float(np.nanmean(yr_tr_raw))
        yr_tr = np.where(np.isnan(yr_tr_raw), mean_rula, yr_tr_raw).astype(np.float32)
        yr_va = np.where(np.isnan(yr_va_raw), mean_rula, yr_va_raw).astype(np.float32)
        yr_te = np.where(np.isnan(yr_te_raw), mean_rula, yr_te_raw).astype(np.float32)

    in_channels = int(X_tr.shape[1])
    model = CNN1D(
        n_kelas=N_KELAS,
        in_channels=in_channels,
        ada_rula=ada_rula,
        dropout=cfg.dropout,
        channels=cfg.channels,
        kernels=cfg.kernels,
        use_se=cfg.use_se,
        use_res=cfg.use_res,
        head_hidden=cfg.head_hidden,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    class_weights = None
    if cfg.use_class_weights:
        cnt = np.bincount(y_tr, minlength=N_KELAS).astype(np.float32)
        class_weights = torch.tensor(
            cnt.sum() / (N_KELAS * np.maximum(cnt, 1.0)),
            dtype=torch.float32,
            device=device,
        )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
        if cfg.use_scheduler
        else None
    )

    xt = torch.from_numpy(np.ascontiguousarray(X_tr, dtype=np.float32)).to(device)
    yt = torch.from_numpy(np.ascontiguousarray(y_tr, dtype=np.int64)).to(device)
    yrt = torch.from_numpy(yr_tr).to(device) if yr_tr is not None else None

    rng = np.random.default_rng(seed)
    riwayat: list[dict[str, Any]] = []
    terbaik: dict[str, Any] = {"val_f1": -1.0, "epoch": 0, "state_dict": None}
    t0 = time.perf_counter()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = rng.permutation(len(xt))
        total_loss = 0.0
        for start in range(0, len(xt), cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            xb = xt[idx].clone()
            yb = yt[idx]
            if cfg.use_aug:
                xb = _augment_batch(xb, rng)

            optimizer.zero_grad()
            if ada_rula and yrt is not None:
                logits, rula_pred = model(xb)
                loss_cls = F.cross_entropy(
                    logits, yb, weight=class_weights, label_smoothing=cfg.label_smoothing
                )
                loss = loss_cls + cfg.lambda_rula * F.l1_loss(rula_pred, yrt[idx])
            else:
                logits = model(xb)
                loss = F.cross_entropy(
                    logits, yb, weight=class_weights, label_smoothing=cfg.label_smoothing
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)

        if scheduler is not None:
            scheduler.step()

        pred_va_ep, _ = _prediksi_split(model, X_va, device, ada_rula)
        val_f1_ep = float(f1_score(y_va, pred_va_ep, average="macro", zero_division=0))
        val_acc_ep = float(accuracy_score(y_va, pred_va_ep))
        riwayat.append({
            "epoch": ep,
            "loss": round(total_loss / len(xt), 4),
            "val_f1": round(val_f1_ep, 4),
            "val_acc": round(val_acc_ep, 4),
        })

        if val_f1_ep > terbaik["val_f1"]:
            terbaik["val_f1"] = val_f1_ep
            terbaik["epoch"] = ep
            terbaik["state_dict"] = copy.deepcopy(model.state_dict())

        if ep - terbaik["epoch"] >= cfg.patience:
            break

    durasi = time.perf_counter() - t0
    model.load_state_dict(terbaik["state_dict"])

    pred_va, pred_rula_va = _prediksi_split(model, X_va, device, ada_rula)
    pred_te, pred_rula_te = _prediksi_split(model, X_te, device, ada_rula)

    val_f1 = float(f1_score(y_va, pred_va, average="macro", zero_division=0))
    val_acc = float(accuracy_score(y_va, pred_va))
    test_f1 = float(f1_score(y_te, pred_te, average="macro", zero_division=0))
    test_acc = float(accuracy_score(y_te, pred_te))

    val_f1_cls = f1_score(y_va, pred_va, average=None, labels=list(range(N_KELAS)), zero_division=0)
    test_f1_cls = f1_score(y_te, pred_te, average=None, labels=list(range(N_KELAS)), zero_division=0)

    val_mae_rula = (
        float(np.abs(yr_va - pred_rula_va).mean())
        if (ada_rula and yr_va is not None and pred_rula_va is not None)
        else None
    )
    test_mae_rula = (
        float(np.abs(yr_te - pred_rula_te).mean())
        if (ada_rula and yr_te is not None and pred_rula_te is not None)
        else None
    )

    return {
        "config": cfg.to_dict(),
        "seed": int(seed),
        "perangkat": str(device),
        "n_params": int(n_params),
        "in_channels": in_channels,
        "ada_rula": ada_rula,
        "epoch_terbaik": int(terbaik["epoch"]),
        "durasi_detik": round(durasi, 2),
        "val_macro_f1": round(val_f1, 6),
        "val_acc": round(val_acc, 6),
        "test_macro_f1": round(test_f1, 6),
        "test_acc": round(test_acc, 6),
        "val_mae_rula": round(val_mae_rula, 6) if val_mae_rula is not None else None,
        "test_mae_rula": round(test_mae_rula, 6) if test_mae_rula is not None else None,
        "val_f1_rinci": {k: round(float(v), 4) for k, v in zip(KELAS, val_f1_cls)},
        "test_f1_rinci": {k: round(float(v), 4) for k, v in zip(KELAS, test_f1_cls)},
        "pred_val": pred_va,
        "pred_test": pred_te,
        "y_val": y_va,
        "y_test": y_te,
        "riwayat": riwayat,
        "state_dict": terbaik["state_dict"],
        "model_kwargs": {
            "n_kelas": N_KELAS,
            "in_channels": in_channels,
            "ada_rula": ada_rula,
            "dropout": cfg.dropout,
            "channels": cfg.channels,
            "kernels": cfg.kernels,
            "use_se": cfg.use_se,
            "use_res": cfg.use_res,
            "head_hidden": cfg.head_hidden,
        },
        "arsitektur": str(model),
    }
