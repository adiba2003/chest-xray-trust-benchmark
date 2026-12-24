"""Training loop, checkpoint persistence, and logit/uncertainty inference."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .factory import build_model


def set_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class BinaryFocalLoss(nn.Module):
    """Binary focal loss for optional class-imbalance ablation."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        return (alpha_t * ((1.0 - pt) ** self.gamma) * bce).mean()


def _build_loss(train_labels: np.ndarray, loss_type: str = "bce", use_pos_weight: bool = True, device: str = "cpu") -> nn.Module:
    if loss_type == "focal":
        return BinaryFocalLoss()
    if use_pos_weight:
        pos = float((train_labels == 1).sum())
        neg = float((train_labels == 0).sum())
        weight = torch.tensor([neg / max(pos, 1.0)], dtype=torch.float32, device=device)
        return nn.BCEWithLogitsLoss(pos_weight=weight)
    return nn.BCEWithLogitsLoss()


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cuda",
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Run deterministic inference and return logits, labels, and metadata DataFrame."""
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    meta_rows: List[Dict[str, Any]] = []

    for batch in loader:
        if len(batch) == 3:
            imgs, labels, meta = batch
            batch_size = len(labels)
            for i in range(batch_size):
                meta_rows.append({k: meta[k][i] for k in meta})
        else:
            imgs, labels = batch

        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(labels.numpy())

    return (
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
        pd.DataFrame(meta_rows),
    )


@torch.no_grad()
def predict_mc_dropout(
    model: nn.Module,
    loader: DataLoader,
    device: str = "cuda",
    passes: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate predictive mean probability and epistemic variance via MC Dropout."""
    model.eval()
    # Enable dropout layers only while keeping BatchNorm/LayerNorm in eval mode
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()

    pass_probs: List[np.ndarray] = []
    labels_ref: np.ndarray | None = None

    for _ in range(passes):
        logits_list, labels_list = [], []
        for batch in loader:
            imgs, labels = batch[0].to(device, non_blocking=True), batch[1]
            logits = model(imgs)
            logits_list.append(torch.sigmoid(logits).cpu().numpy())
            if labels_ref is None:
                labels_list.append(labels.numpy())
        pass_probs.append(np.concatenate(logits_list, axis=0))
        if labels_ref is None:
            labels_ref = np.concatenate(labels_list, axis=0)

    stacked = np.stack(pass_probs, axis=0)  # (passes, N)
    mean_probs = stacked.mean(axis=0)
    var_probs = stacked.var(axis=0)
    model.eval()
    return mean_probs, var_probs, labels_ref if labels_ref is not None else np.array([])


def combine_ensemble_logits(logits_list: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute deep-ensemble mean probability and predictive variance across seed models."""
    probs_stack = np.stack([1.0 / (1.0 + np.exp(-lg)) for lg in logits_list], axis=0)
    return probs_stack.mean(axis=0), probs_stack.var(axis=0)


def train_model(
    arch_name: str,
    seed: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_labels: np.ndarray,
    checkpoints_dir: str | Path,
    cfg: Dict[str, Any],
    prep_variant: str = "standard",
    device: str = "cuda",
    resume: bool = True,
) -> Tuple[Path, Dict[str, Any]]:
    """Train a backbone for one seed and save best checkpoint + training history."""
    set_seed(seed)
    ckpt_root = Path(checkpoints_dir)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    run_id = f"{arch_name}_{prep_variant}_seed{seed}"
    ckpt_path = ckpt_root / f"{run_id}_best.pt"
    hist_path = ckpt_root / f"{run_id}_history.json"

    if resume and ckpt_path.exists() and hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            history = json.load(f)
        return ckpt_path, history

    t_cfg = cfg["training"]
    model = build_model(arch_name, pretrained=True, dropout_rate=t_cfg["dropout_rate"]).to(device)
    criterion = _build_loss(
        train_labels=train_labels,
        loss_type=t_cfg.get("loss_type", "bce"),
        use_pos_weight=t_cfg.get("use_pos_weight", True),
        device=device,
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": t_cfg["lr"]},
            {"params": model.classifier.parameters(), "lr": t_cfg["lr"] * 5.0},
        ],
        weight_decay=t_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_cfg["epochs"])
    use_amp = bool(t_cfg.get("amp", True) and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    epochs_no_improve = 0
    history: Dict[str, Any] = {"run_id": run_id, "epochs": [], "best_val_auc": -1.0}

    for epoch in range(1, t_cfg["epochs"] + 1):
        model.train()
        running_loss = 0.0
        n_samples = 0

        for batch in tqdm(train_loader, desc=f"[{run_id}] Epoch {epoch}/{t_cfg['epochs']}", leave=False):
            imgs = batch[0].to(device, non_blocking=True)
            targets = batch[1].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(imgs)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item()) * len(targets)
            n_samples += len(targets)

        scheduler.step()
        train_loss = running_loss / max(n_samples, 1)

        val_logits, val_labels, _ = predict_logits(model, val_loader, device=device)
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        val_auc = float(roc_auc_score(val_labels, val_probs)) if len(np.unique(val_labels)) > 1 else 0.5

        history["epochs"].append({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc})
        print(f"[{run_id}] Epoch {epoch:02d}/{t_cfg['epochs']} | loss={train_loss:.4f} | val_auc={val_auc:.4f} | best={max(best_auc, val_auc):.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            epochs_no_improve = 0
            history["best_val_auc"] = best_auc
            torch.save(
                {
                    "arch_name": arch_name,
                    "prep_variant": prep_variant,
                    "seed": seed,
                    "epoch": epoch,
                    "val_auc": best_auc,
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= t_cfg["patience"]:
                break

    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return ckpt_path, history
