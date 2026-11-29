"""Deterministic V5.1 training loop primitives; callers provide keyed batches."""

from __future__ import annotations

import copy
import io
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import numpy as np
import torch
from torch import nn


@dataclass
class EpochResult:
    train_loss: float
    validation_loss: float
    positive_bce: float
    negative_bce: float
    learning_rate: float
    logits: np.ndarray
    labels: np.ndarray


def balanced_validation_loss(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float, float]:
    """Return fixed-prior monitor plus per-class mean BCE values."""
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    truth = np.asarray(labels, dtype=np.int64).reshape(-1)
    if values.shape != truth.shape or not np.isfinite(values).all() or not np.isin(truth, [0, 1]).all():
        raise ValueError("validation logits/labels must be aligned and finite binary data")
    positive = truth == 1
    negative = truth == 0
    if not positive.any() or not negative.any():
        raise ValueError("balanced validation monitor requires both classes")
    # Stable BCE-with-logits in float64, matching mean reduction.
    bce = np.logaddexp(0.0, values) - truth * values
    pos_mean = float(bce[positive].mean())
    neg_mean = float(bce[negative].mean())
    return 0.35 * pos_mean + 0.65 * neg_mean, pos_mean, neg_mean


def _materialize(batches: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    result = list(batches)
    if not result:
        raise ValueError("training and validation batches must not be empty")
    return result


@torch.no_grad()
def evaluate(model: nn.Module, batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
             criterion: nn.Module, device: torch.device) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    for features, labels in batches:
        logits = model(features.to(device=device, dtype=torch.float32))
        all_logits.append(logits.detach().cpu().numpy().astype(np.float64, copy=False))
        all_labels.append(labels.detach().cpu().numpy().astype(np.int64, copy=False))
    values = np.concatenate(all_logits)
    truth = np.concatenate(all_labels)
    balanced, positive, negative = balanced_validation_loss(values, truth)
    return balanced, positive, negative, values, truth


def save_checkpoint(path: str | Path, payload: dict) -> None:
    """Atomically persist a CPU checkpoint so an interrupted Drive write is ignored."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    os.close(fd)
    try:
        # Serialize to a stable stream first: saving straight to the random
        # temporary filename embeds that filename in torch's zip member paths.
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        with open(temporary, "wb") as stream:
            stream.write(buffer.getvalue())
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def make_checkpoint(*, model: nn.Module, optimizer: torch.optim.Optimizer,
                    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
                    epoch: int, best_loss: float, best_state: dict,
                    patience_count: int, history: list[dict]) -> dict:
    return {
        "model": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": int(epoch),
        "best_loss": float(best_loss),
        "best_state": copy.deepcopy(best_state),
        "patience_count": int(patience_count),
        "history": copy.deepcopy(history),
        "torch_rng_state": torch.get_rng_state().cpu(),
        "cuda_rng": torch.cuda.get_rng_state_all(),
    }


def restore_checkpoint(payload: dict, *, model: nn.Module,
                       optimizer: torch.optim.Optimizer,
                       scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau) -> tuple[int, float, dict, int, list[dict]]:
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    torch.set_rng_state(payload["torch_rng_state"].cpu())
    torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return (int(payload["epoch"]), float(payload["best_loss"]),
            copy.deepcopy(payload["best_state"]), int(payload["patience_count"]),
            copy.deepcopy(payload["history"]))


def fit(model: nn.Module, *, device: torch.device, optimizer: torch.optim.Optimizer,
        train_batches_for_epoch: Callable[[int], Iterable[tuple[torch.Tensor, torch.Tensor]]],
        validation_batches: Iterable[tuple[torch.Tensor, torch.Tensor]],
        max_epochs: int = 100, patience: int = 8, start_epoch: int = 0,
        best_loss: float = float("inf"), best_state: dict | None = None,
        patience_count: int = 0, history: list[dict] | None = None,
        scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None,
        epoch_callback: Callable[[dict], None] | None = None) -> dict:
    """Fit using pre-keyed CPU batches, checkpoint each epoch, restore strict best."""
    if max_epochs < 1 or patience < 1 or start_epoch < 0:
        raise ValueError("epoch and patience settings must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    criterion = nn.BCEWithLogitsLoss(reduction="mean")
    scheduler = scheduler or torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, threshold=1e-4,
        threshold_mode="rel", cooldown=0, min_lr=0.0,
    )
    val_batches = _materialize(validation_batches)
    rows = list(history or [])
    best_state = copy.deepcopy(best_state) if best_state is not None else None
    epochs_this_call = 0
    for epoch in range(start_epoch, max_epochs):
        model.train()
        total_loss = 0.0
        total_rows = 0
        for features, labels in train_batches_for_epoch(epoch):
            features = features.to(device=device, dtype=torch.float32)
            labels = labels.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch + 1}")
            loss.backward()
            optimizer.step()
            count = int(labels.numel())
            total_loss += loss.item() * count
            total_rows += count
        if total_rows == 0:
            raise ValueError("epoch yielded no weighted training draws")
        train_loss = total_loss / total_rows
        monitor, pos_loss, neg_loss, logits, labels = evaluate(model, val_batches, criterion, device)
        if not np.isfinite([train_loss, monitor, pos_loss, neg_loss]).all():
            raise FloatingPointError(f"non-finite metric at epoch {epoch + 1}")
        lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step(monitor)
        improved = monitor < best_loss
        if improved:
            best_loss = monitor
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
        record = {
            "epoch": epoch + 1, "train_loss": train_loss, "L_bal": monitor,
            "positive_bce": pos_loss, "negative_bce": neg_loss,
            "learning_rate": lr, "strict_improvement": bool(improved),
        }
        rows.append(record)
        checkpoint = make_checkpoint(
            model=model, optimizer=optimizer, scheduler=scheduler, epoch=epoch + 1,
            best_loss=best_loss, best_state=best_state, patience_count=patience_count,
            history=rows,
        )
        if epoch_callback is not None:
            epoch_callback(checkpoint)
        epochs_this_call += 1
        if patience_count >= patience:
            break
    if best_state is None:
        raise RuntimeError("training produced no best checkpoint")
    model.load_state_dict(best_state, strict=True)
    return {
        "model": model, "best_loss": best_loss, "best_state": best_state,
        "best_epoch": next(item["epoch"] for item in rows if item["L_bal"] == best_loss),
        "epochs_run": start_epoch + epochs_this_call, "patience_count": patience_count,
        "history": rows,
    }
