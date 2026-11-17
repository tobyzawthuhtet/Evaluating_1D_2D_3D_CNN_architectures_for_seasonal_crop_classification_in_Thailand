"""Training loop shared by all neural models.

Adam / AdamW (weight decay) + CrossEntropyLoss (on logits, optional class weights) + ReduceLROnPlateau, mixed precision on
CUDA, CPU fallback, deterministic seeds, validation-based early stopping on
``early_stopping_metric`` (default val macro-F1), best / last checkpoints and
resume. The TEST set is never touched here.

``max_batches_per_epoch`` / ``max_epochs`` let notebooks run a dry run.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..common.config import set_seed
from ..evaluation.metrics import classification_metrics


def make_loader(X: np.ndarray, y: np.ndarray, doy: np.ndarray | None, batch_size: int, shuffle: bool, seed: int):
    tensors = [torch.from_numpy(X)] + ([torch.from_numpy(doy)] if doy is not None else []) + [torch.from_numpy(y).long()]
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(*tensors), batch_size=batch_size, shuffle=shuffle, generator=g, drop_last=False)


def _forward(model, batch, device):
    *xs, y = [b.to(device, non_blocking=True) for b in batch]
    return model(*xs), y


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    probs, ys, loss_sum, n = [], [], 0.0, 0
    ce = nn.CrossEntropyLoss(reduction="sum")
    for batch in loader:
        logits, y = _forward(model, batch, device)
        loss_sum += float(ce(logits.float(), y))
        n += len(y)
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        ys.append(y.cpu().numpy())
    return np.concatenate(probs), np.concatenate(ys), loss_sum / max(n, 1)


def fit(model: nn.Module, train_loader, val_loader, class_names: list[str], tcfg: dict, run_dir: str | Path,
        seed: int, writer=None, mlflow_mod=None, max_batches_per_epoch: int | None = None,
        class_weights: np.ndarray | None = None, resume: bool = True, log=print,
        epoch_callback=None, callback_every: int = 10) -> dict:
    """``epoch_callback(epoch, model, val_probs, val_y, metrics)`` runs every ``callback_every``
    epochs (epoch numbers 1-based: 10, 20, ...) and at the epoch where training stops."""
    from .tracking import log_epoch

    set_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if tcfg.get("optimizer", "adam") == "adamw":
        opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 1e-4))
    else:
        opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.0))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5,
                                                       patience=max(1, tcfg["early_stopping_patience"] // 2))
    w = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
    ce = nn.CrossEntropyLoss(weight=w)
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    metric = tcfg.get("early_stopping_metric", "val_macro_f1")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    best_p, last_p = run_dir / "best.pt", run_dir / "last.pt"
    start_epoch, best, bad, history = 0, -np.inf, 0, []
    if resume and last_p.exists():
        ck = torch.load(last_p, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best, bad, history = ck["epoch"] + 1, ck["best"], ck["bad"], ck["history"]
        log(f"resumed from epoch {ck['epoch']}")
    t_start = time.time()
    for epoch in range(start_epoch, tcfg["max_epochs"]):
        t0 = time.time()
        model.train()
        tl, tn = 0.0, 0
        for b, batch in enumerate(train_loader):
            if max_batches_per_epoch and b >= max_batches_per_epoch:
                break
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits, y = _forward(model, batch, device)
                loss = ce(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += float(loss) * len(y)
            tn += len(y)
        probs, yv, vloss = predict(model, val_loader, device)
        m = classification_metrics(yv, probs.argmax(1), class_names)
        row = {"epoch": epoch, "train_loss": tl / max(tn, 1), "val_loss": vloss,
               "val_overall_accuracy": m["overall_accuracy"], "val_macro_f1": m["macro_f1"],
               "val_balanced_accuracy": m["balanced_accuracy"], "lr": opt.param_groups[0]["lr"],
               "epoch_seconds": time.time() - t0, "train_samples_seen": tn}
        history.append(row)
        if writer is not None and mlflow_mod is not None:
            log_epoch(writer, mlflow_mod, epoch, row, m["per_class"])
        score = row[metric] if row[metric] == row[metric] else -np.inf
        sched.step(score)
        if score > best:
            best, bad = score, 0
            torch.save({"model": model.state_dict(), "epoch": epoch, metric: score}, best_p)
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best": best, "bad": bad, "history": history}, last_p)
        log(f"epoch {epoch:3d} train_loss {row['train_loss']:.4f} val_loss {vloss:.4f} "
            f"val_OA {m['overall_accuracy']:.3f} val_macroF1 {m['macro_f1']:.3f} lr {row['lr']:.1e}")
        stopping = bad >= tcfg["early_stopping_patience"] or epoch == tcfg["max_epochs"] - 1
        if epoch_callback is not None and ((epoch + 1) % callback_every == 0 or stopping):
            try:
                epoch_callback(epoch + 1, model, probs, yv, m)
            except Exception as e:                       # a preview must never kill training
                log(f"epoch callback failed at epoch {epoch + 1}: {e!r}")
            model.train()
        if bad >= tcfg["early_stopping_patience"]:
            log(f"early stop at epoch {epoch} (no {metric} gain for {bad} epochs)")
            break
    summary = {"best_" + metric: float(best), "epochs_run": len(history), "train_seconds": time.time() - t_start,
               "best_checkpoint": str(best_p), "device": device.type, "amp": use_amp}
    (run_dir / "history.json").write_text(json.dumps(history, indent=1))
    return {"history": history, **summary}
