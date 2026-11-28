import csv
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_param_groups(model: nn.Module, weight_decay: float = 0.05):
    decay, no_decay = [], []
    no_decay_keywords = ("bias", "norm", "pos_embed", "cls_token")
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or any(k in name for k in no_decay_keywords):
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def build_warmup_cosine_scheduler(
    optimizer,
    total_epochs: int,
    warmup_epochs: int,
    min_lr_ratio: float = 0.01,
):
    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device):
    model.eval()
    total_loss, top1_correct, top5_correct, total = 0.0, 0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = F.cross_entropy(logits, targets)

        total_loss += loss.item() * images.size(0)
        max_k = min(5, logits.size(1))
        _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
        correct = pred.eq(targets.view(-1, 1).expand_as(pred))
        top1_correct += correct[:, :1].sum().item()
        top5_correct += correct[:, :max_k].sum().item()
        total += images.size(0)

    return total_loss / total, 100.0 * top1_correct / total, 100.0 * top5_correct / total


def train_vit(
    model: nn.Module,
    train_loader,
    val_loader,
    save_ckpt_path: str,
    save_log_path: str,
    device: torch.device,
    epochs: int = 200,
    warmup_epochs: int = 15,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    label_smoothing: float = 0.0,
    grad_clip: float = 1.0,
    use_amp: bool = True,
):
    ckpt_dir = os.path.dirname(save_ckpt_path)
    log_dir = os.path.dirname(save_log_path)
    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    model.to(device)
    amp_enabled = use_amp and (device.type == "cuda")
    amp_device = "cuda" if amp_enabled else "cpu"

    optimizer = torch.optim.AdamW(make_param_groups(model, weight_decay), lr=lr)
    scheduler = build_warmup_cosine_scheduler(optimizer, epochs, warmup_epochs)
    scaler = torch.amp.GradScaler(amp_device, enabled=amp_enabled)

    best_top1 = -1.0
    fieldnames = ["epoch", "train_loss", "val_loss", "val_top1", "val_top5", "lr", "time_sec"]

    with open(save_log_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss, total = 0.0, 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=amp_device, enabled=amp_enabled):
                logits = model(images)
                loss = F.cross_entropy(logits, targets, label_smoothing=label_smoothing)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            total += images.size(0)

        scheduler.step()
        train_loss = running_loss / total
        val_loss, val_top1, val_top5 = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        with open(save_log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_top1": round(val_top1, 2),
                "val_top5": round(val_top5, 2),
                "lr": round(cur_lr, 6),
                "time_sec": round(elapsed, 2),
            })

        if val_top1 > best_top1:
            best_top1 = val_top1
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_top1": val_top1,
                "val_top5": val_top5,
            }, save_ckpt_path)

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs} | Train Loss: {train_loss:.4f} | "
                f"Val Top-1: {val_top1:.2f}% | Val Top-5: {val_top5:.2f}% | "
                f"Best: {best_top1:.2f}% | {elapsed:.1f}s"
            )

    return best_top1


if __name__ == "__main__":
    dummy_model = nn.Linear(16, 100)
    opt = torch.optim.AdamW(make_param_groups(dummy_model), lr=1e-3)
    sched = build_warmup_cosine_scheduler(opt, total_epochs=200, warmup_epochs=15)

    lrs = []
    for _ in range(200):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    print(
        f"LR epoch 1: {lrs[0]:.6f} | "
        f"epoch 15 (peak): {lrs[14]:.6f} | "
        f"epoch 200 (end): {lrs[-1]:.6f}"
    )