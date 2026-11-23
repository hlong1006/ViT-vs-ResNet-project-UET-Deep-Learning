import csv
import math
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_param_groups(model: nn.Module, weight_decay: float = 0.05):
    """Không áp weight decay lên bias, LayerNorm, cls_token, dist_token, pos_embed."""
    decay, no_decay = [], []
    no_decay_keywords = ("bias", "norm", "pos_embed", "cls_token", "dist_token")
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
    """Linear Warmup trong warmup_epochs đầu, sau đó giảm theo Cosine Annealing."""
    def lr_lambda(epoch: int):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def apply_mixup_cutmix(
    x: torch.Tensor,
    y: torch.Tensor,
    num_classes: int = 100,
    mixup_alpha: float = 0.8,
    cutmix_alpha: float = 1.0,
    prob: float = 0.5,
    label_smoothing: float = 0.1,
):
    """Áp ngẫu nhiên Mixup hoặc CutMix và trả về (ảnh_trộn, nhãn_mềm)."""
    y_one_hot = F.one_hot(y, num_classes=num_classes).float()
    y_smooth = y_one_hot * (1.0 - label_smoothing) + label_smoothing / num_classes

    if np.random.rand() > prob:
        return x, y_smooth

    B, _, H, W = x.shape
    perm = torch.randperm(B, device=x.device)

    if np.random.rand() < 0.5:
        # Mixup
        lam = float(np.random.beta(mixup_alpha, mixup_alpha))
        x_mixed = lam * x + (1.0 - lam) * x[perm]
    else:
        # CutMix
        lam = float(np.random.beta(cutmix_alpha, cutmix_alpha))
        cut_ratio = math.sqrt(1.0 - lam)
        cut_w, cut_h = int(W * cut_ratio), int(H * cut_ratio)
        cx, cy = np.random.randint(W), np.random.randint(H)
        x1, x2 = np.clip(cx - cut_w // 2, 0, W), np.clip(cx + cut_w // 2, 0, W)
        y1, y2 = np.clip(cy - cut_h // 2, 0, H), np.clip(cy + cut_h // 2, 0, H)

        x_mixed = x.clone()
        x_mixed[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / float(W * H))

    y_mixed = lam * y_smooth + (1.0 - lam) * y_smooth[perm]
    return x_mixed, y_mixed


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: torch.device):
    """Đánh giá model trên val/test loader, trả về (loss, top1_acc, top5_acc)."""
    model.eval()
    total_loss, top1_correct, top5_correct, total = 0.0, 0, 0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = F.cross_entropy(logits, targets)

        total_loss += loss.item() * images.size(0)
        _, pred = logits.topk(5, dim=1, largest=True, sorted=True)
        correct = pred.eq(targets.view(-1, 1).expand_as(pred))
        top1_correct += correct[:, :1].sum().item()
        top5_correct += correct[:, :5].sum().item()
        total += images.size(0)

    return total_loss / total, 100.0 * top1_correct / total, 100.0 * top5_correct / total


def train_transformer(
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
    use_mixup_cutmix: bool = False,
    distill_criterion=None,
    num_classes: int = 100,
    grad_clip: float = 1.0,
    use_amp: bool = True,
):
    """Dùng chung cho cả ViT (distill_criterion=None) và DeiT."""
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
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_top1 = 0.0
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

            if use_mixup_cutmix:
                images, soft_targets = apply_mixup_cutmix(images, targets, num_classes=num_classes)
            else:
                soft_targets = targets

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=amp_device, enabled=amp_enabled):
                outputs = model(images)
                if distill_criterion is not None:
                    loss = distill_criterion(images, outputs, soft_targets)
                elif soft_targets.ndim == 2:
                    loss = -(soft_targets * F.log_softmax(outputs, dim=-1)).sum(dim=-1).mean()
                else:
                    loss = F.cross_entropy(outputs, soft_targets, label_smoothing=0.1)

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
    # Test nhanh scheduler và Mixup/CutMix
    dummy_model = nn.Linear(16, 100)
    opt = torch.optim.AdamW(make_param_groups(dummy_model), lr=1e-3)
    sched = build_warmup_cosine_scheduler(opt, total_epochs=200, warmup_epochs=15)

    lrs = []
    for _ in range(200):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()

    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 100, (8,))
    x_mix, y_mix = apply_mixup_cutmix(x, y, num_classes=100, prob=1.0)

    print(f"LR epoch 1  : {lrs[0]:.6f} | epoch 15 (peak): {lrs[14]:.6f} | epoch 200 (end): {lrs[-1]:.6f}")
    print(f"Mixup/CutMix: x={x_mix.shape}, y_soft={y_mix.shape}, row_sum={y_mix[0].sum().item():.4f}")