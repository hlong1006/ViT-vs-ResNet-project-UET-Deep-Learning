import csv
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.vit_trainer import evaluate


def train_resnet(
    model: nn.Module,
    train_loader,
    val_loader,
    save_ckpt_path: str,
    save_log_path: str,
    device: torch.device,
    epochs: int = 60,
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 5e-4,
    label_smoothing: float = 0.1,
    eta_min: float = 1e-5,
    use_amp: bool = True,
    resume_last_path: str = None,
):
    """
    Huấn luyện CIFAR-ResNet18 theo chuẩn chung của nhóm:
    - Chọn best.pth dựa trên val_loader (tuyệt đối không dùng test_loader khi train).
    - Lưu checkpoint tương thích với run_vit_deit.py ('model_state_dict').
    - Ghi log CSV theo từng epoch vào outputs/logs/.
    """
    for path in (save_ckpt_path, save_log_path, resume_last_path):
        if path:
            d = os.path.dirname(path)
            if d:
                os.makedirs(d, exist_ok=True)

    model.to(device)
    amp_enabled = use_amp and (device.type == "cuda")
    amp_device = "cuda" if amp_enabled else "cpu"

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=eta_min
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    best_top1 = 0.0
    start_epoch = 1
    fieldnames = [
        "epoch", "train_loss", "train_acc",
        "val_loss", "val_top1", "val_top5", "lr", "time_sec"
    ]

    if resume_last_path and os.path.exists(resume_last_path):
        ckpt = torch.load(resume_last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        best_top1 = ckpt["best_top1"]
        start_epoch = ckpt["epoch"] + 1
        print(f"[Resume] Tiếp tục từ epoch {start_epoch} (Best Val Top-1: {best_top1:.2f}%)")
    else:
        with open(save_log_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        running_loss, train_correct, total = 0.0, 0, 0

        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=amp_device, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * images.size(0)
            train_correct += (logits.argmax(dim=1) == targets).sum().item()
            total += images.size(0)

        scheduler.step()
        train_loss = running_loss / total
        train_acc = 100.0 * train_correct / total
        val_loss, val_top1, val_top5 = evaluate(model, val_loader, device)
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        with open(save_log_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writerow({
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 2),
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

        if resume_last_path:
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_top1": best_top1,
            }, resume_last_path)

        if epoch % 10 == 0 or epoch == 1 or epoch == epochs:
            print(
                f"Epoch {epoch:03d}/{epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                f"Val Top-1: {val_top1:.2f}% | Val Top-5: {val_top5:.2f}% | "
                f"Best: {best_top1:.2f}% | {elapsed:.1f}s"
            )

    return best_top1
