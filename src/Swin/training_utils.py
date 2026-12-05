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


