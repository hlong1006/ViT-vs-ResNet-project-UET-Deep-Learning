"""Notebook entry points for controlled DeiT/Swin data-scaling experiments."""
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.data_utils import get_data_loaders, get_dataset_config
from src.models.deit import SmallDeiT
from src.models.resnet import build_cifar_resnet18_10m
from src.models.swin import build_small_swin
from src.models.vit_locality import LocalityViT, VARIANTS
from src.vit_trainer import build_warmup_cosine_scheduler, evaluate


def build_model(model_name, dataset):
    cfg = get_dataset_config(dataset)
    if model_name in VARIANTS:
        return LocalityViT(variant=model_name, img_size=cfg["img_size"],
                           patch_size=cfg["img_size"] // 8,
                           num_classes=cfg["num_classes"])
    if model_name == "deit":
        return SmallDeiT(img_size=cfg["img_size"],
                         patch_size=cfg["img_size"] // 8,
                         num_classes=cfg["num_classes"])
    if model_name == "swin":
        return build_small_swin(cfg["img_size"], cfg["num_classes"])
    raise ValueError(f"Unknown model_name: {model_name}")


def load_teacher(path, dataset, ratio, device):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing ResNet teacher: {path}. Copy your trained checkpoint here.")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = get_dataset_config(dataset)
    for key, expected in (("dataset", dataset), ("ratio", ratio),
                          ("num_classes", cfg["num_classes"])):
        if key in ckpt and ckpt[key] != expected:
            raise ValueError(f"Teacher {key}={ckpt[key]!r}; expected {expected!r}")
        if key not in ckpt:
            print(f"Teacher has no {key} metadata; verify its training provenance manually.")
    teacher = build_cifar_resnet18_10m(
        num_classes=cfg["num_classes"], base_width=ckpt.get("base_width", 60)
    )
    teacher.load_state_dict(ckpt["model_state_dict"], strict=True)
    teacher.to(device).eval().requires_grad_(False)
    return teacher


def parameter_groups(model, weight_decay):
    decay, no_decay = [], []
    skip = ("bias", "norm", "pos_embed", "cls_token", "dist_token",
            "relative_position_bias_table")
    for name, param in model.named_parameters():
        if param.requires_grad:
            target = no_decay if param.ndim <= 1 or any(k in name for k in skip) else decay
            target.append(param)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def training_loss(model, images, targets, teacher=None, alpha=0.5, return_logits=False):
    output = model(images)
    if teacher is None:
        loss = F.cross_entropy(output, targets)
        losses = (loss, loss.detach(), loss.detach().new_zeros(()))
        return (*losses, output.detach()) if return_logits else losses
    cls, dist = output
    with torch.no_grad():
        teacher_targets = teacher(images).argmax(dim=1)
    cls_loss = F.cross_entropy(cls, targets)
    dist_loss = F.cross_entropy(dist, teacher_targets)
    losses = ((1 - alpha) * cls_loss + alpha * dist_loss, cls_loss, dist_loss)
    return (*losses, ((cls + dist) / 2).detach()) if return_logits else losses


def run_experiment(model_name, dataset, ratio, *, epochs=200, warmup_epochs=15,
                   batch_size=128, lr=1e-3, weight_decay=0.05, alpha=0.5,
                   seed=42, num_workers=0, data_dir="data",
                   teacher_dir="outputs/checkpoints", teacher_path=None,
                   output_dir="outputs/extensions", aug_type="basic",
                   use_amp=True, smoke=False, overwrite=False):
    """Train one run; select on validation and evaluate test only after full training.

    smoke=True: two epochs, at most two train/validation batches, no test score.
    Existing runs are protected unless overwrite=True is explicitly supplied.
    """
    if ratio not in (10, 50, 100) or epochs < 1 or batch_size < 1:
        raise ValueError("Use ratio 10/50/100, positive epochs and batch_size")
    if not 0 <= alpha <= 1 or not 0 <= warmup_epochs <= epochs:
        raise ValueError("alpha must be in [0,1]; warmup_epochs must be in [0,epochs]")
    get_dataset_config(dataset)
    if model_name not in ("deit", "swin", *VARIANTS):
        raise ValueError(f"Unknown model_name: {model_name}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(output_dir) / model_name / dataset / f"ratio{ratio}_seed{seed}{'_smoke' if smoke else ''}"
    if run_dir.exists() and any(run_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Run already exists: {run_dir}. Use another output_dir/seed or overwrite=True.")
    teacher = None
    if model_name == "deit":
        teacher_path = str(teacher_path or Path(teacher_dir) / f"resnet_{dataset}_{ratio}_best.pth")
        teacher = load_teacher(teacher_path, dataset, ratio, device)
    if dataset == "tinyimagenet":
        tiny = Path(data_dir) / "tiny-imagenet-200"
        if not (tiny / "train").is_dir() or not (tiny / "val").is_dir():
            raise FileNotFoundError(f"Extract Tiny-ImageNet under {tiny} (train/ and val/ required).")
    train_loader, val_loader, test_loader = get_data_loaders(
        dataset=dataset, ratio=ratio, batch_size=batch_size, aug_type=aug_type,
        data_dir=str(data_dir), num_workers=num_workers, seed=seed,
    )
    if smoke:
        from itertools import islice
        train_loader = list(islice(train_loader, 2))
        val_loader = list(islice(val_loader, 2))
        epochs, warmup_epochs = 2, 1
    model = build_model(model_name, dataset).to(device)
    params = sum(p.numel() for p in model.parameters())
    run_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale result only for the explicitly requested overwrite case.
    result_path = run_dir / "result.json"
    if overwrite and result_path.exists():
        result_path.unlink()
    config = dict(model=model_name, dataset=dataset, ratio=ratio, seed=seed,
                  epochs=epochs, warmup_epochs=warmup_epochs, batch_size=batch_size,
                  lr=lr, weight_decay=weight_decay, alpha=alpha if teacher else None,
                  teacher_path=teacher_path, aug_type=aug_type, params=params,
                  data_dir=str(data_dir), smoke=smoke, device=str(device),
                  torch_version=str(torch.__version__))
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    optimizer = torch.optim.AdamW(parameter_groups(model, weight_decay), lr=lr)
    scheduler = build_warmup_cosine_scheduler(optimizer, epochs, warmup_epochs)
    amp = use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best = -1.0
    fields = ["epoch", "train_loss", "train_acc", "val_loss",
              "val_top1", "val_top5", "lr", "time_sec"]
    if teacher is not None:
        fields += ["cls_loss", "dist_loss"]
    print(f"{model_name} | {dataset} | {ratio}% | {params:,} params | {device}", flush=True)
    start = time.perf_counter()
    with (run_dir / "log.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            if teacher is not None:
                teacher.eval()
            totals = np.zeros(3)
            samples = 0
            train_correct = 0
            current_lr = optimizer.param_groups[0]["lr"]
            for images, targets in train_loader:
                images, targets = images.to(device), targets.to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=amp):
                    loss, cls_loss, dist_loss, logits = training_loss(
                        model, images, targets, teacher, alpha, return_logits=True
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                size = targets.size(0)
                totals += np.array([loss.item(), cls_loss.item(), dist_loss.item()]) * size
                samples += size
                train_correct += (logits.argmax(dim=1) == targets).sum().item()
            scheduler.step()
            val_loss, top1, top5 = evaluate(model, val_loader, device)
            row = dict(epoch=epoch, train_loss=round(totals[0] / samples, 4),
                       train_acc=round(100.0 * train_correct / samples, 2),
                       val_loss=round(val_loss, 4), val_top1=round(top1, 2),
                       val_top5=round(top5, 2), lr=current_lr,
                       time_sec=round(time.perf_counter() - t0, 2))
            if teacher is not None:
                row.update(cls_loss=round(totals[1] / samples, 4),
                           dist_loss=round(totals[2] / samples, 4))
            writer.writerow(row)
            stream.flush()
            if top1 > best:
                best = top1
                torch.save(dict(model_state_dict=model.state_dict(), epoch=epoch,
                                val_top1=top1, val_top5=top5, **config), run_dir / "best.pth")
            print(
                f"Epoch {epoch:03d}/{epochs} | Train Loss: {row['train_loss']:.4f} "
                f"Acc: {row['train_acc']:.2f}% | Val Loss: {val_loss:.4f} | "
                f"Val Top-1: {top1:.2f}% | Val Top-5: {top5:.2f}% | "
                f"Best: {best:.2f}% | LR: {current_lr:.6g} | {row['time_sec']:.1f}s",
                flush=True,
            )
    result = dict(config, train_time_sec=time.perf_counter() - start)
    ckpt = torch.load(run_dir / "best.pth", map_location=device, weights_only=True)
    result.update(best_epoch=ckpt["epoch"], val_top1=ckpt["val_top1"],
                  best_val_top1=ckpt["val_top1"], val_top5=ckpt["val_top5"])
    if not smoke:
        model.load_state_dict(ckpt["model_state_dict"])
        test_loss, top1, top5 = evaluate(model, test_loader, device)
        result.update(test_loss=test_loss, test_top1=top1, test_top5=top5)
        ckpt.update(test_loss=test_loss, test_top1=top1, test_top5=top5)
        torch.save(ckpt, run_dir / "best.pth")
        print(
            f"Finished {model_name.upper()} | {dataset.upper()} ({ratio}%) | "
            f"Best Epoch: {ckpt['epoch']} | Best Val Top-1: {ckpt['val_top1']:.2f}% | "
            f"FINAL TEST Top-1: {top1:.2f}% | Top-5: {top5:.2f}%",
            flush=True,
        )
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved: {run_dir}", flush=True)
    return result


def collect_results(output_dir="outputs/extensions"):
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in Path(output_dir).glob("*/*/*/result.json")]
    return pd.DataFrame([row for row in rows if not row.get("smoke")])
