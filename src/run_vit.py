import argparse
import os
import random
import sys
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_utils import get_data_loaders, get_dataset_config
from src.models.vit import SmallViT, count_parameters
from src.vit_trainer import train_vit, evaluate


SUPPORTED_DATASETS = ["cifar10", "cifar100", "tinyimagenet"]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_patch_size(img_size: int) -> int:
    if img_size == 32:
        return 4
    elif img_size == 64:
        return 8
    else:
        ps = img_size // 8
        assert img_size % ps == 0, f"Không thể tạo grid 8x8 từ img_size={img_size}"
        return ps


def parse_args():
    parser = argparse.ArgumentParser(
        description="Training runner Vanilla ViT trên CIFAR-10 / CIFAR-100 / Tiny-ImageNet"
    )
    parser.add_argument(
        "--dataset", type=str, choices=SUPPORTED_DATASETS, required=True,
        help="Dataset: cifar10, cifar100, hoặc tinyimagenet"
    )
    parser.add_argument(
        "--ratio", type=int, choices=[10, 50, 100], required=True,
        help="Mốc dữ liệu: 10%%, 50%%, hoặc 100%%"
    )
    parser.add_argument("--epochs", type=int, default=200,
                        help="Số epoch huấn luyện (mặc định: 200)")
    parser.add_argument("--warmup_epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dummy", action="store_true",
                        help="Chạy nhanh 2 epoch để tạo checkpoint nháp")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Dataset config
    ds_cfg = get_dataset_config(args.dataset)
    img_size = ds_cfg["img_size"]
    num_classes = ds_cfg["num_classes"]
    patch_size = get_patch_size(img_size)

    # Epochs
    if args.dummy:
        epochs = 2
        warmup_epochs = 1
        suffix = "dummy"
    else:
        epochs = args.epochs
        warmup_epochs = args.warmup_epochs
        suffix = "best"

    # Data
    train_loader, val_loader, test_loader = get_data_loaders(
        dataset=args.dataset,
        ratio=args.ratio,
        batch_size=args.batch_size,
        aug_type="basic",
        num_workers=args.num_workers,
        seed=args.seed,
    )

    
    model = SmallViT(
        img_size=img_size,
        patch_size=patch_size,
        num_classes=num_classes,
    )

    # Paths
    save_ckpt = f"outputs/checkpoints/vit_{args.dataset}_{args.ratio}_{suffix}.pth"
    save_log = f"outputs/logs/vit_{args.dataset}_{args.ratio}_{suffix}_log.csv"

    print(
        f"\n>>> Start Training: VIT | "
        f"{args.dataset.upper()} ({args.ratio}%) | "
        f"img_size={img_size} | patch_size={patch_size} | "
        f"num_classes={num_classes}\n"
        f"    Train: {len(train_loader.dataset):,} | "
        f"Val: {len(val_loader.dataset):,} | "
        f"Test: {len(test_loader.dataset):,} | "
        f"Params: {count_parameters(model):,} | "
        f"Epochs: {epochs} | Device: {device}\n"
    )

    # Train & lưu checkpoint tốt nhất theo val_loader
    best_val_top1 = train_vit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        save_ckpt_path=save_ckpt,
        save_log_path=save_log,
        device=device,
        epochs=epochs,
        warmup_epochs=warmup_epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # Load best.pth -> đánh giá 1 lần trên test_loader
    best_ckpt = torch.load(save_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_top1, test_top5 = evaluate(model, test_loader, device)

    # Lưu kèm Test score và metadata kiến trúc vào checkpoint
    best_ckpt.update({
        "test_loss": round(test_loss, 4),
        "test_top1": round(test_top1, 2),
        "test_top5": round(test_top5, 2),
        "dataset": args.dataset,
        "ratio": args.ratio,
        "img_size": img_size,
        "patch_size": patch_size,
        "num_classes": num_classes,
        "embed_dim": model.embed_dim,
        "depth": len(model.blocks),
        "num_heads": model.blocks[0].attn.num_heads,
    })
    torch.save(best_ckpt, save_ckpt)

    print(
        f"\n>>> Finished VIT | {args.dataset.upper()} ({args.ratio}%) | "
        f"Best Epoch: {best_ckpt['epoch']} | "
        f"Best Val Top-1: {best_val_top1:.2f}% | "
        f"FINAL TEST Top-1: {test_top1:.2f}% | Top-5: {test_top5:.2f}%"
    )


if __name__ == "__main__":
    main()