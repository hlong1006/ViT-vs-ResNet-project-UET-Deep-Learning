import argparse
import os
import random
import sys
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_utils import DATASET_CONFIGS, get_data_loaders, get_dataset_config
from src.ResNet.model import build_cifar_resnet18_10m, count_parameters
from src.ResNet.trainer import train_resnet
from src.ViT.trainer import evaluate

ALL_DATASETS = list(DATASET_CONFIGS.keys())  # ["cifar10", "cifar100", "tinyimagenet"]
ALL_RATIOS = [10, 50, 100]
DEFAULT_BATCH_SIZES = {"cifar10": 128, "cifar100": 128, "tinyimagenet": 64}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Training runner CIFAR-ResNet18 trên CIFAR-10, CIFAR-100, Tiny-ImageNet"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=ALL_DATASETS + ["all"],
        default="cifar100",
        help="Chọn 1 dataset hoặc 'all' để chạy cả 3 (cifar10, cifar100, tinyimagenet)",
    )
    parser.add_argument(
        "--ratio",
        type=str,
        choices=["10", "50", "100", "all"],
        default="all",
        help="Tỷ lệ dữ liệu train: 10, 50, 100 hoặc 'all'",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Mặc định: 128 cho CIFAR-10/100, 64 cho Tiny-ImageNet",
    )
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--base_width", type=int, default=60, help="60 -> ~9.87M params (khớp ViT)")
    parser.add_argument("--aug_type", type=str, choices=["basic", "strong"], default="basic")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Tiếp tục từ checkpoint last nếu có")
    parser.add_argument("--dummy", action="store_true", help="Chạy nhanh 2 epoch để kiểm thử")
    return parser.parse_args()


def run_single_experiment(dataset: str, ratio: int, args, device: torch.device) -> dict:
    seed_everything(args.seed)
    cfg = get_dataset_config(dataset)
    num_classes = cfg["num_classes"]

    epochs = 2 if args.dummy else args.epochs
    suffix = "dummy" if args.dummy else "best"
    batch_size = args.batch_size if args.batch_size is not None else DEFAULT_BATCH_SIZES.get(dataset, 128)

    train_loader, val_loader, test_loader = get_data_loaders(
        dataset=dataset,
        ratio=ratio,
        batch_size=batch_size,
        aug_type=args.aug_type,
        data_dir=args.data_dir,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = build_cifar_resnet18_10m(num_classes=num_classes, base_width=args.base_width)

    save_ckpt = f"outputs/checkpoints/resnet_{dataset}_{ratio}_{suffix}.pth"
    save_log = f"outputs/logs/resnet_{dataset}_{ratio}_{suffix}_log.csv"
    last_ckpt = f"outputs/checkpoints/resnet_{dataset}_{ratio}_last.pth" if args.resume else None

    print(
        f"\n[ResNet18 w={args.base_width}] {dataset} ({ratio}%) | "
        f"train={len(train_loader.dataset)} val={len(val_loader.dataset)} test={len(test_loader.dataset)} | "
        f"params={count_parameters(model):,} | epochs={epochs} | bs={batch_size} | device={device}\n"
    )

    best_val_top1 = train_resnet(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        save_ckpt_path=save_ckpt,
        save_log_path=save_log,
        device=device,
        epochs=epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        resume_last_path=last_ckpt,
    )

    best_ckpt = torch.load(save_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_top1, test_top5 = evaluate(model, test_loader, device)

    best_ckpt["dataset"] = dataset
    best_ckpt["ratio"] = ratio
    best_ckpt["num_classes"] = num_classes
    best_ckpt["base_width"] = args.base_width
    best_ckpt["test_loss"] = round(test_loss, 4)
    best_ckpt["test_top1"] = round(test_top1, 2)
    best_ckpt["test_top5"] = round(test_top5, 2)
    torch.save(best_ckpt, save_ckpt)

    print(
        f"Done {dataset} ({ratio}%) | best_epoch={best_ckpt['epoch']} | "
        f"val={best_val_top1:.2f}% | test_top1={test_top1:.2f}% | test_top5={test_top5:.2f}%"
    )

    return {
        "model": "resnet18",
        "dataset": dataset,
        "ratio": ratio,
        "params": count_parameters(model),
        "best_epoch": best_ckpt["epoch"],
        "best_val_top1": round(best_val_top1, 2),
        "test_top1": round(test_top1, 2),
        "test_top5": round(test_top5, 2),
    }


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    datasets_to_run = ALL_DATASETS if args.dataset == "all" else [args.dataset]
    ratios_to_run = ALL_RATIOS if args.ratio == "all" else [int(args.ratio)]

    summary_rows = []
    for ds in datasets_to_run:
        for r in ratios_to_run:
            row = run_single_experiment(ds, r, args, device)
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    print("\n--- ResNet-18 Summary ---")
    print(summary_df.to_string(index=False))

    if not args.dummy:
        os.makedirs("outputs/tables", exist_ok=True)
        summary_path = "outputs/tables/resnet_scaling_summary.csv"
        if os.path.exists(summary_path):
            old_df = pd.read_csv(summary_path)
            combined = pd.concat([old_df, summary_df], ignore_index=True)
            summary_df = combined.drop_duplicates(subset=["model", "dataset", "ratio"], keep="last")
        summary_df.to_csv(summary_path, index=False)
        print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
