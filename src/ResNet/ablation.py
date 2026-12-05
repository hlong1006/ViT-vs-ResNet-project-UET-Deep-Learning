import argparse
import os
import random
import sys
import time
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_utils import get_data_loaders, get_dataset_config
from src.ResNet.model import build_cifar_resnet18_10m, count_parameters
from src.ResNet.trainer import train_resnet
from src.ViT.trainer import evaluate


# Các biến thể Ablation (Baseline: stem='cifar', base_width=60, layers=(2,2,2,2))
ABLATION_EXPERIMENTS = {
    "stem": [
        {
            "name": "stem_imagenet",
            "group": "Convolutional Stem",
            "desc": "ImageNet Stem (Conv 7x7 s=2 + MaxPool 3x3 s=2)",
            "base_width": 60,
            "layers": (2, 2, 2, 2),
            "stem_type": "imagenet",
        },
        {
            "name": "stem_patchify",
            "group": "Convolutional Stem",
            "desc": "Patchify Stem kiểu ViT (Conv 4x4 s=4, không chồng lấn)",
            "base_width": 60,
            "layers": (2, 2, 2, 2),
            "stem_type": "patchify",
        },
    ],
    "depth_width": [
        {
            "name": "width_32_d18",
            "group": "Model Width",
            "desc": "Hẹp hơn (ResNet-18, W=32)",
            "base_width": 32,
            "layers": (2, 2, 2, 2),
            "stem_type": "cifar",
        },
        {
            "name": "width_96_d18",
            "group": "Model Width",
            "desc": "Rộng hơn (ResNet-18, W=96)",
            "base_width": 96,
            "layers": (2, 2, 2, 2),
            "stem_type": "cifar",
        },
        {
            "name": "depth_10_w60",
            "group": "Model Depth",
            "desc": "Nông hơn (ResNet-10, layers=1-1-1-1, W=60)",
            "base_width": 60,
            "layers": (1, 1, 1, 1),
            "stem_type": "cifar",
        },
        {
            "name": "depth_34_w44",
            "group": "Model Depth",
            "desc": "Sâu hơn cùng ~10M params (ResNet-34, layers=3-4-6-3, W=44)",
            "base_width": 44,
            "layers": (3, 4, 6, 3),
            "stem_type": "cifar",
        },
    ],
}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Ablation Study cho ResNet: Convolutional Stem & Model Depth/Width"
    )
    parser.add_argument(
        "--exp",
        type=str,
        choices=["stem", "depth_width", "all"],
        default="all",
        help="Chọn nhóm ablation: 'stem', 'depth_width' hoặc 'all'",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["cifar10", "cifar100", "tinyimagenet"],
        default="cifar100",
    )
    parser.add_argument("--ratio", type=int, choices=[10, 50, 100], default=100)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dummy", action="store_true", help="Chạy nhanh 2 epoch để test")
    return parser.parse_args()


def load_baseline_row(dataset: str, ratio: int, device: torch.device):
    """Đọc kết quả baseline ResNet-18 (W=60, stem='cifar') đã train sẵn nếu có."""
    ckpt_path = f"outputs/checkpoints/resnet_{dataset}_{ratio}_best.pth"
    if not os.path.exists(ckpt_path):
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg = get_dataset_config(dataset)
    m = build_cifar_resnet18_10m(num_classes=cfg["num_classes"], base_width=60)
    return {
        "group": "Baseline",
        "name": "baseline_cifar_w60_d18",
        "desc": "CIFAR Stem (3x3 s=1), ResNet-18, W=60",
        "dataset": dataset,
        "ratio": ratio,
        "stem_type": "cifar",
        "base_width": 60,
        "layers": "2-2-2-2",
        "params": count_parameters(m),
        "best_epoch": ckpt.get("epoch", -1),
        "best_val_top1": round(float(ckpt.get("val_top1", 0.0)), 2),
        "test_top1": round(float(ckpt.get("test_top1", 0.0)), 2),
        "test_top5": round(float(ckpt.get("test_top5", 0.0)), 2),
        "train_min": None,
    }


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_dataset_config(args.dataset)
    num_classes = cfg["num_classes"]

    epochs = 2 if args.dummy else args.epochs
    suffix = "dummy" if args.dummy else "best"

    exp_list = []
    if args.exp in ("stem", "all"):
        exp_list.extend(ABLATION_EXPERIMENTS["stem"])
    if args.exp in ("depth_width", "all"):
        exp_list.extend(ABLATION_EXPERIMENTS["depth_width"])

    rows = []
    base_row = load_baseline_row(args.dataset, args.ratio, device)
    if base_row is not None:
        rows.append(base_row)
        print(
            f"[Baseline có sẵn] {base_row['name']} | "
            f"Val Top-1: {base_row['best_val_top1']:.2f}% | "
            f"Test Top-1: {base_row['test_top1']:.2f}%"
        )

    for exp in exp_list:
        seed_everything(args.seed)
        train_loader, val_loader, test_loader = get_data_loaders(
            dataset=args.dataset,
            ratio=args.ratio,
            batch_size=args.batch_size,
            aug_type="basic",
            data_dir=args.data_dir,
            num_workers=args.num_workers,
            seed=args.seed,
        )

        model = build_cifar_resnet18_10m(
            num_classes=num_classes,
            base_width=exp["base_width"],
            layers=exp["layers"],
            stem_type=exp["stem_type"],
        )
        n_params = count_parameters(model)

        save_ckpt = f"outputs/checkpoints/ablation_{exp['name']}_{args.dataset}_{args.ratio}_{suffix}.pth"
        save_log = f"outputs/logs/ablation_{exp['name']}_{args.dataset}_{args.ratio}_{suffix}_log.csv"
        last_ckpt = (
            f"outputs/checkpoints/ablation_{exp['name']}_{args.dataset}_{args.ratio}_last.pth"
            if args.resume
            else None
        )

        print(
            f"\n>>> Ablation [{exp['group']}]: {exp['name']} ({exp['desc']}) | "
            f"{args.dataset.upper()} ({args.ratio}%) | Params: {n_params:,} ({n_params/1e6:.2f}M) | "
            f"Epochs: {epochs} | Device: {device}\n"
        )

        t_start = time.time()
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
        train_min = round((time.time() - t_start) / 60.0, 2)

        best_ckpt = torch.load(save_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(best_ckpt["model_state_dict"])
        test_loss, test_top1, test_top5 = evaluate(model, test_loader, device)

        best_ckpt["ablation_name"] = exp["name"]
        best_ckpt["test_loss"] = round(test_loss, 4)
        best_ckpt["test_top1"] = round(test_top1, 2)
        best_ckpt["test_top5"] = round(test_top5, 2)
        torch.save(best_ckpt, save_ckpt)

        print(
            f">>> Done {exp['name']} | Best Epoch: {best_ckpt['epoch']} | "
            f"Val Top-1: {best_val_top1:.2f}% | FINAL TEST Top-1: {test_top1:.2f}% | "
            f"Top-5: {test_top5:.2f}% | Time: {train_min} min"
        )

        rows.append({
            "group": exp["group"],
            "name": exp["name"],
            "desc": exp["desc"],
            "dataset": args.dataset,
            "ratio": args.ratio,
            "stem_type": exp["stem_type"],
            "base_width": exp["base_width"],
            "layers": "-".join(map(str, exp["layers"])),
            "params": n_params,
            "best_epoch": best_ckpt["epoch"],
            "best_val_top1": round(best_val_top1, 2),
            "test_top1": round(test_top1, 2),
            "test_top5": round(test_top5, 2),
            "train_min": train_min,
        })

    df = pd.DataFrame(rows)
    print("\n=== TỔNG KẾT ABLATION RESNET ===")
    print(df[["group", "name", "params", "best_val_top1", "test_top1", "test_top5", "train_min"]].to_string(index=False))

    if not args.dummy:
        os.makedirs("outputs/tables", exist_ok=True)
        out_csv = f"outputs/tables/resnet_ablation_{args.dataset}_{args.ratio}.csv"
        if os.path.exists(out_csv):
            old_df = pd.read_csv(out_csv)
            df = pd.concat([old_df, df], ignore_index=True)
            df = df.drop_duplicates(subset=["name", "dataset", "ratio"], keep="last")
        df.to_csv(out_csv, index=False)
        print(f"\nĐã lưu bảng ablation tại: {out_csv}")


if __name__ == "__main__":
    main()
