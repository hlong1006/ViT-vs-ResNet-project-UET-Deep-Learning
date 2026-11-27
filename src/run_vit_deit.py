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
from src.models.deit import SmallDeiT
from src.distill_utils import DistillationLoss
from src.vit_trainer import train_transformer, evaluate


SUPPORTED_DATASETS = ["cifar10", "cifar100", "tinyimagenet"]


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_patch_size(dataset: str, img_size: int) -> int:
    if img_size == 32:
        return 4   
    elif img_size == 64:
        return 8   
    else:
        ps = img_size // 8
        assert img_size % ps == 0, f"Không thể tạo grid 8×8 từ img_size={img_size}"
        return ps


def parse_args():
    parser = argparse.ArgumentParser(
        description="Training runner ViT & DeiT trên CIFAR-10 / CIFAR-100 / Tiny-ImageNet"
    )
    parser.add_argument(
        "--model", type=str, choices=["vit", "deit"], required=True,
        help="Kiến trúc: 'vit' (SmallViT) hoặc 'deit' (SmallDeiT + distillation)"
    )
    parser.add_argument(
        "--dataset", type=str, choices=SUPPORTED_DATASETS, required=True,
        help="Dataset: cifar10, cifar100, hoặc tinyimagenet"
    )
    parser.add_argument(
        "--ratio", type=int, choices=[10, 50, 100], required=True,
        help="Mốc dữ liệu: 10%%, 50%%, hoặc 100%%"
    )
    parser.add_argument("--epochs", type=int, default=None,
                        help="Số epoch (mặc định: 200 cho vit, 250 cho deit)")
    parser.add_argument("--warmup_epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher_ckpt", type=str, default=None,
                        help="Đường dẫn ResNet teacher cho DeiT")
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
    patch_size = get_patch_size(args.dataset, img_size)

    # Epochs
    if args.dummy:
        epochs = 2
        warmup_epochs = 1
        suffix = "dummy"
    else:
        epochs = args.epochs if args.epochs is not None else (200 if args.model == "vit" else 250)
        warmup_epochs = args.warmup_epochs
        suffix = "best"

    # Data 
    aug_type = "basic" if args.model == "vit" else "strong"
    use_mixup_cutmix = (args.model == "deit")

    train_loader, val_loader, test_loader = get_data_loaders(
        dataset=args.dataset,
        ratio=args.ratio,
        batch_size=args.batch_size,
        aug_type=aug_type,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    # Model 
    distill_criterion = None

    if args.model == "vit":
        model = SmallViT(
            img_size=img_size,
            patch_size=patch_size,
            num_classes=num_classes,
        )
    else:  
        from src.models.resnet import build_cifar_resnet18_10m

        teacher_path = (
            args.teacher_ckpt
            or f"outputs/checkpoints/resnet_{args.dataset}_{args.ratio}_best.pth"
        )
        if not os.path.exists(teacher_path):
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint Teacher tại '{teacher_path}'.\n"
                f"Cần hoàn thành ResNet ({args.dataset}, {args.ratio}%) trước khi train DeiT."
            )

        teacher = build_cifar_resnet18_10m(
            num_classes=num_classes, base_width=60
        ).to(device)
        ckpt = torch.load(teacher_path, map_location=device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        teacher.load_state_dict(state_dict)
        teacher.eval()

        _, t_top1, t_top5 = evaluate(teacher, val_loader, device)
        print(
            f"[Teacher Check on Val] {teacher_path} -> "
            f"Val Top-1: {t_top1:.2f}% | Top-5: {t_top5:.2f}%"
        )

        model = SmallDeiT(
            img_size=img_size,
            patch_size=patch_size,
            num_classes=num_classes,
        )
        distill_criterion = DistillationLoss(
            teacher_model=teacher,
            distillation_type="hard",
            alpha=0.5,
            label_smoothing=0.1,
        )

    # Paths 
    save_ckpt = f"outputs/checkpoints/{args.model}_{args.dataset}_{args.ratio}_{suffix}.pth"
    save_log = f"outputs/logs/{args.model}_{args.dataset}_{args.ratio}_{suffix}_log.csv"

    print(
        f"\n>>> Start Training: {args.model.upper()} | "
        f"{args.dataset.upper()} ({args.ratio}%) | "
        f"img_size={img_size} | patch_size={patch_size} | "
        f"num_classes={num_classes}\n"
        f"    Train: {len(train_loader.dataset):,} | "
        f"Val: {len(val_loader.dataset):,} | "
        f"Test: {len(test_loader.dataset):,} | "
        f"Params: {count_parameters(model):,} | "
        f"Epochs: {epochs} | Device: {device}\n"
    )

    # Train & save best.pth dựa trên val_loader 
    best_val_top1 = train_transformer(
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
        use_mixup_cutmix=use_mixup_cutmix,
        distill_criterion=distill_criterion,
        num_classes=num_classes,
    )

    # Load best.pth → đánh giá 1 lần trên test_loader 
    best_ckpt = torch.load(save_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_top1, test_top5 = evaluate(model, test_loader, device)

    # Lưu kèm Test score vào checkpoint
    best_ckpt["test_loss"] = round(test_loss, 4)
    best_ckpt["test_top1"] = round(test_top1, 2)
    best_ckpt["test_top5"] = round(test_top5, 2)
    best_ckpt["dataset"] = args.dataset
    best_ckpt["ratio"] = args.ratio
    best_ckpt["img_size"] = img_size
    best_ckpt["patch_size"] = patch_size
    best_ckpt["num_classes"] = num_classes
    torch.save(best_ckpt, save_ckpt)

    print(
        f"\n>>> Finished {args.model.upper()} | {args.dataset.upper()} ({args.ratio}%) | "
        f"Best Epoch: {best_ckpt['epoch']} | "
        f"Best Val Top-1: {best_val_top1:.2f}% | "
        f"FINAL TEST Top-1: {test_top1:.2f}% | Top-5: {test_top5:.2f}%"
    )


if __name__ == "__main__":
    main()