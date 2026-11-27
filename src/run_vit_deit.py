import argparse
import os
import random
import numpy as np
import torch


import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


from src.data_utils import get_cifar100_loaders
from src.models.vit import SmallViT, count_parameters
from src.models.deit import SmallDeiT
from src.distill_utils import DistillationLoss
from src.vit_trainer import train_transformer, evaluate




def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(description="Training runner ViT & DeiT trên CIFAR-100")
    parser.add_argument("--model", type=str, choices=["vit", "deit"], required=True)
    parser.add_argument("--ratio", type=int, choices=[10, 50, 100], required=True)
    parser.add_argument("--epochs", type=int, default=None, help="Mặc định: 200 (vit), 250 (deit)")
    parser.add_argument("--warmup_epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--teacher_ckpt", type=str, default=None, help="Đường dẫn ResNet teacher cho DeiT")
    parser.add_argument("--dummy", action="store_true", help="Chạy nhanh 2 epoch để tạo checkpoint nháp cho TV3")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.dummy:
        epochs = 2
        warmup_epochs = 1
        suffix = "dummy"
    else:
        epochs = args.epochs if args.epochs is not None else (200 if args.model == "vit" else 250)
        warmup_epochs = args.warmup_epochs
        suffix = "best"

    aug_type = "basic" if args.model == "vit" else "strong"
    use_mixup_cutmix = (args.model == "deit")

    train_loader, val_loader, test_loader = get_cifar100_loaders(
        ratio=args.ratio,
        batch_size=args.batch_size,
        aug_type=aug_type,
        num_workers=args.num_workers,
        seed=args.seed,
    )

    distill_criterion = None
    if args.model == "vit":
        model = SmallViT()
    else:
        from src.models.resnet import build_cifar_resnet18_10m

        teacher_path = args.teacher_ckpt or f"outputs/checkpoints/resnet_cifar100_{args.ratio}_best.pth"
        if not os.path.exists(teacher_path):
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint Teacher tại '{teacher_path}'. "
                f"Cần hoàn thành ResNet ở mốc {args.ratio}% trước khi train DeiT."
            )

        teacher = build_cifar_resnet18_10m(num_classes=100, base_width=60).to(device)
        ckpt = torch.load(teacher_path, map_location=device, weights_only=True)
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        teacher.load_state_dict(state_dict)
        teacher.eval()

        _, t_top1, t_top5 = evaluate(teacher, val_loader, device)
        print(f"[Teacher Check on Val] {teacher_path} -> Val Top-1: {t_top1:.2f}% | Top-5: {t_top5:.2f}%")

        model = SmallDeiT()
        distill_criterion = DistillationLoss(
            teacher_model=teacher,
            distillation_type="hard",
            alpha=0.5,
            label_smoothing=0.1,
        )

    save_ckpt = f"outputs/checkpoints/{args.model}_cifar100_{args.ratio}_{suffix}.pth"
    save_log = f"outputs/logs/{args.model}_cifar100_{args.ratio}_{suffix}_log.csv"

    print(
        f"\n>>> Start Training: {args.model.upper()} | CIFAR-100 ({args.ratio}%) | "
        f"Train: {len(train_loader.dataset)} | Val: {len(val_loader.dataset)} | Test: {len(test_loader.dataset)} | "
        f"Params: {count_parameters(model):,} | Epochs: {epochs} | Device: {device}\n"
    )

    # 1. Huấn luyện & chọn best.pth chỉ dựa trên val_loader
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
        num_classes=100,
    )

    # 2. Nạp lại best.pth và đánh giá 1 lần trên test_loader
    best_ckpt = torch.load(save_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_top1, test_top5 = evaluate(model, test_loader, device)

    # Lưu kèm điểm Test vào checkpoint 
    best_ckpt["test_loss"] = round(test_loss, 4)
    best_ckpt["test_top1"] = round(test_top1, 2)
    best_ckpt["test_top5"] = round(test_top5, 2)
    torch.save(best_ckpt, save_ckpt)

    print(
        f"\n>>> Finished {args.model.upper()} ({args.ratio}%) | Best Epoch: {best_ckpt['epoch']} | "
        f"Best Val Top-1: {best_val_top1:.2f}% | "
        f"FINAL TEST Top-1: {test_top1:.2f}% | Top-5: {test_top5:.2f}%"
    )


if __name__ == "__main__":
    main()