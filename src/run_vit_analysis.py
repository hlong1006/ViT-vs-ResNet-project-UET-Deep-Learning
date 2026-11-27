import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data_utils import get_data_loaders, get_dataset_config, get_class_names
from src.models.vit import SmallViT
from src.models.deit import SmallDeiT
from src.vit_trainer import evaluate
from src.analysis_utils import (
    unnormalize_image,
    overlay_heatmap,
    compute_attention_rollout,
    compute_mean_attention_distance,
    extract_predictions,
)


SUPPORTED_DATASETS = ["cifar10", "cifar100", "tinyimagenet"]
RATIO_COLORS = {10: "#d62728", 50: "#ff7f0e", 100: "#1f77b4"}
DATASET_LABELS = {
    "cifar10": "CIFAR-10 (32x32, 10 lớp)",
    "cifar100": "CIFAR-100 (32x32, 100 lớp)",
    "tinyimagenet": "Tiny-ImageNet (64x64, 200 lớp)",
}


def get_patch_size(img_size: int) -> int:
    return 4 if img_size == 32 else img_size // 8


def find_log_path(model_name: str, dataset: str, ratio: int):
    candidates = [
        f"outputs/logs/{model_name}_{dataset}_{ratio}_best_log.csv",
        f"outputs/logs/{model_name}_{dataset}_{ratio}_log.csv",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def load_models_for_dataset(model_name: str, dataset: str, ratios=(10, 50, 100), device="cuda"):
    ds_cfg = get_dataset_config(dataset)
    img_size = ds_cfg["img_size"]
    num_classes = ds_cfg["num_classes"]
    patch_size = get_patch_size(img_size)
    model_cls = SmallViT if model_name == "vit" else SmallDeiT

    models, ckpts = {}, {}
    for r in ratios:
        ckpt_path = f"outputs/checkpoints/{model_name}_{dataset}_{r}_best.pth"
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")

        model = model_cls(
            img_size=img_size,
            patch_size=patch_size,
            num_classes=num_classes,
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        models[r] = model
        ckpts[r] = ckpt
        print(
            f"  Loaded {model_name.upper()} | {dataset:12s} | {r:3d}% | "
            f"Ep {ckpt['epoch']:03d} | Val T1: {ckpt['val_top1']:.2f}% | "
            f"Test T1: {ckpt.get('test_top1', 'N/A')}%"
        )
    return models, ckpts, ds_cfg, patch_size


def plot_learning_curves(model_name: str, dataset: str, ratios, out_path: str):
    """Hình 1: Learning Curves (Val Top-1, Val Top-5, Train/Val Loss) từ file CSV."""
    dfs = {}
    for r in ratios:
        log_path = find_log_path(model_name, dataset, r)
        if log_path is not None:
            dfs[r] = pd.read_csv(log_path)

    if not dfs:
        print(f"  [Skip] Không tìm thấy file log CSV cho {model_name}_{dataset}.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=220)

    ax = axes[0]
    for r, df in dfs.items():
        ax.plot(df["epoch"], df["val_top1"], lw=2, color=RATIO_COLORS[r],
                label=f"{r}% (best {df['val_top1'].max():.2f}%)")
    ax.set_title("Validation Top-1 Accuracy", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[1]
    for r, df in dfs.items():
        ax.plot(df["epoch"], df["val_top5"], lw=2, color=RATIO_COLORS[r],
                label=f"{r}% (max {df['val_top5'].max():.2f}%)")
    ax.set_title("Validation Top-5 Accuracy", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    ax = axes[2]
    for r, df in dfs.items():
        ax.plot(df["epoch"], df["val_loss"], lw=2, linestyle="-", color=RATIO_COLORS[r],
                label=f"Val {r}%")
        ax.plot(df["epoch"], df["train_loss"], lw=1.4, linestyle="--", alpha=0.65,
                color=RATIO_COLORS[r], label=f"Train {r}%")
    ax.set_title("Train Loss vs. Val Loss (Overfit)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8)

    plt.suptitle(
        f"Learning Curves: {model_name.upper()} trên {DATASET_LABELS[dataset]}",
        fontsize=12.5, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


@torch.no_grad()
def select_case_study_samples(models, test_loader, device, num_samples: int = 6):
    """
    Chọn ảnh thuộc các lớp khác nhau từ tập Test:
    - Ưu tiên 1: 100% đoán ĐÚNG (conf >= 0.65) và 10% đoán SAI.
    - Ưu tiên 2: 100% đoán ĐÚNG và 10% đoán SAI (mọi độ tự tin).
    - Ưu tiên 3: 100% đoán ĐÚNG (dự phòng khi 10% cũng đã rất tốt).
    - Ưu tiên 4: Bất kỳ mẫu nào (dự phòng cho model chưa hội tụ).
    """
    tier1, tier2, tier3, tier4 = [], [], [], []
    used1, used2, used3, used4 = set(), set(), set(), set()

    for images, labels in test_loader:
        images_dev = images.to(device)
        _, _, pred10, _ = extract_predictions(models[10], images_dev)
        _, p100, pred100, _ = extract_predictions(models[100], images_dev)

        for i in range(images.size(0)):
            lbl = labels[i].item()
            ok100 = (pred100[i].item() == lbl)
            ok10 = (pred10[i].item() == lbl)
            conf100 = p100[i, lbl].item()

            if ok100 and (not ok10) and conf100 >= 0.65 and lbl not in used1:
                tier1.append((images[i].cpu(), lbl))
                used1.add(lbl)
            elif ok100 and (not ok10) and lbl not in used2:
                tier2.append((images[i].cpu(), lbl))
                used2.add(lbl)
            elif ok100 and lbl not in used3:
                tier3.append((images[i].cpu(), lbl))
                used3.add(lbl)
            elif lbl not in used4:
                tier4.append((images[i].cpu(), lbl))
                used4.add(lbl)

        if len(tier1) >= num_samples:
            break

    chosen, used = [], set()
    for pool in (tier1, tier2, tier3, tier4):
        for img, lbl in pool:
            if lbl not in used:
                chosen.append((img, lbl))
                used.add(lbl)
                if len(chosen) >= num_samples:
                    break
        if len(chosen) >= num_samples:
            break

    imgs = torch.stack([x[0] for x in chosen])
    lbls = torch.tensor([x[1] for x in chosen])
    return imgs, lbls


def plot_rollout_comparison(
    model_name, dataset, models, imgs, labels, class_names, mean, std,
    num_prefix_tokens, device, out_path
):
    """Hình 2: So sánh Attention Rollout ở 10% -> 50% -> 100%."""
    imgs_dev = imgs.to(device)
    ratios = [10, 50, 100]
    results = {}

    for r in ratios:
        _, probs, preds, attns = extract_predictions(models[r], imgs_dev)
        rollouts = compute_attention_rollout(attns, num_prefix_tokens=num_prefix_tokens, head_fusion="mean")
        results[r] = (probs.cpu().numpy(), preds.cpu().numpy(), rollouts)

    n = len(labels)
    fig, axes = plt.subplots(n, 4, figsize=(11.5, 2.75 * n), dpi=220, squeeze=False)
    col_titles = [
        "Ảnh gốc (Ground Truth)",
        f"{model_name.upper()} - 10%",
        f"{model_name.upper()} - 50%",
        f"{model_name.upper()} - 100%",
    ]

    for row in range(n):
        gt_idx = labels[row].item()
        gt_name = class_names[gt_idx]
        img_rgb = unnormalize_image(imgs[row], mean, std)

        ax0 = axes[row, 0]
        ax0.imshow(img_rgb, interpolation="nearest")
        ax0.set_title(
            f"{col_titles[0]}\nTrue: {gt_name}" if row == 0 else f"True: {gt_name}",
            fontsize=9.5, fontweight="bold"
        )
        ax0.axis("off")

        for col, r in enumerate(ratios, start=1):
            probs, preds, rollouts = results[r]
            pred_idx = preds[row]
            pred_name = class_names[pred_idx]
            conf = probs[row, pred_idx] * 100.0
            is_ok = (pred_idx == gt_idx)
            color = "#1b7837" if is_ok else "#c51b7d"
            tag = "[Đúng]" if is_ok else "[Sai]"

            blended = overlay_heatmap(img_rgb, rollouts[row], alpha=0.48, target_size=128)
            ax = axes[row, col]
            ax.imshow(blended)
            prefix = f"{col_titles[col]}\n" if row == 0 else ""
            ax.set_title(f"{prefix}{tag} {pred_name} ({conf:.1f}%)",
                         fontsize=9.0, color=color, fontweight="bold")
            ax.axis("off")

    plt.suptitle(
        f"Attention Rollout ({model_name.upper()} - {DATASET_LABELS[dataset]}): 10% -> 50% -> 100%",
        fontsize=12.5, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_softmax_distributions(
    model_name, dataset, models, imgs, labels, class_names, mean, std,
    device, out_path, num_show: int = 3
):
    """Hình 3: Nhãn dự đoán kèm phân phối xác suất Softmax Top-5 (10% vs 100%)."""
    k_show = min(num_show, len(labels))
    imgs_dev = imgs[:k_show].to(device)
    _, probs10, _, _ = extract_predictions(models[10], imgs_dev)
    _, probs100, _, _ = extract_predictions(models[100], imgs_dev)
    probs10 = probs10.cpu().numpy()
    probs100 = probs100.cpu().numpy()

    fig, axes = plt.subplots(
        k_show, 3, figsize=(13.2, 3.1 * k_show), dpi=220,
        gridspec_kw={"width_ratios": [1.0, 2.0, 2.0]}, squeeze=False
    )

    for row in range(k_show):
        gt_idx = labels[row].item()
        gt_name = class_names[gt_idx]
        img_rgb = unnormalize_image(imgs[row], mean, std)

        axes[row, 0].imshow(img_rgb, interpolation="nearest")
        axes[row, 0].set_title(f"Mẫu #{row+1}\nNhãn thật: {gt_name}", fontsize=9.8, fontweight="bold")
        axes[row, 0].axis("off")

        for col, (probs, label_tag) in enumerate(
            [(probs10[row], f"{model_name.upper()} - 10% Data"), (probs100[row], f"{model_name.upper()} - 100% Data")],
            start=1
        ):
            ax = axes[row, col]
            top5_idx = np.argsort(probs)[::-1][:5][::-1]
            top5_vals = probs[top5_idx] * 100.0
            top5_names = [class_names[i] for i in top5_idx]
            colors = ["#2ca02c" if i == gt_idx else "#4c78a8" for i in top5_idx]

            bars = ax.barh(top5_names, top5_vals, color=colors, height=0.62)
            ax.set_xlim(0, 112)
            ax.set_xlabel("Xác suất Softmax (%)" if row == k_show - 1 else "")
            ax.set_title(f"{label_tag} (Top-5 Probabilities)", fontsize=10, fontweight="bold")
            ax.grid(axis="x", alpha=0.3, linestyle="--")

            for bar, val in zip(bars, top5_vals):
                ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
                        va="center", fontsize=8.5, fontweight="bold")

    plt.suptitle(
        f"Phân phối xác suất dự đoán Top-5 ({DATASET_LABELS[dataset]} | xanh lá = nhãn thật)",
        fontsize=12, fontweight="bold", y=0.995
    )
    plt.tight_layout(rect=[0, 0, 1, 0.965])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_layer_and_head_maps(
    model_name, dataset, model_100, img_tensor, label_idx, class_names,
    mean, std, num_prefix_tokens, device, out_path
):
    """Hình 4: Tiến hóa Attention qua 6 tầng (Layer 1..6) và phân hóa 6 head ở Layer 6."""
    img_dev = img_tensor.unsqueeze(0).to(device)
    _, probs, preds, attn_list = extract_predictions(model_100, img_dev)
    img_rgb = unnormalize_image(img_tensor, mean, std)

    num_layers = len(attn_list)
    num_heads = attn_list[0].size(1)
    grid_size = int(np.sqrt(attn_list[0].size(-1) - num_prefix_tokens))
    cols = max(num_layers, num_heads) + 1

    fig, axes = plt.subplots(2, cols, figsize=(2.15 * cols, 5.4), dpi=220, squeeze=False)
    gt_name = class_names[label_idx]
    pred_name = class_names[preds[0].item()]
    conf = probs[0, preds[0].item()].item() * 100.0

    axes[0, 0].imshow(img_rgb, interpolation="nearest")
    axes[0, 0].set_title(f"Ảnh gốc\nTrue: {gt_name}\nPred: {pred_name} ({conf:.1f}%)",
                         fontsize=8.5, fontweight="bold")
    axes[0, 0].axis("off")

    for l in range(num_layers):
        cls_attn = attn_list[l][0, :, 0, num_prefix_tokens:].mean(dim=0).reshape(grid_size, grid_size).cpu().numpy()
        denom = cls_attn.max() - cls_attn.min()
        cls_attn = (cls_attn - cls_attn.min()) / denom if denom > 1e-8 else np.zeros_like(cls_attn)
        axes[0, l + 1].imshow(overlay_heatmap(img_rgb, cls_attn, alpha=0.5))
        axes[0, l + 1].set_title(f"Layer {l + 1}\n(Mean {num_heads} heads)", fontsize=9, fontweight="bold")
        axes[0, l + 1].axis("off")

    rollout = compute_attention_rollout(attn_list, num_prefix_tokens=num_prefix_tokens)[0]
    axes[1, 0].imshow(overlay_heatmap(img_rgb, rollout, alpha=0.5))
    axes[1, 0].set_title(f"Attention Rollout\n(Tổng hợp {num_layers} tầng)",
                         fontsize=9, fontweight="bold", color="#d62728")
    axes[1, 0].axis("off")

    last_attn = attn_list[-1][0, :, 0, num_prefix_tokens:]
    for h in range(num_heads):
        h_map = last_attn[h].reshape(grid_size, grid_size).cpu().numpy()
        denom = h_map.max() - h_map.min()
        h_map = (h_map - h_map.min()) / denom if denom > 1e-8 else np.zeros_like(h_map)
        axes[1, h + 1].imshow(overlay_heatmap(img_rgb, h_map, alpha=0.5))
        axes[1, h + 1].set_title(f"Layer {num_layers} - Head {h + 1}", fontsize=9)
        axes[1, h + 1].axis("off")

    plt.suptitle(
        f"Self-Attention bên trong {model_name.upper()}-100% ({DATASET_LABELS[dataset]})",
        fontsize=12, fontweight="bold", y=0.98
    )
    fig.subplots_adjust(top=0.83, bottom=0.03, left=0.02, right=0.98, hspace=0.28, wspace=0.14)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def plot_attention_distance(
    model_name, dataset, models, test_loader, img_size, patch_size,
    num_prefix_tokens, device, max_batches, out_path
):
    """Hình 5: Mean Attention Distance theo tầng & từng head (phân tích định lượng Inductive Bias)."""
    ratios = [10, 50, 100]
    dist_results = {}
    for r in ratios:
        dist_results[r] = compute_mean_attention_distance(
            models[r], test_loader, device,
            num_prefix_tokens=num_prefix_tokens,
            patch_size=patch_size,
            max_batches=max_batches,
        )

    num_layers, num_heads = dist_results[100].shape
    layers = np.arange(1, num_layers + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8), dpi=220)

    ax = axes[0]
    for r in ratios:
        d = dist_results[r]
        mean_d = d.mean(axis=1)
        std_d = d.std(axis=1)
        ax.plot(layers, mean_d, marker="o", lw=2.3, color=RATIO_COLORS[r], label=f"{model_name.upper()} - {r}% Data")
        ax.fill_between(layers, mean_d - std_d, mean_d + std_d, color=RATIO_COLORS[r], alpha=0.14)

    ax.axhline(patch_size, color="gray", linestyle=":", lw=1.2, label=f"Kích thước 1 patch ({patch_size} px)")
    ax.set_xticks(layers)
    ax.set_xlabel("Tầng Transformer Encoder (Layer)")
    ax.set_ylabel(f"Mean Attention Distance (pixel / ảnh {img_size}x{img_size})")
    ax.set_title("Khoảng cách chú ý trung bình theo Tầng", fontsize=11, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax2 = axes[1]
    for r, offset in [(10, -0.15), (50, 0.0), (100, 0.15)]:
        d = dist_results[r]
        for l_idx in range(num_layers):
            x_pts = np.full(num_heads, layers[l_idx] + offset)
            ax2.scatter(
                x_pts, d[l_idx], color=RATIO_COLORS[r], alpha=0.82, s=42,
                edgecolors="white", linewidth=0.5,
                label=f"{model_name.upper()}-{r}% ({num_heads} heads)" if l_idx == 0 else None
            )

    ax2.set_xticks(layers)
    ax2.set_xlabel("Tầng Transformer Encoder (Layer)")
    ax2.set_ylabel("Mean Attention Distance từng Head (pixel)")
    ax2.set_title("Phân hóa Head Cục bộ vs. Toàn cục", fontsize=11, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    plt.suptitle(
        f"Mean Attention Distance: {model_name.upper()} trên {DATASET_LABELS[dataset]}",
        fontsize=12, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")

    print(f"  [Mean Attention Distance - {dataset.upper()} (pixel, img={img_size}x{img_size})]")
    for l_idx in range(num_layers):
        row = " | ".join([
            f"{r:3d}%: {dist_results[r][l_idx].min():4.1f}/{dist_results[r][l_idx].mean():4.1f}/{dist_results[r][l_idx].max():4.1f}"
            for r in ratios
        ])
        print(f"    L{l_idx+1}: {row}")


def plot_cross_dataset_scaling(model_name: str, summary_rows: list, out_fig: str, out_csv: str):
    """Hình 6 + Bảng CSV: Tổng hợp Data Scaling trên tất cả các dataset đã chạy."""
    df = pd.DataFrame(summary_rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved summary table: {out_csv}")
    print(df.to_string(index=False))

    ds_colors = {"cifar10": "#2ca02c", "cifar100": "#1f77b4", "tinyimagenet": "#9467bd"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=220)

    for metric, title, ax in [
        ("test_top1", "Test Top-1 Accuracy (%)", axes[0]),
        ("test_top5", "Test Top-5 Accuracy (%)", axes[1]),
    ]:
        for ds in df["dataset"].unique():
            sub = df[df["dataset"] == ds].sort_values("ratio")
            ax.plot(
                sub["ratio"], sub[metric], marker="o", markersize=7.5, lw=2.4,
                color=ds_colors.get(ds, "#333333"), label=DATASET_LABELS.get(ds, ds)
            )
            for x_v, y_v in zip(sub["ratio"], sub[metric]):
                ax.annotate(f"{y_v:.1f}%", (x_v, y_v), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=8.5, fontweight="bold")
        ax.set_xticks([10, 50, 100])
        ax.set_xticklabels(["10%", "50%", "100%"])
        ax.set_ylim(0, 105)
        ax.set_xlabel("Tỷ lệ dữ liệu huấn luyện")
        ax.set_ylabel(title)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")

    plt.suptitle(
        f"Tổng hợp Data Scaling của {model_name.upper()} (~10M tham số) qua các Dataset",
        fontsize=12.5, fontweight="bold"
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_fig, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved cross-dataset chart: {out_fig}")


def parse_args():
    parser = argparse.ArgumentParser(description="Trực quan hóa Attention & Data Scaling cho ViT/DeiT")
    parser.add_argument("--model", type=str, choices=["vit", "deit"], default="vit")
    parser.add_argument("--dataset", type=str, choices=SUPPORTED_DATASETS + ["all"], default="all")
    parser.add_argument("--num_samples", type=int, default=6, help="Số ảnh mẫu cho Attention Rollout")
    parser.add_argument("--max_dist_batches", type=int, default=10, help="Số batch test để tính Attention Distance")
    parser.add_argument("--num_workers", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs("outputs/figures", exist_ok=True)
    os.makedirs("outputs/tables", exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_prefix_tokens = 1 if args.model == "vit" else 2
    ratios = (10, 50, 100)

    target_datasets = SUPPORTED_DATASETS if args.dataset == "all" else [args.dataset]
    summary_rows = []

    for ds in target_datasets:
        missing = [
            r for r in ratios
            if not os.path.exists(f"outputs/checkpoints/{args.model}_{ds}_{r}_best.pth")
        ]
        if missing:
            if args.dataset == "all":
                print(f"[Skip {ds.upper()}] Thiếu checkpoint mốc {missing}.")
                continue
            raise FileNotFoundError(f"Thiếu checkpoint {args.model}_{ds} ở các mốc: {missing}")

        print(f"\n================ PHÂN TÍCH {args.model.upper()} TRÊN {ds.upper()} ================")
        models, ckpts, ds_cfg, patch_size = load_models_for_dataset(
            args.model, ds, ratios=ratios, device=device
        )
        _, _, test_loader = get_data_loaders(
            dataset=ds, ratio=100, batch_size=128, aug_type="basic", num_workers=args.num_workers
        )
        class_names = get_class_names(ds)

        for r in ratios:
            c = ckpts[r]
            test_t1 = c.get("test_top1", None)
            test_t5 = c.get("test_top5", None)
            if test_t1 is None or test_t5 is None:
                _, test_t1, test_t5 = evaluate(models[r], test_loader, device)
            summary_rows.append({
                "model": args.model,
                "dataset": ds,
                "ratio": r,
                "best_epoch": int(c["epoch"]),
                "val_top1": round(float(c["val_top1"]), 2),
                "test_top1": round(float(test_t1), 2),
                "test_top5": round(float(test_t5), 2),
            })

        plot_learning_curves(
            args.model, ds, ratios,
            out_path=f"outputs/figures/{args.model}_{ds}_learning_curves.png"
        )

        imgs, labels = select_case_study_samples(models, test_loader, device, num_samples=args.num_samples)
        print(f"  Selected {len(labels)} case-study classes: {[class_names[i] for i in labels.tolist()]}")

        plot_rollout_comparison(
            args.model, ds, models, imgs, labels, class_names,
            ds_cfg["mean"], ds_cfg["std"], num_prefix_tokens, device,
            out_path=f"outputs/figures/{args.model}_{ds}_attention_rollout.png"
        )

        plot_softmax_distributions(
            args.model, ds, models, imgs, labels, class_names,
            ds_cfg["mean"], ds_cfg["std"], device,
            out_path=f"outputs/figures/{args.model}_{ds}_softmax_probs.png", num_show=3
        )

        plot_layer_and_head_maps(
            args.model, ds, models[100], imgs[0], labels[0].item(), class_names,
            ds_cfg["mean"], ds_cfg["std"], num_prefix_tokens, device,
            out_path=f"outputs/figures/{args.model}_{ds}_layer_head_attn.png"
        )

        plot_attention_distance(
            args.model, ds, models, test_loader, ds_cfg["img_size"], patch_size,
            num_prefix_tokens, device, args.max_dist_batches,
            out_path=f"outputs/figures/{args.model}_{ds}_attention_distance.png"
        )

    if summary_rows:
        plot_cross_dataset_scaling(
            args.model,
            summary_rows,
            out_fig=f"outputs/figures/{args.model}_cross_dataset_scaling.png",
            out_csv=f"outputs/tables/{args.model}_scaling_summary.csv",
        )
    print("\nHoàn thành toàn bộ trực quan hóa! Kiểm tra outputs/figures/ và outputs/tables/.")


if __name__ == "__main__":
    main()