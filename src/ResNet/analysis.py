import os
import sys
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_utils import get_data_loaders, get_dataset_config, get_class_names
from src.ResNet.model import build_cifar_resnet18_10m
from src.analysis_utils import ResNetGradCAM


def run_error_analysis_and_examples(dataset: str = "cifar100", ratio: int = 100):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_dataset_config(dataset)
    num_classes = cfg["num_classes"]
    img_size = cfg["img_size"]
    mean = np.array(cfg["mean"]).reshape(1, 1, 3)
    std = np.array(cfg["std"]).reshape(1, 1, 3)

    _, _, test_loader = get_data_loaders(
        dataset=dataset, ratio=ratio, batch_size=128,
        aug_type="basic", data_dir="data", num_workers=0, seed=42
    )
    class_names = get_class_names(dataset, "data")

    model = build_cifar_resnet18_10m(num_classes=num_classes, base_width=60).to(device)
    ckpt_path = f"outputs/checkpoints/resnet_{dataset}_{ratio}_best.pth"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds, all_targets, all_confs = [], [], []
    all_imgs_cpu = []

    with torch.no_grad():
        for imgs, targets in test_loader:
            logits = model(imgs.to(device))
            probs = F.softmax(logits, dim=-1)
            confs, preds = probs.max(dim=-1)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.numpy())
            all_confs.append(confs.cpu().numpy())
            all_imgs_cpu.append(imgs)

    preds = np.concatenate(all_preds)
    targets = np.concatenate(all_targets)
    confs = np.concatenate(all_confs)
    all_imgs = torch.cat(all_imgs_cpu, dim=0)

    overall_acc = 100.0 * (preds == targets).mean()
    total_errors = int((preds != targets).sum())
    print(f"[{dataset.upper()}] Test Top-1: {overall_acc:.2f}% | Errors: {total_errors}/{len(targets)}")

    # 1. Per-class accuracy
    per_class_rows = []
    for c in range(num_classes):
        mask = targets == c
        c_acc = 100.0 * (preds[mask] == targets[mask]).mean()
        c_err = int((preds[mask] != targets[mask]).sum())
        per_class_rows.append({
            "class_id": c,
            "class_name": class_names[c],
            "total": int(mask.sum()),
            "errors": c_err,
            "accuracy": round(float(c_acc), 2),
        })
    per_class_df = pd.DataFrame(per_class_rows).sort_values("accuracy", ascending=True)
    os.makedirs("outputs/tables", exist_ok=True)
    per_class_df.to_csv(f"outputs/tables/resnet_{dataset}_per_class_acc.csv", index=False)

    print("\n--- Top 10 lớp khó nhất (Accuracy thấp nhất) ---")
    print(per_class_df.head(10).to_string(index=False))
    print("\n--- Top 10 lớp dễ nhất (Accuracy cao nhất) ---")
    print(per_class_df.tail(10).sort_values("accuracy", ascending=False).to_string(index=False))

    # 2. Top confusion pairs (True -> Pred)
    err_mask = preds != targets
    pair_counts = Counter(zip(targets[err_mask], preds[err_mask]))
    conf_rows = []
    for (t_id, p_id), cnt in pair_counts.most_common(15):
        conf_rows.append({
            "true_class": class_names[t_id],
            "pred_class": class_names[p_id],
            "count": cnt,
        })
    conf_df = pd.DataFrame(conf_rows)
    conf_df.to_csv(f"outputs/tables/resnet_{dataset}_top_confusions.csv", index=False)
    print("\n--- Top 15 cặp lớp hay bị nhầm nhất (True -> Pred) ---")
    print(conf_df.to_string(index=False))

    # 3. Pick 5 diverse high-confidence GOOD and 5 diverse high-confidence BAD examples
    correct_idx = np.where(preds == targets)[0]
    wrong_idx = np.where(preds != targets)[0]

    correct_sorted = correct_idx[np.argsort(-confs[correct_idx])]
    wrong_sorted = wrong_idx[np.argsort(-confs[wrong_idx])]

    good_picks, seen_good = [], set()
    for idx in correct_sorted:
        c = int(targets[idx])
        if c not in seen_good:
            good_picks.append(int(idx))
            seen_good.add(c)
        if len(good_picks) == 5:
            break

    bad_picks, seen_bad = [], set()
    for idx in wrong_sorted:
        c = int(targets[idx])
        if c not in seen_bad:
            bad_picks.append(int(idx))
            seen_bad.add(c)
        if len(bad_picks) == 5:
            break

    # Compute Grad-CAM (layer3, 8x8 grid) for both sets
    good_imgs = all_imgs[good_picks].to(device)
    bad_imgs = all_imgs[bad_picks].to(device)

    cam = ResNetGradCAM(model, model.layer3[-1])
    good_cams, _ = cam.generate(good_imgs, target_size=(img_size, img_size))
    bad_cams, _ = cam.generate(bad_imgs, target_size=(img_size, img_size))
    cam.close()

    # Plot 5x5 grid with a blank spacer row (row 2) between Good and Bad sections
    fig, axes = plt.subplots(
        5, 5, figsize=(11.5, 9.8), facecolor="white",
        gridspec_kw={"height_ratios": [1, 1, 0.28, 1, 1]}
    )
    for col in range(5):
        axes[2, col].axis("off")

    def _denorm(t):
        arr = t.permute(1, 2, 0).detach().cpu().numpy()
        return np.clip(arr * std + mean, 0, 1)

    for i, idx in enumerate(good_picks):
        img = _denorm(all_imgs[idx])
        h = good_cams[i]
        h_norm = (h - h.min()) / (h.max() - h.min() + 1e-8)

        axes[0, i].imshow(img)
        axes[0, i].set_title(
            f"True: {class_names[targets[idx]]}\nPred: {class_names[preds[idx]]} ({confs[idx]*100:.1f}%)",
            fontsize=8.8, color="#22543D", fontweight="bold"
        )
        axes[0, i].axis("off")

        axes[1, i].imshow(img)
        axes[1, i].imshow(h_norm, cmap="jet", alpha=0.5)
        axes[1, i].set_title("Grad-CAM (Layer 3)", fontsize=8.3, color="#2D3748")
        axes[1, i].axis("off")

    for i, idx in enumerate(bad_picks):
        img = _denorm(all_imgs[idx])
        h = bad_cams[i]
        h_norm = (h - h.min()) / (h.max() - h.min() + 1e-8)

        axes[3, i].imshow(img)
        axes[3, i].set_title(
            f"True: {class_names[targets[idx]]}\nPred: {class_names[preds[idx]]} ({confs[idx]*100:.1f}%)",
            fontsize=8.8, color="#9B2C2C", fontweight="bold"
        )
        axes[3, i].axis("off")

        axes[4, i].imshow(img)
        axes[4, i].imshow(h_norm, cmap="jet", alpha=0.5)
        axes[4, i].set_title("Grad-CAM (Layer 3)", fontsize=8.3, color="#2D3748")
        axes[4, i].axis("off")

    fig.text(0.5, 0.985, "Ví dụ dự đoán ĐÚNG (độ tự tin cao) — CIFAR-100",
             ha="center", va="top", fontsize=11.5, fontweight="bold", color="#22543D")
    axes[2, 2].text(0.5, 0.35, "Ví dụ dự đoán SAI (độ tự tin cao) — CIFAR-100",
                    ha="center", va="center", fontsize=11.5, fontweight="bold", color="#9B2C2C",
                    transform=axes[2, 2].transAxes)

    plt.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.0)
    out_fig = f"outputs/figures/resnet_{dataset}_good_vs_bad.png"
    os.makedirs("outputs/figures", exist_ok=True)
    plt.savefig(out_fig, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved: {out_fig}")


def plot_ablation_chart():
    csv_path = "outputs/tables/resnet_ablation_cifar100_100.csv"
    if not os.path.exists(csv_path):
        return
    df = pd.read_csv(csv_path)

    labels_map = {
        "baseline_cifar_w60_d18": "Baseline\n(Stem 3×3, W60, D18)",
        "stem_imagenet": "ImageNet Stem\n(7×7 + MaxPool)",
        "stem_patchify": "Patchify Stem\n(4×4, s=4)",
        "width_32_d18": "Width=32\n(2.82M)",
        "width_96_d18": "Width=96\n(25.20M)",
        "depth_10_w60": "ResNet-10\n(4.35M)",
        "depth_34_w44": "ResNet-34, W44\n(10.10M)",
    }
    colors_map = {
        "Baseline": "#2B6CB0",
        "Convolutional Stem": "#E53E3E",
        "Model Width": "#DD6B20",
        "Model Depth": "#2F855A",
    }

    names = [labels_map.get(n, n) for n in df["name"]]
    accs = df["test_top1"].values
    colors = [colors_map.get(g, "#4A5568") for g in df["group"]]

    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor="white")
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, accs, color=colors, height=0.62, edgecolor="#1A202C", linewidth=0.7)
    ax.invert_yaxis()
    ax.axvline(df.loc[df["name"] == "baseline_cifar_w60_d18", "test_top1"].values[0],
               color="#2B6CB0", linestyle="--", linewidth=1.2, alpha=0.7)

    for bar, val in zip(bars, accs):
        ax.text(val + 0.6, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%",
                va="center", ha="left", fontsize=8.8, fontweight="bold", color="#1A202C")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Test Top-1 Accuracy (%)", fontsize=9.5)
    ax.set_title("Ablation Study của ResNet trên CIFAR-100 (100%)", fontsize=10.8, fontweight="bold")
    ax.set_xlim(45, 84)
    ax.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    out_fig = "outputs/figures/resnet_ablation_chart.png"
    plt.savefig(out_fig, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {out_fig}")


if __name__ == "__main__":
    matplotlib.use("Agg")
    run_error_analysis_and_examples(dataset="cifar100", ratio=100)
    plot_ablation_chart()
