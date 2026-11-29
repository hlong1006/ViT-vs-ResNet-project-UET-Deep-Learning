import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from src.data_utils import get_dataset_config


# ========================= ViT ANALYSIS & VISUALIZATION =========================

def load_vit_from_checkpoint(ckpt_path: str, device: torch.device):
    """Nạp mô hình SmallViT từ checkpoint đã lưu kèm metadata kiến trúc."""
    from src.models.vit import SmallViT

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model = SmallViT(
        img_size=ckpt["img_size"],
        patch_size=ckpt["patch_size"],
        num_classes=ckpt["num_classes"],
        embed_dim=ckpt.get("embed_dim", 256),
        depth=ckpt.get("depth", 12),
        num_heads=ckpt.get("num_heads", 8),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def unnormalize_image(img_tensor: torch.Tensor, mean: tuple, std: tuple) -> np.ndarray:
    mean_t = torch.tensor(mean, dtype=img_tensor.dtype, device=img_tensor.device).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=img_tensor.dtype, device=img_tensor.device).view(3, 1, 1)
    img = (img_tensor * std_t + mean_t).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).detach().cpu().numpy()


def upsample_mask(mask_2d: np.ndarray, target_size: int = 128) -> np.ndarray:
    t = torch.tensor(mask_2d, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(target_size, target_size), mode="bilinear", align_corners=False)
    return up.squeeze().numpy()


def overlay_heatmap(
    img_rgb: np.ndarray,
    mask_2d: np.ndarray,
    alpha: float = 0.48,
    target_size: int = 128,
) -> np.ndarray:
    img_t = torch.tensor(img_rgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    img_up = F.interpolate(
        img_t, size=(target_size, target_size), mode="bicubic", align_corners=False
    ).clamp(0.0, 1.0)
    img_up = img_up.squeeze(0).permute(1, 2, 0).numpy()

    mask_up = upsample_mask(mask_2d, target_size=target_size)
    heatmap = plt.get_cmap("jet")(mask_up)[..., :3]
    blended = (1.0 - alpha) * img_up + alpha * heatmap
    return np.clip(blended, 0.0, 1.0)


@torch.no_grad()
def extract_predictions(model, images: torch.Tensor):
    model.eval()
    logits, attn_list = model(images, return_attn=True)
    probs = F.softmax(logits, dim=-1)
    preds = probs.argmax(dim=-1)
    return logits, probs, preds, attn_list


def get_topk_predictions(probs_1d: torch.Tensor, class_names=None, k: int = 3):
    """Trả về danh sách (tên_lớp, xác_suất_phần_trăm) cho Top-k dự đoán của 1 ảnh."""
    k = min(k, probs_1d.numel())
    top_probs, top_ids = torch.topk(probs_1d.detach().cpu(), k=k)
    results = []
    for p, idx in zip(top_probs.tolist(), top_ids.tolist()):
        name = class_names[idx] if class_names is not None else f"Class {idx}"
        results.append((name, p * 100.0))
    return results


@torch.no_grad()
def find_improved_sample(model_low, model_high, loader, device: torch.device, fallback_idx: int = 0):
    """Tìm 1 ảnh trong batch đầu mà model_low (vd 10%) đoán sai nhưng model_high (vd 100%) đoán đúng."""
    images, labels = next(iter(loader))
    images_dev = images.to(device)
    _, _, preds_low, _ = extract_predictions(model_low, images_dev)
    _, _, preds_high, _ = extract_predictions(model_high, images_dev)

    mask = (preds_low.cpu() != labels) & (preds_high.cpu() == labels)
    idxs = torch.where(mask)[0]
    chosen = int(idxs[0]) if len(idxs) > 0 else fallback_idx
    return images_dev[chosen : chosen + 1], int(labels[chosen])


@torch.no_grad()
def compute_attention_rollout(
    attn_list,
    num_prefix_tokens: int = 1,
    head_fusion: str = "mean",
    discard_ratio: float = 0.0,
) -> np.ndarray:
    B, _, N, _ = attn_list[0].shape
    device = attn_list[0].device
    eye = torch.eye(N, device=device).unsqueeze(0).expand(B, -1, -1)

    joint_attn = eye.clone()
    for attn in attn_list:
        if head_fusion == "mean":
            fused = attn.mean(dim=1)
        elif head_fusion == "max":
            fused = attn.max(dim=1).values
        elif head_fusion == "min":
            fused = attn.min(dim=1).values
        else:
            raise ValueError("head_fusion phải là 'mean', 'max' hoặc 'min'")

        if discard_ratio > 0.0:
            flat = fused.view(B, -1)
            k = int(flat.shape[1] * discard_ratio)
            if k > 0:
                _, idx = flat.topk(k, dim=-1, largest=False)
                mask = torch.ones_like(flat)
                mask.scatter_(1, idx, 0.0)
                mask = mask.view(B, N, N)
                mask[:, :num_prefix_tokens, :] = 1.0
                mask[:, :, :num_prefix_tokens] = 1.0
                fused = fused * mask

        aug = 0.5 * fused + 0.5 * eye
        aug = aug / aug.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        joint_attn = torch.bmm(aug, joint_attn)

    cls_to_patches = joint_attn[:, 0, num_prefix_tokens:]  # (B, 64)
    grid_size = int(np.sqrt(cls_to_patches.shape[1]))
    masks = cls_to_patches.reshape(B, grid_size, grid_size).cpu().numpy()

    out = np.zeros_like(masks)
    for i in range(B):
        m = masks[i]
        denom = m.max() - m.min()
        out[i] = (m - m.min()) / denom if denom > 1e-8 else np.zeros_like(m)
    return out


def build_patch_distance_matrix(grid_size: int = 8, patch_size: int = 1, device="cpu") -> torch.Tensor:
    """Ma trận khoảng cách Euclid giữa tâm các mảnh (patch_size=1 -> đơn vị mảnh; P -> đơn vị pixel)."""
    coords = torch.arange(grid_size, dtype=torch.float32, device=device) * patch_size + (patch_size / 2.0)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    pts = torch.stack([yy.reshape(-1), xx.reshape(-1)], dim=-1)
    return torch.cdist(pts, pts, p=2)


@torch.no_grad()
def compute_mean_attention_distance(
    model,
    loader,
    device: torch.device,
    num_prefix_tokens: int = 1,
    patch_size: int = 1,
    max_batches: int = 10,
) -> np.ndarray:
    """Tính khoảng cách chú ý trung bình shape (num_layers, num_heads)."""
    model.eval()
    dist_matrix = None
    accum_dist = None
    total_samples = 0

    for b_idx, (images, _) in enumerate(loader):
        if b_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        _, attn_list = model(images, return_attn=True)

        B = images.size(0)
        num_layers = len(attn_list)
        num_heads = attn_list[0].size(1)

        if dist_matrix is None:
            num_patches = attn_list[0].size(-1) - num_prefix_tokens
            grid_size = int(np.sqrt(num_patches))
            dist_matrix = build_patch_distance_matrix(grid_size, patch_size, device=device)
            accum_dist = torch.zeros(num_layers, num_heads, device=device)

        for l_idx, attn in enumerate(attn_list):
            patch_attn = attn[:, :, num_prefix_tokens:, num_prefix_tokens:]
            patch_attn = patch_attn / patch_attn.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            weighted_dist = (patch_attn * dist_matrix.view(1, 1, -1, dist_matrix.size(-1))).sum(dim=-1)
            accum_dist[l_idx] += weighted_dist.mean(dim=-1).sum(dim=0)

        total_samples += B

    if accum_dist is None:
        raise ValueError("DataLoader rỗng, không thể tính Mean Attention Distance.")
    return (accum_dist / max(1, total_samples)).cpu().numpy()


@torch.no_grad()
def compute_pos_embed_similarity(model, num_prefix_tokens: int = 1) -> np.ndarray:
    pe = model.pos_embed[0, num_prefix_tokens:].detach().cpu()  # (64, D)
    pe = F.normalize(pe, dim=-1)
    return (pe @ pe.T).numpy()  # (64, 64)


# ========================= RESNET GRAD-CAM & INDUCTIVE BIAS =========================

class ResNetGradCAM:
    """Trích xuất Grad-CAM cho CIFARResNet18 (tương đương Attention Map của ViT)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self.hook = target_layer.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad

    def generate(self, images: torch.Tensor, target_size: tuple = None):
        self.model.eval()
        self.model.zero_grad()

        if target_size is None:
            target_size = (images.shape[2], images.shape[3])

        logits = self.model(images)
        preds = logits.argmax(dim=1)
        scores = logits.gather(1, preds.unsqueeze(1)).sum()
        scores.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=target_size, mode="bicubic", align_corners=False)
        return cam.squeeze(1).detach().cpu().numpy(), preds.detach().cpu().numpy()

    def close(self):
        self.hook.remove()


def shift_images(images: torch.Tensor, dx: int = 0, dy: int = 0) -> torch.Tensor:
    """Dịch chuyển ảnh theo (dx, dy) với reflect padding để kiểm tra Translation Invariance."""
    if dx == 0 and dy == 0:
        return images
    _, _, H, W = images.shape
    pad = max(abs(dx), abs(dy))
    padded = F.pad(images, (pad, pad, pad, pad), mode="reflect")
    x0, y0 = pad - dx, pad - dy
    return padded[:, :, y0:y0 + H, x0:x0 + W]


def shuffle_patches(images: torch.Tensor, grid_size: int = 4, seed: int = 42) -> torch.Tensor:
    """Xáo trộn các patch theo lưới grid_size x grid_size để kiểm tra Locality Sensitivity."""
    if grid_size == 1:
        return images
    B, C, H, W = images.shape
    p = H // grid_size
    x = images.unfold(2, p, p).unfold(3, p, p)
    x = x.contiguous().view(B, C, grid_size * grid_size, p, p)

    g = torch.Generator(device=images.device).manual_seed(seed)
    perm = torch.randperm(grid_size * grid_size, generator=g, device=images.device)
    if torch.equal(perm, torch.arange(grid_size * grid_size, device=images.device)):
        perm = torch.roll(perm, shifts=1)

    x = x[:, :, perm, :, :]
    return (
        x.view(B, C, grid_size, grid_size, p, p)
        .permute(0, 1, 2, 4, 3, 5)
        .contiguous()
        .view(B, C, H, W)
    )


@torch.no_grad()
def evaluate_translation_invariance(
    model: nn.Module,
    loader,
    device: torch.device,
    shifts=(0, 1, 2, 4, 6),
):
    """Đánh giá Top-1 Accuracy và Prediction Consistency khi dịch chuyển ảnh."""
    model.eval()
    base_preds = []
    for images, _ in loader:
        preds = model(images.to(device)).argmax(dim=1)
        base_preds.append(preds.cpu())
    base_preds = torch.cat(base_preds)

    results = []
    for s in shifts:
        correct, total, same, offset = 0, 0, 0, 0
        for images, labels in loader:
            bs = labels.size(0)
            imgs_s = shift_images(images.to(device), dx=s, dy=s)
            preds = model(imgs_s).argmax(dim=1).cpu()
            correct += (preds == labels).sum().item()
            same += (preds == base_preds[offset:offset + bs]).sum().item()
            total += bs
            offset += bs
        results.append({
            "shift_px": s,
            "top1_acc": round(100.0 * correct / total, 2),
            "consistency": round(100.0 * same / total, 2),
        })
    return pd.DataFrame(results)


@torch.no_grad()
def evaluate_locality_sensitivity(
    model: nn.Module,
    loader,
    device: torch.device,
    grids=(1, 2, 4, 8),
    seed: int = 42,
):
    """Đánh giá Top-1 Accuracy khi xáo trộn patch ở các mức lưới khác nhau."""
    model.eval()
    sample_imgs, _ = next(iter(loader))
    img_size = sample_imgs.shape[2]

    results = []
    for g in grids:
        correct, total = 0, 0
        for images, labels in loader:
            imgs_p = shuffle_patches(images.to(device), grid_size=g, seed=seed)
            preds = model(imgs_p).argmax(dim=1).cpu()
            correct += (preds == labels).sum().item()
            total += labels.size(0)
        results.append({
            "grid_size": g,
            "patch_px": img_size // g,
            "top1_acc": round(100.0 * correct / total, 2),
        })
    return pd.DataFrame(results)


def visualize_resnet_gradcam(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: list,
    dataset: str = "cifar100",
    save_path: str = None,
):
    """Vẽ Grad-CAM ở layer3 và layer4 cho một batch nhỏ ảnh (hỗ trợ cả 32x32 và 64x64)."""
    cfg = get_dataset_config(dataset)
    img_size = cfg["img_size"]

    cam_l3 = ResNetGradCAM(model, model.layer3[-1])
    heatmaps_l3, preds = cam_l3.generate(images, target_size=(img_size, img_size))
    cam_l3.close()

    cam_l4 = ResNetGradCAM(model, model.layer4[-1])
    heatmaps_l4, _ = cam_l4.generate(images, target_size=(img_size, img_size))
    cam_l4.close()

    mean = np.array(cfg["mean"]).reshape(1, 1, 3)
    std = np.array(cfg["std"]).reshape(1, 1, 3)
    n = images.size(0)

    fig, axes = plt.subplots(3, n, figsize=(3.0 * n, 8.8))
    if n == 1:
        axes = axes[:, None]

    l3_grid = img_size // 4
    l4_grid = img_size // 8

    for i in range(n):
        img = images[i].permute(1, 2, 0).detach().cpu().numpy()
        img = np.clip(img * std + mean, 0, 1)

        true_name = class_names[labels[i].item()]
        pred_name = class_names[preds[i]]

        axes[0, i].imshow(img)
        axes[0, i].set_title(f"True: {true_name}\nPred: {pred_name}", fontsize=9)
        axes[0, i].axis("off")

        for row_idx, (hmap, label) in enumerate([
            (heatmaps_l3[i], f"Grad-CAM Layer3 ({l3_grid}x{l3_grid})"),
            (heatmaps_l4[i], f"Grad-CAM Layer4 ({l4_grid}x{l4_grid})"),
        ], start=1):
            h_norm = (hmap - hmap.min()) / (hmap.max() - hmap.min() + 1e-8)
            axes[row_idx, i].imshow(img)
            axes[row_idx, i].imshow(h_norm, cmap="jet", alpha=0.5)
            axes[row_idx, i].set_title(label, fontsize=9)
            axes[row_idx, i].axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    return fig
