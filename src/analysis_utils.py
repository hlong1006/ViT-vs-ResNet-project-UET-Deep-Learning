import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt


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