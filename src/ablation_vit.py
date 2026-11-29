import argparse
import os
import random
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CUR_DIR)
for p in (PARENT_DIR, CUR_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from src.data_utils import get_data_loaders, get_dataset_config
    from src.vit_trainer import train_vit, evaluate
except ImportError:
    from data_utils import get_data_loaders, get_dataset_config
    from vit_trainer import train_vit, evaluate


SUPPORTED_DATASETS = ["cifar10", "cifar100", "tinyimagenet"]


PRESETS = {
    "conv_stem":    {"use_conv_stem": True,  "patch_size": 4, "depth": 12, "embed_dim": 256, "num_heads": 8},
    "ps2":          {"use_conv_stem": False, "patch_size": 2, "depth": 12, "embed_dim": 256, "num_heads": 8},
    "ps8":          {"use_conv_stem": False, "patch_size": 8, "depth": 12, "embed_dim": 256, "num_heads": 8},
    "shallow_wide": {"use_conv_stem": False, "patch_size": 4, "depth": 8,  "embed_dim": 320, "num_heads": 8},
    "deep_narrow":  {"use_conv_stem": False, "patch_size": 4, "depth": 16, "embed_dim": 224, "num_heads": 8},
}


# MODEL DEFINITIONS 

class PatchEmbedding(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 4, in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        assert img_size % patch_size == 0, f"img_size ({img_size}) phải chia hết cho patch_size ({patch_size})"
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class ConvPatchEmbedding(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 4, in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        assert img_size % patch_size == 0, f"img_size ({img_size}) phải chia hết cho patch_size ({patch_size})"
        assert patch_size in (2, 4, 8), f"ConvPatchEmbedding chỉ hỗ trợ patch_size in (2, 4, 8), nhận {patch_size}"
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2

        if patch_size == 2:
            c1 = embed_dim // 2
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.GELU(),
                nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.GELU(),
                nn.Conv2d(c1, embed_dim, kernel_size=1, stride=1, bias=True),
            )
        elif patch_size == 4:
            # 32x32 -> 16x16 -> 8x8 -> 8x8
            c1, c2 = 64, 128
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.GELU(),
                nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c2),
                nn.GELU(),
                nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(c2),
                nn.GELU(),
                nn.Conv2d(c2, embed_dim, kernel_size=1, stride=1, bias=True),
            )
        else:  # patch_size == 8 (64x64 -> 8x8)
            c1, c2, c3 = 64, 128, 192
            self.proj = nn.Sequential(
                nn.Conv2d(in_channels, c1, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c1),
                nn.GELU(),
                nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c2),
                nn.GELU(),
                nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(c3),
                nn.GELU(),
                nn.Conv2d(c3, embed_dim, kernel_size=1, stride=1, bias=True),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, qkv_bias: bool = True,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim phải chia hết cho num_heads"
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        if not need_weights:
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=self.attn_drop.p if self.training else 0.0,
            )
            out = out.transpose(1, 2).reshape(B, N, C)
            return self.proj_drop(self.proj(out)), None

        attn_scores = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = attn_scores.softmax(dim=-1)
        out = (self.attn_drop(attn_weights) @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(out)), attn_weights


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0,
                 qkv_bias: bool = True, drop: float = 0.1, attn_drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(
            embed_dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        attn_out, attn_weights = self.attn(self.norm1(x), need_weights=need_weights)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class AblationViT(nn.Module):
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 100,
        embed_dim: int = 256,
        depth: int = 12,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.0,
        use_pos_embed: bool = True,
        use_conv_stem: bool = False,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.use_pos_embed = use_pos_embed
        self.use_conv_stem = use_conv_stem

        if self.use_conv_stem:
            self.patch_embed = ConvPatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        else:
            self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)

        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim)) if use_pos_embed else None
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(
                embed_dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                if self.use_conv_stem:
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                else:
                    nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.pos_drop(x)

        attn_list = []
        for blk in self.blocks:
            x, attn_weights = blk(x, need_weights=return_attn)
            if return_attn:
                attn_list.append(attn_weights)

        x = self.norm(x)
        logits = self.head(x[:, 0])
        if return_attn:
            return logits, attn_list
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor):
        self.eval()
        logits = self.forward(x, return_attn=False)
        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)
        return preds, probs


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_default_patch_size(img_size: int) -> int:
    if img_size == 32:
        return 4
    elif img_size == 64:
        return 8
    ps = img_size // 8
    assert img_size % ps == 0, f"Không thể tạo grid 8x8 từ img_size={img_size}"
    return ps


def parse_args():
    parser = argparse.ArgumentParser(description="Standalone Ablation Runner cho SmallViT")
    parser.add_argument("--dataset", type=str, choices=SUPPORTED_DATASETS, default="cifar100")
    parser.add_argument("--ratio", type=int, choices=[10, 50, 100], default=100)
    parser.add_argument("--preset", type=str, choices=list(PRESETS.keys()), default=None,
                        help="Chọn nhanh cấu hình ablation dựng sẵn")

    # Siêu tham số huấn luyện (khớp 100% với baseline)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup_epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dummy", action="store_true", help="Chạy thử 2 epoch")

    # Cờ tùy chỉnh thủ công cho 3 trục ablation
    parser.add_argument("--conv_stem", action="store_true", help="Bật Convolutional Stem")
    parser.add_argument("--patch_size", type=int, default=None, help="Kích thước patch (2, 4, 8)")
    parser.add_argument("--depth", type=int, default=None, help="Số tầng Encoder L (mặc định: 12)")
    parser.add_argument("--embed_dim", type=int, default=None, help="Chiều ẩn D (mặc định: 256)")
    parser.add_argument("--num_heads", type=int, default=None, help="Số đầu chú ý H (mặc định: 8)")
    parser.add_argument("--no_pos_embed", action="store_true", help="Tắt Positional Embedding")

    parser.add_argument("--out_dir", type=str, default="outputs/ablation",
                        help="Thư mục lưu riêng cho ablation (mặc định: outputs/ablation)")
    parser.add_argument("--tag", type=str, default="", help="Hậu tố tùy chỉnh cho tên file")
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_cfg = get_dataset_config(args.dataset)
    img_size = ds_cfg["img_size"]
    num_classes = ds_cfg["num_classes"]
    default_ps = get_default_patch_size(img_size)

    
    cfg = {
        "use_conv_stem": False,
        "patch_size": default_ps,
        "depth": 12,
        "embed_dim": 256,
        "num_heads": 8,
    }
    if args.preset is not None:
        cfg.update(PRESETS[args.preset])
    if args.conv_stem:
        cfg["use_conv_stem"] = True
    if args.patch_size is not None:
        cfg["patch_size"] = args.patch_size
    if args.depth is not None:
        cfg["depth"] = args.depth
    if args.embed_dim is not None:
        cfg["embed_dim"] = args.embed_dim
    if args.num_heads is not None:
        cfg["num_heads"] = args.num_heads

    use_pos_embed = not args.no_pos_embed
    patch_size = cfg["patch_size"]
    depth = cfg["depth"]
    embed_dim = cfg["embed_dim"]
    num_heads = cfg["num_heads"]
    use_conv_stem = cfg["use_conv_stem"]

    assert img_size % patch_size == 0, f"img_size ({img_size}) phải chia hết cho patch_size ({patch_size})"
    assert embed_dim % num_heads == 0, f"embed_dim ({embed_dim}) phải chia hết cho num_heads ({num_heads})"

    if args.dummy:
        epochs, warmup_epochs, base_suffix = 2, 1, "dummy"
    else:
        epochs, warmup_epochs, base_suffix = args.epochs, args.warmup_epochs, "best"

    if args.tag.strip():
        tag = args.tag.strip()
    elif args.preset is not None and not args.no_pos_embed:
        tag = args.preset
    else:
        parts = []
        if not use_pos_embed:
            parts.append("nopos")
        if use_conv_stem:
            parts.append("convstem")
        if patch_size != default_ps:
            parts.append(f"ps{patch_size}")
        if depth != 12:
            parts.append(f"L{depth}")
        if embed_dim != 256:
            parts.append(f"D{embed_dim}")
        if num_heads != 8:
            parts.append(f"H{num_heads}")
        tag = "_".join(parts) if parts else "baseline"

    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    log_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    save_ckpt = os.path.join(ckpt_dir, f"vit_ablation_{args.dataset}_{args.ratio}_{tag}_{base_suffix}.pth")
    save_log = os.path.join(log_dir, f"vit_ablation_{args.dataset}_{args.ratio}_{tag}_{base_suffix}_log.csv")

    train_loader, val_loader, test_loader = get_data_loaders(
        dataset=args.dataset,
        ratio=args.ratio,
        batch_size=args.batch_size,
        aug_type="basic",
        num_workers=args.num_workers,
        seed=args.seed,
    )

    model = AblationViT(
        img_size=img_size,
        patch_size=patch_size,
        num_classes=num_classes,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        use_pos_embed=use_pos_embed,
        use_conv_stem=use_conv_stem,
    )

    print(
        f"\n>>> Start Ablation: {tag.upper()} | "
        f"{args.dataset.upper()} ({args.ratio}%) | "
        f"P={patch_size} | L={depth}, D={embed_dim}, H={num_heads} | "
        f"conv_stem={use_conv_stem} | pos_embed={use_pos_embed}\n"
        f"    Params: {count_parameters(model):,} | Epochs: {epochs} | Device: {device}\n"
        f"    Ckpt  : {save_ckpt}\n"
        f"    Log   : {save_log}\n"
    )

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

    best_ckpt = torch.load(save_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    test_loss, test_top1, test_top5 = evaluate(model, test_loader, device)

    best_ckpt.update({
        "ablation_tag": tag,
        "test_loss": round(test_loss, 4),
        "test_top1": round(test_top1, 2),
        "test_top5": round(test_top5, 2),
        "dataset": args.dataset,
        "ratio": args.ratio,
        "img_size": img_size,
        "patch_size": patch_size,
        "num_classes": num_classes,
        "embed_dim": embed_dim,
        "depth": depth,
        "num_heads": num_heads,
        "use_pos_embed": use_pos_embed,
        "use_conv_stem": use_conv_stem,
        "params": count_parameters(model),
    })
    torch.save(best_ckpt, save_ckpt)

    print(
        f"\n>>> Finished Ablation [{tag}] | {args.dataset.upper()} ({args.ratio}%) | "
        f"Params: {count_parameters(model)/1e6:.2f}M | Best Epoch: {best_ckpt['epoch']} | "
        f"Best Val Top-1: {best_val_top1:.2f}% | "
        f"FINAL TEST Top-1: {test_top1:.2f}% | Top-5: {test_top5:.2f}%"
    )


if __name__ == "__main__":
    main()