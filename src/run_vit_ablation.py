import argparse
import os
import random
import sys
import numpy as np
import torch
import torch.nn as nn

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CUR_DIR)
for p in (PARENT_DIR, CUR_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.data_utils import get_data_loaders, get_dataset_config
from src.models.vit import SmallViT, count_parameters
from src.vit_trainer import train_vit, evaluate


SUPPORTED_DATASETS = ["cifar10", "cifar100", "tinyimagenet"]

PRESETS = {
    "conv_stem":    {"use_conv_stem": True,  "patch_size": 4, "depth": 12, "embed_dim": 256, "num_heads": 8},
    "ps2":          {"use_conv_stem": False, "patch_size": 2, "depth": 12, "embed_dim": 256, "num_heads": 8},
    "ps8":          {"use_conv_stem": False, "patch_size": 8, "depth": 12, "embed_dim": 256, "num_heads": 8},
    "shallow_wide": {"use_conv_stem": False, "patch_size": 4, "depth": 8,  "embed_dim": 320, "num_heads": 8},
    "deep_narrow":  {"use_conv_stem": False, "patch_size": 4, "depth": 16, "embed_dim": 224, "num_heads": 8},
}



class ConvPatchEmbedding(nn.Module):
    def __init__(self, img_size: int = 32, patch_size: int = 4, in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        assert img_size % patch_size == 0, f"img_size ({img_size}) phải chia hết cho patch_size ({patch_size})"
        assert patch_size in (2, 4, 8), f"ConvPatchEmbedding chỉ hỗ trợ patch_size in (2, 4, 8), nhận {patch_size}"
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2

        stage_specs = {
            2: [(embed_dim // 2, 2), (embed_dim // 2, 1)],
            4: [(64, 2), (128, 2), (128, 1)],
            8: [(64, 2), (128, 2), (192, 2)],
        }[patch_size]

        layers, c_in = [], in_channels
        for c_out, stride in stage_specs:
            layers.extend([
                nn.Conv2d(c_in, c_out, kernel_size=3, stride=stride, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.GELU(),
            ])
            c_in = c_out
        layers.append(nn.Conv2d(c_in, embed_dim, kernel_size=1, stride=1, bias=True))
        self.proj = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class AblationViT(SmallViT):
    def __init__(self, *args, use_pos_embed: bool = True, use_conv_stem: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_pos_embed = use_pos_embed
        self.use_conv_stem = use_conv_stem

        if use_conv_stem:
            in_ch = self.patch_embed.proj.in_channels
            self.patch_embed = ConvPatchEmbedding(
                self.patch_embed.img_size, self.patch_embed.patch_size, in_ch, self.embed_dim
            )
            self._init_conv_stem()

        if not use_pos_embed:
            self.pos_embed = None

    def _init_conv_stem(self):
        for m in self.patch_embed.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        if self.pos_embed is not None:
            return super().forward(x, return_attn=return_attn)

        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = self.pos_drop(torch.cat((cls_tokens, x), dim=1))

        attn_list = []
        for blk in self.blocks:
            x, attn_weights = blk(x)
            if return_attn:
                attn_list.append(attn_weights)

        logits = self.head(self.norm(x)[:, 0])
        return (logits, attn_list) if return_attn else logits


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def get_default_patch_size(img_size: int) -> int:
    return 4 if img_size == 32 else (8 if img_size == 64 else img_size // 8)


def parse_args():
    parser = argparse.ArgumentParser(description="Ablation Runner kế thừa SmallViT")
    parser.add_argument("--dataset", type=str, choices=SUPPORTED_DATASETS, default="cifar100")
    parser.add_argument("--ratio", type=int, choices=[10, 50, 100], default=100)
    parser.add_argument("--preset", type=str, choices=list(PRESETS.keys()), default=None)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--warmup_epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dummy", action="store_true")

    parser.add_argument("--conv_stem", action="store_true")
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--depth", type=int, default=None)
    parser.add_argument("--embed_dim", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None)
    parser.add_argument("--no_pos_embed", action="store_true")

    parser.add_argument("--out_dir", type=str, default="outputs/ablation")
    parser.add_argument("--tag", type=str, default="")
    return parser.parse_args()


def resolve_config(args, default_ps: int):
    cfg = {"use_conv_stem": False, "patch_size": default_ps, "depth": 12, "embed_dim": 256, "num_heads": 8}
    if args.preset is not None:
        cfg.update(PRESETS[args.preset])
    if args.conv_stem:
        cfg["use_conv_stem"] = True
    for k in ("patch_size", "depth", "embed_dim", "num_heads"):
        val = getattr(args, k)
        if val is not None:
            cfg[k] = val
    cfg["use_pos_embed"] = not args.no_pos_embed

    if args.tag.strip():
        tag = args.tag.strip()
    elif args.preset is not None and not args.no_pos_embed:
        tag = args.preset
    else:
        parts = [
            "nopos" if not cfg["use_pos_embed"] else "",
            "convstem" if cfg["use_conv_stem"] else "",
            f"ps{cfg['patch_size']}" if cfg["patch_size"] != default_ps else "",
            f"L{cfg['depth']}" if cfg["depth"] != 12 else "",
            f"D{cfg['embed_dim']}" if cfg["embed_dim"] != 256 else "",
            f"H{cfg['num_heads']}" if cfg["num_heads"] != 8 else "",
        ]
        tag = "_".join(p for p in parts if p) or "baseline"
    return cfg, tag


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_cfg = get_dataset_config(args.dataset)
    img_size, num_classes = ds_cfg["img_size"], ds_cfg["num_classes"]
    cfg, tag = resolve_config(args, get_default_patch_size(img_size))

    epochs, warmup_epochs, suffix = (2, 1, "dummy") if args.dummy else (args.epochs, args.warmup_epochs, "best")
    save_ckpt = os.path.join(args.out_dir, "checkpoints", f"vit_ablation_{args.dataset}_{args.ratio}_{tag}_{suffix}.pth")
    save_log = os.path.join(args.out_dir, "logs", f"vit_ablation_{args.dataset}_{args.ratio}_{tag}_{suffix}_log.csv")

    train_loader, val_loader, test_loader = get_data_loaders(
        dataset=args.dataset, ratio=args.ratio, batch_size=args.batch_size,
        aug_type="basic", num_workers=args.num_workers, seed=args.seed,
    )

    model = AblationViT(img_size=img_size, num_classes=num_classes, **cfg)
    n_params = count_parameters(model)

    print(
        f"\n>>> Start Ablation: {tag.upper()} | {args.dataset.upper()} ({args.ratio}%) | "
        f"P={cfg['patch_size']} | L={cfg['depth']}, D={cfg['embed_dim']}, H={cfg['num_heads']} | "
        f"conv_stem={cfg['use_conv_stem']} | pos_embed={cfg['use_pos_embed']}\n"
        f"Params: {n_params:,} | Epochs: {epochs} | Device: {device}\n"
    )

    best_val_top1 = train_vit(
        model=model, train_loader=train_loader, val_loader=val_loader,
        save_ckpt_path=save_ckpt, save_log_path=save_log, device=device,
        epochs=epochs, warmup_epochs=warmup_epochs, lr=args.lr, weight_decay=args.weight_decay,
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
        "num_classes": num_classes,
        "params": n_params,
        **cfg,
    })
    torch.save(best_ckpt, save_ckpt)

    print(
        f"\n>>> Finished Ablation [{tag}] | Params: {n_params/1e6:.2f}M | "
        f"Best Epoch: {best_ckpt['epoch']} | Best Val: {best_val_top1:.2f}% | "
        f"TEST Top-1: {test_top1:.2f}% | Top-5: {test_top5:.2f}%"
    )


if __name__ == "__main__":
    main()