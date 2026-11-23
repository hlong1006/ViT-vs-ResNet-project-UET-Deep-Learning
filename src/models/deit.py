import torch
import torch.nn as nn

from src.models.vit import SmallViT, count_parameters


class SmallDeiT(SmallViT):
    """
    DeiT cho ảnh nhỏ (CIFAR-100: 32x32, patch 4x4).
    Thêm [DIST] token và dist_head để học inductive bias từ ResNet Teacher (~9.88M tham số).
    """
    def __init__(
        self,
        img_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        num_classes: int = 100,
        embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 3.5,
        qkv_bias: bool = True,
        drop_rate: float = 0.1,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.15,
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
        )
        num_patches = self.patch_embed.num_patches

        # Thêm [DIST] token, mở rộng pos_embed lên (num_patches + 2) và thêm dist_head
        self.dist_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 2, embed_dim))
        self.dist_head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.dist_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.dist_head.weight, std=0.02)
        nn.init.zeros_(self.dist_head.bias)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, 64, 384)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        dist_tokens = self.dist_token.expand(B, -1, -1)
        # Thứ tự token: [CLS] (0), [DIST] (1), 64 patch ảnh (2..65)
        x = torch.cat((cls_tokens, dist_tokens, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        attn_list = []
        for blk in self.blocks:
            x, attn_weights = blk(x)
            if return_attn:
                attn_list.append(attn_weights)

        x = self.norm(x)
        cls_logits = self.head(x[:, 0])
        dist_logits = self.dist_head(x[:, 1])

        if self.training:
            # Khi train: trả về cả 2 nhánh logits để tính DistillationLoss
            out = (cls_logits, dist_logits)
        else:
            # Khi eval/inference: trung bình 2 nhánh
            out = (cls_logits + dist_logits) * 0.5

        if return_attn:
            return out, attn_list
        return out


if __name__ == "__main__":
    model = SmallDeiT()
    x = torch.randn(4, 3, 32, 32)

    model.train()
    cls_out, dist_out = model(x)
    print(f"Params    : {count_parameters(model):,} (~{count_parameters(model)/1e6:.2f}M)")
    print(f"Train out : cls={cls_out.shape}, dist={dist_out.shape}")

    model.eval()
    logits, attns = model(x, return_attn=True)
    preds, probs = model.predict_proba(x)
    print(f"Eval out  : logits={logits.shape}, num_layers={len(attns)}, attn={attns[0].shape}")
    print(f"Preds     : {preds.tolist()}, Prob sum: {probs[0].sum().item():.4f}")