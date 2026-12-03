"""Controlled SmallViT ablations: PE, shifted patch tokenization and LSA.

SPT/LSA reference: https://arxiv.org/abs/2112.13492
LSA uses a positive learned temperature per block (log parameterization).
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from src.models.vit import SmallViT, MultiHeadSelfAttention

VARIANTS = ("vit_baseline", "vit_nopos", "vit_spt", "vit_lsa", "vit_spt_lsa")


class ShiftedPatchEmbedding(nn.Module):
    def __init__(self, img_size, patch_size, in_channels, embed_dim):
        super().__init__()
        if patch_size % 2 or img_size % patch_size:
            raise ValueError("SPT requires even patches dividing the image size")
        self.img_size, self.patch_size = img_size, patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2
        features = 5 * in_channels * patch_size ** 2
        self.norm = nn.LayerNorm(features)
        self.proj = nn.Linear(features, embed_dim)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def shifted_channels(self, x):
        shift = self.patch_size // 2
        h, w = x.shape[-2:]
        padded = F.pad(x, (shift, shift, shift, shift))
        copies = [x]
        for dy, dx in ((-shift, -shift), (-shift, shift),
                       (shift, -shift), (shift, shift)):
            copies.append(padded[:, :, shift + dy:shift + dy + h,
                                 shift + dx:shift + dx + w])
        return torch.cat(copies, dim=1)

    def forward(self, x):
        tokens = F.unfold(self.shifted_channels(x), kernel_size=self.patch_size,
                          stride=self.patch_size).transpose(1, 2)
        return self.proj(self.norm(tokens))


class LocalitySelfAttention(MultiHeadSelfAttention):
    def __init__(self, embed_dim, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__(embed_dim, num_heads, qkv_bias, attn_drop, proj_drop)
        self.log_tau = nn.Parameter(torch.tensor(math.log(math.sqrt(self.head_dim))))

    def forward(self, x):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        # Float32 softmax reduces overflow risk in mixed precision.
        scores = (q.float() @ k.float().transpose(-2, -1)) * self.log_tau.exp().reciprocal()
        diagonal = torch.eye(n, dtype=torch.bool, device=x.device)
        scores = scores.masked_fill(diagonal, float('-inf'))
        weights = scores.softmax(dim=-1).to(v.dtype)
        out = (self.attn_drop(weights) @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(out)), weights


class LocalityViT(SmallViT):
    def __init__(self, variant="vit_baseline", **kwargs):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant: {variant}")
        super().__init__(**kwargs)
        self.variant = variant
        if variant in ("vit_spt", "vit_spt_lsa"):
            old = self.patch_embed
            self.patch_embed = ShiftedPatchEmbedding(
                old.img_size, old.patch_size, old.proj.in_channels, self.embed_dim)
        if variant in ("vit_lsa", "vit_spt_lsa"):
            for block in self.blocks:
                old = block.attn
                attn = LocalitySelfAttention(self.embed_dim, old.num_heads,
                    old.qkv.bias is not None, old.attn_drop.p, old.proj_drop.p)
                # Keep the original QKV/output initialization; only add temperature.
                attn.load_state_dict(old.state_dict(), strict=False)
                block.attn = attn
        if variant == "vit_nopos":
            self.pos_embed = None

    def forward(self, x, return_attn=False):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(x.shape[0], -1, -1), x), dim=1)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.pos_drop(x)
        attention = []
        for block in self.blocks:
            x, weights = block(x)
            if return_attn:
                attention.append(weights)
        logits = self.head(self.norm(x)[:, 0])
        return (logits, attention) if return_attn else logits
