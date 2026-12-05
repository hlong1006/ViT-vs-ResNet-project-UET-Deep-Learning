import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchEmbedding(nn.Module):
    # Cắt ảnh thành các patch không chồng lấn và chiếu lên không gian embed_dim
    def __init__(self, img_size: int = 32, patch_size: int = 4, in_channels: int = 3, embed_dim: int = 256):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size ** 2 # N = (H/P) * (W/P)
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x) # (B, C, H, W) -> (B, D, H/P, W/P)
        x = x.flatten(2).transpose(1, 2) # (B, D, H/P, W/P) -> (B, D, N) -> (B, N, D)
        return x


class MultiHeadSelfAttention(nn.Module):
    # MHSA -> giúp các token trao đổi thông tin toàn cục
    def __init__(self, embed_dim: int, num_heads: int, qkv_bias: bool = True, attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, embed_dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor):
        B, N, C = x.shape 

        # (B, N, C) -> (B, N, 3*C) -> (B, N, 3, num_heads, head_dim) -> (3, B, num_heads, N, head_dim)
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn_scores = (q @ k.transpose(-2, -1)) * self.scale # (B, num_heads, N, N)
        attn_weights = attn_scores.softmax(dim=-1)
        attn = self.attn_drop(attn_weights)

        # (B, num_heads, N, head_dim) -> (B, N, num_heads, head_dim) -> (B, N, C)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj_drop(self.proj(out))
        return out, attn_weights


class MLP(nn.Module):
    # Feed-Forward Network 2 tầng với GELU
    def __init__(self, in_features: int, hidden_features: int, drop: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, in_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(self.act(self.fc1(x))) # (B, N, D) -> (B, N, hidden_features)
        x = self.drop2(self.fc2(x)) # (B, N, hidden_features) -> (B, N, D)
        return x


class TransformerEncoderBlock(nn.Module):
    # Transformer Encoder theo kiến trúc Pre-Norm
    def __init__(self, embed_dim: int, num_heads: int, mlp_ratio: float = 4.0, qkv_bias: bool = True, drop: float = 0.1, attn_drop: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim) 
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, int(embed_dim * mlp_ratio), drop=drop)

    def forward(self, x: torch.Tensor):
        # Self-Attention + Residual Connection -> (B, N, D)
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out

        # MLP + Residual Connection -> (B, N, D)
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class SmallViT(nn.Module):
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
    ):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        # Patch Embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        # [CLS] token 
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        # Positional Embedding 
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        # Transformer Encoder Block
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
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight) 
                nn.init.zeros_(m.bias) 

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, C, H, W) -> (B, num_patches, D) 

        cls_tokens = self.cls_token.expand(B, -1, -1) # (1, 1, D) -> (B, 1, D)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, num_patches + 1, D)

        x = self.pos_drop(x + self.pos_embed)
        attn_list = []
        for blk in self.blocks:
            x, attn_weights = blk(x)
            if return_attn:
                attn_list.append(attn_weights)
        x = self.norm(x)
        logits = self.head(x[:, 0]) # [CLS] token: (B, D) -> (B, num_classes)
        if return_attn:
            return logits, attn_list
        return logits

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor):
        # Trả về (nhãn dự đoán, phân phối xác suất Softmax)
        self.eval()
        logits = self.forward(x, return_attn=False)
        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)
        return preds, probs


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


