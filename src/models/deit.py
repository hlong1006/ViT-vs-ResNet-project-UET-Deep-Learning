"""Small distilled DeiT, reusing the project's ViT backbone."""
import torch
from torch import nn

from src.models.vit import SmallViT


class SmallDeiT(SmallViT):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.dist_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(
            1, self.patch_embed.num_patches + 2, self.embed_dim
        ))
        self.head_dist = nn.Linear(self.embed_dim, self.num_classes)
        self._init_weights()
        nn.init.trunc_normal_(self.dist_token, std=0.02)

    def forward(self, x, return_attn=False):
        batch = x.shape[0]
        x = torch.cat((self.cls_token.expand(batch, -1, -1),
                       self.dist_token.expand(batch, -1, -1),
                       self.patch_embed(x)), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        attention = []
        for block in self.blocks:
            x, weights = block(x)
            if return_attn:
                attention.append(weights)
        x = self.norm(x)
        cls, dist = self.head(x[:, 0]), self.head_dist(x[:, 1])
        logits = (cls, dist) if self.training else (cls + dist) / 2
        return (logits, attention) if return_attn else logits
