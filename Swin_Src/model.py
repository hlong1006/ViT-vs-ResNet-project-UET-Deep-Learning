"""Randomly initialized Swin V1 adapted to 32/64 pixel images."""
from torchvision.models.swin_transformer import SwinTransformer


def build_small_swin(img_size=32, num_classes=100):
    if img_size not in (32, 64):
        raise ValueError("Supported image sizes: 32, 64")
    # Both datasets enter stage 1 on a 16 x 16 token grid.
    patch = img_size // 16
    return SwinTransformer(
        patch_size=[patch, patch], embed_dim=56,
        depths=[2, 2, 6, 2], num_heads=[2, 4, 8, 16],
        window_size=[4, 4], mlp_ratio=4.0,
        dropout=0.1, attention_dropout=0.0,
        stochastic_depth_prob=0.1, num_classes=num_classes,
    )
