from src.models.vit import SmallViT, count_parameters
from src.models.resnet import CIFARResNet18, build_cifar_resnet18_10m


def build_model(name: str, num_classes: int = 100, **kwargs):
    """Hàm dựng model dùng chung cho cả nhóm: 'vit', 'resnet' / 'resnet18'."""
    key = name.lower().strip()
    if key == "vit":
        return SmallViT(num_classes=num_classes, **kwargs)
    if key in ("resnet", "resnet18", "cifar_resnet18"):
        return build_cifar_resnet18_10m(num_classes=num_classes, **kwargs)
    raise ValueError(f"Model không được hỗ trợ: '{name}'. Chọn một trong: vit, resnet.")


__all__ = [
    "SmallViT",
    "CIFARResNet18",
    "build_cifar_resnet18_10m",
    "build_model",
    "count_parameters",
]
