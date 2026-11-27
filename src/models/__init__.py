from src.models.vit import SmallViT, count_parameters
from src.models.deit import SmallDeiT
from src.models.resnet import CIFARResNet18, build_cifar_resnet18_10m


def build_model(name: str, num_classes: int = 100, **kwargs):
    """Hàm dựng model dùng chung cho cả nhóm: 'vit', 'deit', 'resnet' / 'resnet18'."""
    key = name.lower().strip()
    if key == "vit":
        return SmallViT(num_classes=num_classes, **kwargs)
    if key == "deit":
        return SmallDeiT(num_classes=num_classes, **kwargs)
    if key in ("resnet", "resnet18", "cifar_resnet18"):
        base_width = kwargs.pop("base_width", 60)
        return build_cifar_resnet18_10m(num_classes=num_classes, base_width=base_width)
    raise ValueError(f"Model không được hỗ trợ: '{name}'. Chọn một trong: vit, deit, resnet.")


__all__ = [
    "SmallViT",
    "SmallDeiT",
    "CIFARResNet18",
    "build_cifar_resnet18_10m",
    "build_model",
    "count_parameters",
]
