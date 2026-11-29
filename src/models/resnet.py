import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Residual BasicBlock cho CIFAR-ResNet."""
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes, self.expansion * planes,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class CIFARResNet18(nn.Module):
    """
    ResNet tùy chỉnh cho ảnh nhỏ 32x32 / 64x64, hỗ trợ Ablation:
    - stem_type:
        * 'cifar'    (mặc định): Conv 3x3 (s=1, p=1) + BN + ReLU (giữ nguyên độ phân giải)
        * 'imagenet'           : Conv 7x7 (s=2, p=3) + BN + ReLU + MaxPool 3x3 (s=2, p=1)
        * 'patchify'           : Conv 4x4 (s=4, p=0) + BN + ReLU (cắt patch không chồng lấn kiểu ViT)
    - layers: số BasicBlock ở 4 stage, mặc định (2, 2, 2, 2) là ResNet-18.
    - base_width: độ rộng cơ sở, mặc định 60 (~9.87M params trên CIFAR-100).
    """
    def __init__(
        self,
        base_width: int = 60,
        num_classes: int = 100,
        layers: tuple = (2, 2, 2, 2),
        stem_type: str = "cifar",
    ):
        super().__init__()
        assert stem_type in ("cifar", "imagenet", "patchify"), (
            f"stem_type phải là 'cifar', 'imagenet' hoặc 'patchify', nhận '{stem_type}'"
        )
        assert len(layers) == 4, "layers phải có đúng 4 phần tử cho 4 stage"

        self.stem_type = stem_type
        self.in_planes = base_width

        if stem_type == "cifar":
            self.conv1 = nn.Conv2d(
                3, base_width, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(base_width)
            self.maxpool = nn.Identity()
        elif stem_type == "imagenet":
            self.conv1 = nn.Conv2d(
                3, base_width, kernel_size=7, stride=2, padding=3, bias=False
            )
            self.bn1 = nn.BatchNorm2d(base_width)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        else:  # patchify (kiểu ViT P=4 không chồng lấn)
            self.conv1 = nn.Conv2d(
                3, base_width, kernel_size=4, stride=4, padding=0, bias=False
            )
            self.bn1 = nn.BatchNorm2d(base_width)
            self.maxpool = nn.Identity()

        self.layer1 = self._make_layer(base_width, num_blocks=layers[0], stride=1)
        self.layer2 = self._make_layer(base_width * 2, num_blocks=layers[1], stride=2)
        self.layer3 = self._make_layer(base_width * 4, num_blocks=layers[2], stride=2)
        self.layer4 = self._make_layer(base_width * 8, num_blocks=layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_width * 8 * BasicBlock.expansion, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.fc(out)


def build_cifar_resnet18_10m(
    num_classes: int = 100,
    base_width: int = 60,
    layers: tuple = (2, 2, 2, 2),
    stem_type: str = "cifar",
) -> CIFARResNet18:
    """Hàm dựng CIFARResNet (mặc định ResNet-18, base_width=60, stem='cifar' -> ~9.87M params)."""
    return CIFARResNet18(
        base_width=base_width,
        num_classes=num_classes,
        layers=layers,
        stem_type=stem_type,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    configs = [
        ("baseline_cifar_w60_d18", 60, (2, 2, 2, 2), "cifar"),
        ("stem_imagenet_w60_d18", 60, (2, 2, 2, 2), "imagenet"),
        ("stem_patchify_w60_d18", 60, (2, 2, 2, 2), "patchify"),
        ("width_narrow_w32_d18", 32, (2, 2, 2, 2), "cifar"),
        ("width_wide_w96_d18", 96, (2, 2, 2, 2), "cifar"),
        ("depth_shallow_w60_d10", 60, (1, 1, 1, 1), "cifar"),
        ("depth_deep_w44_d34_10m", 44, (3, 4, 6, 3), "cifar"),
        ("depth_deep_w60_d34", 60, (3, 4, 6, 3), "cifar"),
    ]
    x = torch.randn(2, 3, 32, 32)
    for name, w, ly, st in configs:
        m = build_cifar_resnet18_10m(num_classes=100, base_width=w, layers=ly, stem_type=st)
        y = m(x)
        n = count_parameters(m)
        print(f"{name:24s} | params={n:10,} ({n/1e6:5.2f}M) | out={tuple(y.shape)}")
