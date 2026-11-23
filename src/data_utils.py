import os
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def get_transforms(aug_type: str = "basic"):
    """
    - basic : Dùng chung ViT và ResNet để so sánh công bằng.
    - strong: Dùng cho DeiT (thêm RandAugment + RandomErasing).
    """
    assert aug_type in ("basic", "strong"), "aug_type phải là 'basic' hoặc 'strong'"

    if aug_type == "basic":
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ])
    else:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
        ])

    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
    ])
    return train_tf, eval_tf


def ensure_stratified_splits(
    targets,
    splits_dir: str = "data/splits",
    seed: int = 42,
):
    """
    Tách Stratified từ 50,000 ảnh gốc (500 ảnh/lớp):
      - val_idx.npy       : 5,000 ảnh  (50 ảnh/lớp)  - tách biệt hoàn toàn với train
      - train_idx_100.npy : 45,000 ảnh (450 ảnh/lớp)
      - train_idx_50.npy  : 22,500 ảnh (225 ảnh/lớp) - tập con của 100%
      - train_idx_10.npy  : 4,500 ảnh  (45 ảnh/lớp)  - tập con của 50%
    """
    os.makedirs(splits_dir, exist_ok=True)
    paths = {
        "val": os.path.join(splits_dir, "val_idx.npy"),
        100: os.path.join(splits_dir, "train_idx_100.npy"),
        50: os.path.join(splits_dir, "train_idx_50.npy"),
        10: os.path.join(splits_dir, "train_idx_10.npy"),
    }

    if all(os.path.exists(p) for p in paths.values()):
        return paths

    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    val_list, t100_list, t50_list, t10_list = [], [], [], []

    for cls in range(100):
        cls_indices = np.where(targets == cls)[0]
        perm = rng.permutation(cls_indices)
        val_list.append(perm[:50])        # 50 ảnh/lớp -> 5,000 Val
        t100_list.append(perm[50:])       # 450 ảnh/lớp -> 45,000 Train 100%
        t50_list.append(perm[50:275])     # 225 ảnh/lớp -> 22,500 Train 50%
        t10_list.append(perm[50:95])      # 45 ảnh/lớp  -> 4,500 Train 10%

    np.save(paths["val"], np.sort(np.concatenate(val_list)))
    np.save(paths[100], np.sort(np.concatenate(t100_list)))
    np.save(paths[50], np.sort(np.concatenate(t50_list)))
    np.save(paths[10], np.sort(np.concatenate(t10_list)))
    return paths


def get_cifar100_loaders(
    ratio: int = 100,
    batch_size: int = 128,
    aug_type: str = "basic",
    data_dir: str = "data",
    splits_dir: str = "data/splits",
    num_workers: int = 2,
    seed: int = 42,
):
    """Trả về (train_loader, val_loader, test_loader) cho CIFAR-100 ở mốc 10, 50 hoặc 100%."""
    assert ratio in (10, 50, 100), "ratio phải là 10, 50 hoặc 100"
    train_tf, eval_tf = get_transforms(aug_type)

    # Tách riêng transform: Train dùng augmentation, Val và Test chỉ dùng Normalize
    full_train_aug = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_tf)
    full_train_eval = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=eval_tf)

    paths = ensure_stratified_splits(full_train_aug.targets, splits_dir=splits_dir, seed=seed)

    train_set = Subset(full_train_aug, np.load(paths[ratio]).tolist())
    val_set = Subset(full_train_eval, np.load(paths["val"]).tolist())

    pin_mem = torch.cuda.is_available()
    use_persistent = num_workers > 0
    g = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=use_persistent,
        generator=g,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=use_persistent,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
        persistent_workers=use_persistent,
    )
    return train_loader, val_loader, test_loader


def get_cifar100_class_names(data_dir: str = "data"):
    """Hàm phụ lấy tên 100 lớp khi trực quan hóa dự đoán và Attention Map."""
    ds = datasets.CIFAR100(root=data_dir, train=False, download=True)
    return ds.classes


if __name__ == "__main__":
    full_ds = datasets.CIFAR100(root="data", train=True, download=True)
    targets = np.asarray(full_ds.targets)

    for r in (10, 50, 100):
        tr_loader, val_loader, te_loader = get_cifar100_loaders(ratio=r, batch_size=128, num_workers=0)
        idx_tr = np.load(f"data/splits/train_idx_{r}.npy")
        counts = np.bincount(targets[idx_tr], minlength=100)
        print(
            f"Ratio {r:3d}% | Train: {len(tr_loader.dataset):5d} (per cls: {counts.min()}/{counts.max()}) | "
            f"Val: {len(val_loader.dataset):4d} | Test: {len(te_loader.dataset):5d}"
        )

    idx_val = set(np.load("data/splits/val_idx.npy").tolist())
    idx_10 = set(np.load("data/splits/train_idx_10.npy").tolist())
    idx_50 = set(np.load("data/splits/train_idx_50.npy").tolist())
    idx_100 = set(np.load("data/splits/train_idx_100.npy").tolist())

    assert len(idx_val & idx_100) == 0, "Rò rỉ dữ liệu: Val bị trùng với Train!"
    assert len(idx_val | idx_100) == 50000, "Tổng Val + Train 100% phải bằng 50,000!"
    assert idx_10.issubset(idx_50) and idx_50.issubset(idx_100), "Tập 10% ⊂ 50% ⊂ 100% bị lỗi"
    print("Disjoint & Nested Split Check: OK")