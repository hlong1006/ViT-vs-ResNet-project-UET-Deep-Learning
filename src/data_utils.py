"""
Data utilities hỗ trợ 3 dataset: CIFAR-10, CIFAR-100, Tiny-ImageNet (64×64).
Mỗi dataset dùng Stratified Split cố định (seed=42), lưu index vào data/splits/{dataset}/.

[TV2] Sở hữu file này — TV1 mở rộng thêm multi-dataset support.
"""

import os
import shutil
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms




DATASET_CONFIGS = {
    "cifar10": {
        "num_classes": 10,
        "img_size": 32,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "train_per_class": 5000,   
        "val_per_class": 500,      
    },
    "cifar100": {
        "num_classes": 100,
        "img_size": 32,
        "mean": (0.5071, 0.4867, 0.4408),
        "std": (0.2675, 0.2565, 0.2761),
        "train_per_class": 500,
        "val_per_class": 50,
    },
    "tinyimagenet": {
        "num_classes": 200,
        "img_size": 64,
        "mean": (0.4802, 0.4481, 0.3975),
        "std": (0.2770, 0.2691, 0.2821),
        "train_per_class": 500,    # Tiny-ImageNet train: 500 ảnh/lớp
        "val_per_class": 50,
    },
}


def get_dataset_config(dataset: str) -> dict:
    """Trả về cấu hình cho dataset đã đăng ký."""
    assert dataset in DATASET_CONFIGS, (
        f"Dataset '{dataset}' không được hỗ trợ. Chọn: {list(DATASET_CONFIGS.keys())}"
    )
    return DATASET_CONFIGS[dataset]


# ========================= TRANSFORMS =========================

class ToRGB:
    """Chuyển ảnh sang RGB (xử lý ảnh grayscale trong Tiny-ImageNet)."""
    def __call__(self, img):
        return img.convert("RGB")

    def __repr__(self):
        return "ToRGB()"


def get_transforms(img_size: int, mean: tuple, std: tuple, aug_type: str = "basic"):
    """
    Trả về (train_transform, eval_transform).
    - basic : Dùng chung ViT và ResNet để so sánh công bằng.
    - strong: Dùng cho DeiT (thêm RandAugment + RandomErasing).
    """
    assert aug_type in ("basic", "strong"), "aug_type phải là 'basic' hoặc 'strong'"

    pad = img_size // 8  # 32→4, 64→8

    if aug_type == "basic":
        train_tf = transforms.Compose([
            ToRGB(),
            transforms.RandomCrop(img_size, padding=pad),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_tf = transforms.Compose([
            ToRGB(),
            transforms.RandomCrop(img_size, padding=pad),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
        ])

    eval_tf = transforms.Compose([
        ToRGB(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tf, eval_tf


# ========================= STRATIFIED SPLITS =========================

def ensure_stratified_splits(
    targets,
    num_classes: int,
    train_per_class: int,
    val_per_class: int,
    splits_dir: str,
    seed: int = 42,
):
    """
    Tách Stratified từ tập train gốc:
      - val_idx.npy       : val_per_class ảnh/lớp (tách biệt hoàn toàn với train)
      - train_idx_100.npy : (train_per_class - val_per_class) ảnh/lớp
      - train_idx_50.npy  : 50% của train_100 — tập con lồng nhau
      - train_idx_10.npy  : 10% của train_100 — tập con lồng nhau

    Các tập lồng nhau: 10% ⊂ 50% ⊂ 100%.
    """
    os.makedirs(splits_dir, exist_ok=True)
    paths = {
        "val": os.path.join(splits_dir, "val_idx.npy"),
        100:   os.path.join(splits_dir, "train_idx_100.npy"),
        50:    os.path.join(splits_dir, "train_idx_50.npy"),
        10:    os.path.join(splits_dir, "train_idx_10.npy"),
    }

    if all(os.path.exists(p) for p in paths.values()):
        return paths

    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)

    remaining = train_per_class - val_per_class  # Số ảnh/lớp cho train 100%
    t50_per_cls = remaining // 2                 # 50% của remaining
    t10_per_cls = remaining // 10                # 10% của remaining

    val_list, t100_list, t50_list, t10_list = [], [], [], []

    for cls in range(num_classes):
        cls_indices = np.where(targets == cls)[0]
        perm = rng.permutation(cls_indices)

        val_end = val_per_class
        t100_end = val_end + remaining

        val_list.append(perm[:val_end])
        t100_list.append(perm[val_end:t100_end])
        t50_list.append(perm[val_end:val_end + t50_per_cls])
        t10_list.append(perm[val_end:val_end + t10_per_cls])

    np.save(paths["val"], np.sort(np.concatenate(val_list)))
    np.save(paths[100],   np.sort(np.concatenate(t100_list)))
    np.save(paths[50],    np.sort(np.concatenate(t50_list)))
    np.save(paths[10],    np.sort(np.concatenate(t10_list)))

    print(f"[Splits] Tạo splits tại {splits_dir}:")
    for k, p in paths.items():
        print(f"  {k:>4}: {len(np.load(p)):,} ảnh")
    return paths


# ========================= TINY-IMAGENET SETUP =========================

def setup_tinyimagenet_val(data_dir: str = "data"):
    """
    Tổ chức lại thư mục val/ của Tiny-ImageNet cho ImageFolder.
    Mặc định val/ chứa tất cả ảnh trong images/ — cần tách ra class subdirectories.
    """
    tin_dir = os.path.join(data_dir, "tiny-imagenet-200")
    val_dir = os.path.join(tin_dir, "val")
    images_dir = os.path.join(val_dir, "images")
    annot_file = os.path.join(val_dir, "val_annotations.txt")

    if not os.path.isdir(images_dir):
        return  # Đã tổ chức lại rồi

    print("[Tiny-ImageNet] Đang tổ chức lại thư mục val/ ...")
    with open(annot_file, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            img_name, class_id = parts[0], parts[1]
            class_dir = os.path.join(val_dir, class_id)
            os.makedirs(class_dir, exist_ok=True)
            src = os.path.join(images_dir, img_name)
            dst = os.path.join(class_dir, img_name)
            if os.path.exists(src):
                shutil.move(src, dst)

    # Xóa thư mục images/ rỗng
    if os.path.isdir(images_dir) and not os.listdir(images_dir):
        os.rmdir(images_dir)
    print("[Tiny-ImageNet] Tổ chức lại val/ hoàn tất.")


def _load_tinyimagenet_datasets(data_dir, train_tf, eval_tf):
    """Load Tiny-ImageNet bằng ImageFolder. Official val → test."""
    tin_dir = os.path.join(data_dir, "tiny-imagenet-200")
    if not os.path.isdir(tin_dir):
        raise FileNotFoundError(
            f"Tiny-ImageNet không tìm thấy tại '{tin_dir}'.\n"
            f"Tải về: http://cs231n.stanford.edu/tiny-imagenet-200.zip\n"
            f"Giải nén vào thư mục '{data_dir}/'."
        )

    setup_tinyimagenet_val(data_dir)

    train_dir = os.path.join(tin_dir, "train")
    val_dir = os.path.join(tin_dir, "val")  # Dùng làm test set

    full_train_aug = datasets.ImageFolder(train_dir, transform=train_tf)
    full_train_eval = datasets.ImageFolder(train_dir, transform=eval_tf)
    test_set = datasets.ImageFolder(val_dir, transform=eval_tf)

    return full_train_aug, full_train_eval, test_set


# ========================= UNIFIED DATA LOADER =========================

def get_data_loaders(
    dataset: str = "cifar100",
    ratio: int = 100,
    batch_size: int = 128,
    aug_type: str = "basic",
    data_dir: str = "data",
    num_workers: int = 2,
    seed: int = 42,
):
    """
    Trả về (train_loader, val_loader, test_loader) cho dataset chỉ định ở mốc 10, 50 hoặc 100%.

    Hỗ trợ: 'cifar10', 'cifar100', 'tinyimagenet'.
    """
    assert dataset in DATASET_CONFIGS, f"Dataset '{dataset}' không hỗ trợ."
    assert ratio in (10, 50, 100), "ratio phải là 10, 50 hoặc 100"

    cfg = DATASET_CONFIGS[dataset]
    train_tf, eval_tf = get_transforms(cfg["img_size"], cfg["mean"], cfg["std"], aug_type)
    splits_dir = os.path.join(data_dir, "splits", dataset)
    alt_splits_dir = os.path.join(data_dir, dataset)
    if (
        not os.path.exists(os.path.join(splits_dir, "val_idx.npy"))
        and os.path.exists(os.path.join(alt_splits_dir, "val_idx.npy"))
    ):
        splits_dir = alt_splits_dir

    # ---- Load dataset gốc ----
    if dataset == "cifar10":
        full_train_aug = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
        full_train_eval = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=eval_tf)
        test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=eval_tf)
    elif dataset == "cifar100":
        full_train_aug = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_tf)
        full_train_eval = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=eval_tf)
        test_set = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=eval_tf)
    else:  # tinyimagenet
        full_train_aug, full_train_eval, test_set = _load_tinyimagenet_datasets(
            data_dir, train_tf, eval_tf
        )

    # ---- Stratified split ----
    targets = full_train_aug.targets
    paths = ensure_stratified_splits(
        targets,
        num_classes=cfg["num_classes"],
        train_per_class=cfg["train_per_class"],
        val_per_class=cfg["val_per_class"],
        splits_dir=splits_dir,
        seed=seed,
    )

    train_set = Subset(full_train_aug, np.load(paths[ratio]).tolist())
    val_set = Subset(full_train_eval, np.load(paths["val"]).tolist())

    # ---- DataLoader ----
    pin_mem = torch.cuda.is_available()
    use_persistent = num_workers > 0
    g = torch.Generator().manual_seed(seed)

    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_mem,
        persistent_workers=use_persistent, generator=g,
    )
    val_loader = DataLoader(
        val_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem,
        persistent_workers=use_persistent,
    )
    test_loader = DataLoader(
        test_set, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_mem,
        persistent_workers=use_persistent,
    )
    return train_loader, val_loader, test_loader


def get_class_names(dataset: str = "cifar100", data_dir: str = "data"):
    """Lấy tên các lớp cho trực quan hóa dự đoán và Attention Map."""
    if dataset == "cifar10":
        return datasets.CIFAR10(root=data_dir, train=False, download=True).classes
    elif dataset == "cifar100":
        return datasets.CIFAR100(root=data_dir, train=False, download=True).classes
    else:  # tinyimagenet
        tin_dir = os.path.join(data_dir, "tiny-imagenet-200")
        wnids_file = os.path.join(tin_dir, "wnids.txt")
        words_file = os.path.join(tin_dir, "words.txt")

        with open(wnids_file) as f:
            wnids = sorted([line.strip() for line in f])

        wnid_to_name = {}
        with open(words_file) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    wnid_to_name[parts[0]] = parts[1].split(",")[0].strip()

        return [wnid_to_name.get(w, w) for w in wnids]


# ========================= BACKWARD COMPATIBILITY =========================
# Các hàm cũ — giữ để TV2/TV3 không bị lỗi khi import

def get_cifar100_loaders(**kwargs):
    """Wrapper tương thích ngược. Dùng get_data_loaders('cifar100', ...) thay thế."""
    return get_data_loaders(dataset="cifar100", **kwargs)


def get_cifar100_class_names(data_dir: str = "data"):
    """Wrapper tương thích ngược. Dùng get_class_names('cifar100', ...) thay thế."""
    return get_class_names("cifar100", data_dir)


# ========================= SELF-TEST =========================

if __name__ == "__main__":
    print("=" * 70)
    print("KIỂM TRA DATA PIPELINE — 3 DATASET")
    print("=" * 70)

    for ds_name in ["cifar10", "cifar100"]:
        cfg = DATASET_CONFIGS[ds_name]
        print(f"\n{'─' * 50}")
        print(f"Dataset: {ds_name.upper()} | img_size={cfg['img_size']} | "
              f"num_classes={cfg['num_classes']}")
        print(f"{'─' * 50}")

        for r in (10, 50, 100):
            tr, va, te = get_data_loaders(
                dataset=ds_name, ratio=r, batch_size=128, num_workers=0
            )
            splits_dir = os.path.join("data", "splits", ds_name)
            idx_tr = np.load(os.path.join(splits_dir, f"train_idx_{r}.npy"))

            full_ds = (
                datasets.CIFAR10(root="data", train=True, download=False)
                if ds_name == "cifar10"
                else datasets.CIFAR100(root="data", train=True, download=False)
            )
            targets = np.asarray(full_ds.targets)
            counts = np.bincount(targets[idx_tr], minlength=cfg["num_classes"])

            print(
                f"  {r:3d}% | Train: {len(tr.dataset):6,} "
                f"(per cls: {counts.min()}/{counts.max()}) | "
                f"Val: {len(va.dataset):5,} | Test: {len(te.dataset):6,}"
            )

        # Kiểm tra tính chất disjoint & nested
        idx_val = set(np.load(os.path.join(splits_dir, "val_idx.npy")).tolist())
        idx_10 = set(np.load(os.path.join(splits_dir, "train_idx_10.npy")).tolist())
        idx_50 = set(np.load(os.path.join(splits_dir, "train_idx_50.npy")).tolist())
        idx_100 = set(np.load(os.path.join(splits_dir, "train_idx_100.npy")).tolist())

        assert len(idx_val & idx_100) == 0, "Val bị trùng với Train!"
        assert idx_10.issubset(idx_50) and idx_50.issubset(idx_100), "10% ⊂ 50% ⊂ 100% bị lỗi!"
        print(f"  ✅ Disjoint & Nested Split Check: OK")

        # Kiểm tra shape batch
        imgs, lbls = next(iter(tr))
        print(f"  ✅ Batch shape: images={list(imgs.shape)}, labels={list(lbls.shape)}")

    # Tiny-ImageNet: chỉ test nếu đã tải về
    tin_dir = os.path.join("data", "tiny-imagenet-200")
    if os.path.isdir(tin_dir):
        cfg = DATASET_CONFIGS["tinyimagenet"]
        print(f"\n{'─' * 50}")
        print(f"Dataset: TINYIMAGENET | img_size={cfg['img_size']} | "
              f"num_classes={cfg['num_classes']}")
        print(f"{'─' * 50}")

        for r in (10, 50, 100):
            tr, va, te = get_data_loaders(
                dataset="tinyimagenet", ratio=r, batch_size=128, num_workers=0
            )
            print(
                f"  {r:3d}% | Train: {len(tr.dataset):6,} | "
                f"Val: {len(va.dataset):5,} | Test: {len(te.dataset):6,}"
            )

        imgs, lbls = next(iter(tr))
        print(f"  ✅ Batch shape: images={list(imgs.shape)}, labels={list(lbls.shape)}")
    else:
        print(f"\n⚠️  Tiny-ImageNet chưa tải. Tải về và giải nén vào data/:")
        print(f"    http://cs231n.stanford.edu/tiny-imagenet-200.zip")

    print(f"\n{'=' * 70}")
    print("KIỂM TRA HOÀN TẤT")
    print(f"{'=' * 70}")