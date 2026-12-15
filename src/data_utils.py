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
        "train_per_class": 500,
        "val_per_class": 50,
    },
}

CIFAR100_MEAN = DATASET_CONFIGS["cifar100"]["mean"]
CIFAR100_STD = DATASET_CONFIGS["cifar100"]["std"]


def get_dataset_config(dataset: str) -> dict:
    assert dataset in DATASET_CONFIGS, (
        f"Dataset '{dataset}' không được hỗ trợ. Chọn: {list(DATASET_CONFIGS.keys())}"
    )
    return DATASET_CONFIGS[dataset]


class ToRGB:
    def __call__(self, img):
        return img.convert("RGB")

    def __repr__(self):
        return "ToRGB()"


def get_transforms(img_size: int, mean: tuple, std: tuple, aug_type: str = "basic"):
    assert aug_type in ("basic", "strong"), "aug_type phải là 'basic' hoặc 'strong'"
    pad = img_size // 8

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


def ensure_stratified_splits(
    targets,
    num_classes: int,
    train_per_class: int,
    val_per_class: int,
    splits_dir: str,
    seed: int = 42,
):
    targets = np.asarray(targets)
    if (targets.ndim != 1 or not np.issubdtype(targets.dtype, np.integer)
            or targets.size == 0 or targets.min() < 0 or targets.max() >= num_classes):
        raise ValueError("targets must be a non-empty 1D array of valid class indices")

    paths = {
        "val": os.path.join(splits_dir, "val_idx.npy"),
        100:   os.path.join(splits_dir, "train_idx_100.npy"),
        50:    os.path.join(splits_dir, "train_idx_50.npy"),
        10:    os.path.join(splits_dir, "train_idx_10.npy"),
    }
    existing = {key: os.path.exists(path) for key, path in paths.items()}
    if any(existing.values()):
        missing = [path for key, path in paths.items() if not existing[key]]
        if missing:
            raise FileNotFoundError(
                "Shared split set is incomplete; refusing to replace existing files. "
                f"Missing: {missing}"
            )

        indices = {key: np.load(path, allow_pickle=False) for key, path in paths.items()}
        for key, values in indices.items():
            if (values.ndim != 1 or not np.issubdtype(values.dtype, np.integer)
                    or values.size == 0 or values.min() < 0 or values.max() >= targets.size
                    or np.unique(values).size != values.size):
                raise ValueError(f"Invalid split indices in {paths[key]}")

        remaining = train_per_class - val_per_class
        expected_per_class = {
            "val": val_per_class,
            100: remaining,
            50: remaining // 2,
            10: remaining // 10,
        }
        for key, values in indices.items():
            counts = np.bincount(targets[values], minlength=num_classes)
            if not np.all(counts == expected_per_class[key]):
                raise ValueError(
                    f"Shared split {paths[key]} has unexpected per-class counts; "
                    "refusing to regenerate it."
                )
        if not set(indices[10]).issubset(indices[50]) or not set(indices[50]).issubset(indices[100]):
            raise ValueError("Shared train splits must be nested: 10% <= 50% <= 100%")
        if np.intersect1d(indices[100], indices["val"]).size:
            raise ValueError("Shared train and validation splits overlap")
        return paths

    os.makedirs(splits_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    remaining = train_per_class - val_per_class
    t50_per_cls = remaining // 2
    t10_per_cls = remaining // 10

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

    print(f"[Splits] Created splits at {splits_dir}:")
    for k, p in paths.items():
        print(f"  {k:>4}: {len(np.load(p)):,} images")
    return paths


def setup_tinyimagenet_val(data_dir: str = "data"):
    tin_dir = os.path.join(data_dir, "tiny-imagenet-200")
    val_dir = os.path.join(tin_dir, "val")
    images_dir = os.path.join(val_dir, "images")
    annot_file = os.path.join(val_dir, "val_annotations.txt")

    if not os.path.isdir(images_dir):
        return

    print("[Tiny-ImageNet] Reorganizing the val/ directory ...")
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

    if os.path.isdir(images_dir) and not os.listdir(images_dir):
        os.rmdir(images_dir)
    print("[Tiny-ImageNet] Finished reorganizing val/.")


def _load_tinyimagenet_datasets(data_dir, train_tf, eval_tf):
    tin_dir = os.path.join(data_dir, "tiny-imagenet-200")
    if not os.path.isdir(tin_dir):
        raise FileNotFoundError(
            f"Tiny-ImageNet không tìm thấy tại '{tin_dir}'.\n"
            f"Tải về: http://cs231n.stanford.edu/tiny-imagenet-200.zip\n"
            f"Giải nén vào thư mục '{data_dir}/'."
        )

    setup_tinyimagenet_val(data_dir)

    train_dir = os.path.join(tin_dir, "train")
    val_dir = os.path.join(tin_dir, "val")

    full_train_aug = datasets.ImageFolder(train_dir, transform=train_tf)
    full_train_eval = datasets.ImageFolder(train_dir, transform=eval_tf)
    test_set = datasets.ImageFolder(val_dir, transform=eval_tf)

    return full_train_aug, full_train_eval, test_set


def get_data_loaders(
    dataset: str = "cifar100",
    ratio: int = 100,
    batch_size: int = 128,
    aug_type: str = "basic",
    data_dir: str = "data",
    num_workers: int = 2,
    seed: int = 42,
):
    assert dataset in DATASET_CONFIGS, f"Dataset '{dataset}' không hỗ trợ."
    assert ratio in (10, 50, 100), "ratio phải là 10, 50 hoặc 100"

    cfg = DATASET_CONFIGS[dataset]
    train_tf, eval_tf = get_transforms(cfg["img_size"], cfg["mean"], cfg["std"], aug_type)
    splits_dir = os.path.join(data_dir, "splits", dataset)

    if dataset == "cifar10":
        full_train_aug = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
        full_train_eval = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=eval_tf)
        test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=eval_tf)
    elif dataset == "cifar100":
        full_train_aug = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_tf)
        full_train_eval = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=eval_tf)
        test_set = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=eval_tf)
    else:
        full_train_aug, full_train_eval, test_set = _load_tinyimagenet_datasets(
            data_dir, train_tf, eval_tf
        )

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
    if dataset == "cifar10":
        return datasets.CIFAR10(root=data_dir, train=False, download=True).classes
    elif dataset == "cifar100":
        return datasets.CIFAR100(root=data_dir, train=False, download=True).classes
    else:
        tin_dir = os.path.join(data_dir, "tiny-imagenet-200")
        wnids_file = os.path.join(tin_dir, "wnids.txt")
        words_file = os.path.join(tin_dir, "words.txt")

        with open(wnids_file) as f:
            wnids = sorted([line.strip() for line in f if line.strip()])

        wnid_to_name = {}
        with open(words_file) as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 2:
                    wnid_to_name[parts[0]] = parts[1].split(",")[0].strip()

        return [wnid_to_name.get(w, w) for w in wnids]


def get_cifar100_loaders(**kwargs):
    return get_data_loaders(dataset="cifar100", **kwargs)


def get_cifar100_class_names(data_dir: str = "data"):
    return get_class_names("cifar100", data_dir)
