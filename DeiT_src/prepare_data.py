"""Validate/copy the project's uploaded image + split layout to writable storage."""
import json
import shutil
from pathlib import Path
import numpy as np

FOLDERS = {"cifar10": "cifar-10-batches-py", "cifar100": "cifar-100-python",
           "tinyimagenet": "tiny-imagenet-200"}
SPLITS = ("train_idx_10.npy", "train_idx_50.npy", "train_idx_100.npy", "val_idx.npy")


def inspect_data(source_root, dataset):
    """Accept uploaded layout or already prepared torchvision layout."""
    root = Path(source_root).resolve()
    if dataset not in FOLDERS:
        raise ValueError(f"Unknown dataset: {dataset}")
    image_options = [root / "splits" / FOLDERS[dataset], root / FOLDERS[dataset]]
    split_options = [root / dataset, root / "splits" / dataset]
    images = [p for p in image_options if p.is_dir()]
    splits = [p for p in split_options if all((p / n).is_file() for n in SPLITS)]
    if len(images) != 1 or len(splits) != 1:
        raise FileNotFoundError(
            f"Expected exactly one image folder and split folder for {dataset}. "
            f"Image candidates: {image_options}; split candidates: {split_options}. "
            "The .npy files contain indices, not images.")
    image_dir, split_dir = images[0], splits[0]
    required = ({"cifar10": [f"data_batch_{i}" for i in range(1, 6)] + ["test_batch", "batches.meta"],
                 "cifar100": ["train", "test", "meta"]}.get(dataset))
    if required:
        for name in required:
            if not (image_dir / name).is_file():
                raise FileNotFoundError(image_dir / name)
    else:
        for name in ("train", "val"):
            if not (image_dir / name).is_dir():
                raise FileNotFoundError(image_dir / name)
        if (image_dir / "val" / "images").is_dir() and not (image_dir / "val" / "val_annotations.txt").is_file():
            raise FileNotFoundError(image_dir / "val" / "val_annotations.txt")
    limit = 100000 if dataset == "tinyimagenet" else 50000
    indices = {}
    for name in SPLITS:
        values = np.load(split_dir / name, allow_pickle=False)
        if (values.ndim != 1 or not np.issubdtype(values.dtype, np.integer)
                or len(values) == 0 or values.min() < 0 or values.max() >= limit
                or len(np.unique(values)) != len(values)):
            raise ValueError(f"Invalid split indices: {split_dir / name}")
        indices[name] = set(values.tolist())
    if not indices[SPLITS[0]] <= indices[SPLITS[1]] <= indices[SPLITS[2]]:
        raise ValueError("Train splits must be nested: 10% <= 50% <= 100%")
    if indices[SPLITS[2]] & indices[SPLITS[3]]:
        raise ValueError("Train and validation overlap")
    return image_dir, split_dir


def prepare_data(source_root, data_dir, dataset):
    images, splits = inspect_data(source_root, dataset)
    root = Path(data_dir).resolve()
    destination = root / FOLDERS[dataset]
    target_splits = root / "splits" / dataset
    # Validate before any large copy. Never overwrite a different split.
    for name in SPLITS:
        target = target_splits / name
        if target.exists() and target.read_bytes() != (splits / name).read_bytes():
            raise ValueError(f"Different existing split: {target}. Choose a new --data-dir.")
    if destination != images:
        if destination.is_relative_to(images) or images.is_relative_to(destination):
            raise ValueError("Source and destination image folders must not contain one another")
        marker = root / f".{dataset}_source.json"
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8"))["source"] != str(images):
            raise ValueError("Image source changed. Choose a new --data-dir.")
        if destination.exists() and not marker.exists():
            raise FileExistsError(f"Unverified image destination: {destination}. Choose a new --data-dir.")
        if not marker.exists() or not destination.is_dir():
            print(f"Copy images: {images} -> {destination}", flush=True)
            root.mkdir(parents=True, exist_ok=True)
            # If copying fails, remove no data; the next run asks for a fresh directory.
            shutil.copytree(images, destination, dirs_exist_ok=True)
            marker.write_text(json.dumps({"source": str(images)}), encoding="utf-8")
    target_splits.mkdir(parents=True, exist_ok=True)
    for name in SPLITS:
        if not (target_splits / name).exists():
            shutil.copy2(splits / name, target_splits / name)
    print(f"Using split: {splits}", flush=True)
    return root
