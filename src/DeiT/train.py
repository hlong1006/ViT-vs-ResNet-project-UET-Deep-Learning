import argparse
import json
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "src.DeiT"

from .prepare_data import inspect_data, prepare_data
from .trainer import run_experiment, collect_results, get_output_paths, load_teacher
import torch


def parse_args(argv=None):
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Train DeiT")
    parser.add_argument("--dataset", required=True, choices=["cifar10", "cifar100", "tinyimagenet", "all"])
    parser.add_argument("--ratio", type=int, default=100, choices=[10, 50, 100])
    parser.add_argument("--data-source", type=Path, default=repo / "data",
                        help="Input root containing split .npy folders and image folders")
    parser.add_argument("--data-dir", type=Path, default=repo / "outputs" / "prepared_data",
                        help="Writable staging directory; original input is preserved")
    parser.add_argument("--output-dir", type=Path, default=repo / "outputs",
                        help="Output root containing checkpoints/, logs/ and tables/")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="0 works on Windows; use 2 on Kaggle if desired")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Two epochs of at most two batches; no test score")
    parser.add_argument("--overwrite", action="store_true", help="Explicitly replace an existing run; no resume")
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without copying or training")
    parser.add_argument("--archive", action="store_true", help="Zip this model's outputs after training")
    parser.add_argument("--teacher-dir", type=Path, default=repo / "outputs" / "checkpoints")
    parser.add_argument("--teacher-path", type=Path, help="Explicit teacher for one dataset only")
    parser.add_argument("--alpha", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0 or args.lr <= 0 or args.weight_decay < 0:
        parser.error("Invalid training hyperparameters")
    if not args.smoke and not 0 <= args.warmup_epochs <= args.epochs:
        parser.error("warmup-epochs must be between 0 and epochs")
    if not 0 <= args.alpha <= 1:
        parser.error("alpha must be between 0 and 1")
    if args.teacher_path and args.dataset == "all":
        parser.error("Use --teacher-dir with --dataset all")
    return args


def main(argv=None):
    args = parse_args(argv)
    datasets = ["cifar10", "cifar100", "tinyimagenet"] if args.dataset == "all" else [args.dataset]
    plans = []
    for dataset in datasets:
        images, splits = inspect_data(args.data_source, dataset)
        teacher_path = args.teacher_path or args.teacher_dir / f"resnet_{dataset}_{args.ratio}_best.pth"
        teacher = load_teacher(teacher_path, dataset, args.ratio, torch.device("cpu"))
        del teacher
        print(f"Teacher validated: {teacher_path}")
        print(f"{dataset}: images={images}; splits={splits}")
        checkpoint, log = get_output_paths(
            args.output_dir, dataset, args.ratio, args.seed, args.smoke
        )
        if not args.check_only and not args.overwrite and (checkpoint.exists() or log.exists()):
            raise FileExistsError(
                f"Run exists for {dataset} ({args.ratio}%). Use another output-dir or --overwrite."
            )
        plans.append((dataset, teacher_path))
    if args.check_only:
        print("Inputs validated. No images copied and no training started.")
        return
    for dataset, teacher_path in plans:
        prepared = prepare_data(args.data_source, args.data_dir, dataset)
        result = run_experiment(
            "deit", dataset, args.ratio,
            epochs=2 if args.smoke else args.epochs,
            warmup_epochs=1 if args.smoke else args.warmup_epochs,
            batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay,
            seed=args.seed, num_workers=args.num_workers, data_dir=str(prepared),
            output_dir=str(args.output_dir), use_amp=not args.no_amp,
            smoke=args.smoke, overwrite=args.overwrite,
            teacher_path=str(teacher_path), alpha=args.alpha,
        )
        print(json.dumps(result, indent=2))
    results = collect_results(args.output_dir)
    if not results.empty:
        results = results[results["model"] == "deit"].sort_values(["dataset", "ratio", "seed"])
        print(results[["dataset", "ratio", "seed", "test_top1", "test_top5"]].to_string(index=False))
        print(f"Summaries: {args.output_dir / 'tables'}")
    if args.archive:
        archive = args.output_dir / "deit_results.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for folder, pattern in (("checkpoints", "deit_*"), ("logs", "deit_*"),
                                    ("tables", "deit_*_scaling_summary.csv")):
                for path in (args.output_dir / folder).glob(pattern):
                    zf.write(path, path.relative_to(args.output_dir))
        print(f"Archive: {archive}")


if __name__ == "__main__":
    main()
