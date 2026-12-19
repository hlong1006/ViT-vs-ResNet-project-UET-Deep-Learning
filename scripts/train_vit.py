import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Train SmallViT from scratch (all ratios + 6 ablations).")
    parser.add_argument("--smoke", action="store_true", help="Quick dummy run on CIFAR-100 (100%)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    py = sys.executable
    if args.smoke:
        cmds = [[py, "-m", "src.ViT.train", "--dataset", "cifar100", "--ratio", "100", "--dummy"]]
    else:
        cmds = []
        for ds in ("cifar10", "cifar100", "tinyimagenet"):
            for r in ("10", "50", "100"):
                cmds.append([py, "-m", "src.ViT.train", "--dataset", ds, "--ratio", r])
        for preset in ("conv_stem", "ps2", "ps8", "no_pos", "shallow_wide", "deep_narrow"):
            cmds.append([py, "-m", "src.ViT.ablation", "--dataset", "cifar100", "--ratio", "100", "--preset", preset])

    for i, cmd in enumerate(cmds, 1):
        print(f"[{i}/{len(cmds)}] {' '.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
