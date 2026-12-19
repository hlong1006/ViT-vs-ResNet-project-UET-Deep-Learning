import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Train Swin Transformer from scratch on all 3 datasets (100%).")
    parser.add_argument("--smoke", action="store_true", help="Quick smoke test on CIFAR-100 (100%)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    args = parser.parse_args()

    py = sys.executable
    if args.smoke:
        cmds = [[py, "-m", "src.Swin.train", "--dataset", "cifar100", "--ratio", "100", "--smoke"]]
    else:
        cmds = [[py, "-m", "src.Swin.train", "--dataset", "all", "--ratio", "100"]]

    for i, cmd in enumerate(cmds, 1):
        print(f"[{i}/{len(cmds)}] {' '.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
