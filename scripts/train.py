"""Train: python scripts/train.py --config configs/problem1.yaml [--dry-run] [--full]"""

from __future__ import annotations

import argparse

from demand_fc.config import load_config
from demand_fc.pipeline import run_train


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="synthetic data, fast models")
    parser.add_argument("--full", action="store_true", help="train on all days (no holdout)")
    args = parser.parse_args()
    board = run_train(load_config(args.config), dry_run=args.dry_run, full=args.full)
    print(board)


if __name__ == "__main__":
    main()
