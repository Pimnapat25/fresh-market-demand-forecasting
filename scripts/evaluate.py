"""Evaluate: python scripts/evaluate.py --config configs/problem1.yaml [--dry-run]"""

from __future__ import annotations

import argparse

from demand_fc.config import load_config
from demand_fc.pipeline import run_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true", help="synthetic data, fast models")
    args = parser.parse_args()
    results = run_evaluate(load_config(args.config), dry_run=args.dry_run)
    print(f"{'model':<40} {'MAE':>10} {'MAE (post)':>12}")
    for name, r in sorted(results.items(), key=lambda kv: kv[1]["mae"]):
        print(f"{name:<40} {r['mae']:>10.4f} {r['mae_postprocessed']:>12.4f}")


if __name__ == "__main__":
    main()
