from __future__ import annotations


import argparse

import sys

from pathlib import Path


import yaml


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))


from src.ppv.evaluation import run_experiment


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--config", default="configs/paper_config.yaml")

    parser.add_argument("--outdir", default="results")

    args = parser.parse_args()


    with open(args.config, "r", encoding="utf-8") as f:

        config = yaml.safe_load(f)


    holdout, _ = run_experiment(config, args.outdir)

    print("\nHold-out metrics")

    print(holdout.to_string(index=False))


if __name__ == "__main__":

    main()
