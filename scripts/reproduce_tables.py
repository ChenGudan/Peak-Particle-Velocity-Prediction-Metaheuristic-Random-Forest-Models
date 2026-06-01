from __future__ import annotations


import argparse

from pathlib import Path

import pandas as pd


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--results-dir", default="results")

    args = parser.parse_args()


    results_dir = Path(args.results_dir)

    holdout = pd.read_csv(results_dir / "holdout_metrics.csv")


    table = holdout[["model", "test_R2", "test_RMSE", "test_MAE", "test_MAPE"]]

    table = table.sort_values("test_R2", ascending=False)

    table.to_csv(results_dir / "table_holdout_model_comparison.csv", index=False)

    print(table.to_string(index=False))


if __name__ == "__main__":

    main()
