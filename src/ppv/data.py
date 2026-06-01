from __future__ import annotations


import pandas as pd


def load_dataset(path, features, target, id_column="ID"):

    df = pd.read_csv(path)

    missing = [c for c in features + [target] if c not in df.columns]

    if missing:

        raise ValueError(f"Missing columns in {path}: {missing}")


    if id_column not in df.columns:

        df[id_column] = [i + 1 for i in range(len(df))]


    df = df[[id_column] + features + [target]].dropna().reset_index(drop=True)

    return df
