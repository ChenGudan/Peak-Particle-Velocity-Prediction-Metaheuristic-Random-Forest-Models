from __future__ import annotations


import json

from pathlib import Path


import numpy as np

import pandas as pd

from joblib import dump

from sklearn.model_selection import RepeatedKFold, train_test_split


from .data import load_dataset

from .metrics import regression_metrics

from .preprocessing import Preprocessor

from .training import train_model


def fit_preprocessor(x_train_raw, y_train_raw, config):

    pre_cfg = config["preprocessing"]

    pre = Preprocessor(x_scaler=pre_cfg["x_scaler"], y_scaler=pre_cfg["y_scaler"])

    pre.fit(x_train_raw, y_train_raw)

    return pre


def split_data(df, config):

    data_cfg = config["data"]

    split_cfg = config["split"]


    train_df, test_df = train_test_split(

        df,

        test_size=split_cfg["test_size"],

        random_state=split_cfg["random_state"],

        shuffle=True,

    )

    train_df = train_df.reset_index(drop=True)

    test_df = test_df.reset_index(drop=True)


    return train_df, test_df


def evaluate_holdout(train_df, test_df, model_name, config, outdir):

    data_cfg = config["data"]

    features = data_cfg["features"]

    target = data_cfg["target"]

    id_col = data_cfg["id_column"]

    random_state = config["split"]["random_state"]

    n_jobs = config["runtime"]["n_jobs"]


    x_train_raw = train_df[features].values

    y_train_raw = train_df[target].values

    x_test_raw = test_df[features].values

    y_test_raw = test_df[target].values


    pre = fit_preprocessor(x_train_raw, y_train_raw, config)

    x_train = pre.transform_x(x_train_raw)

    y_train = pre.transform_y(y_train_raw)

    x_test = pre.transform_x(x_test_raw)


    model, params, fitness = train_model(

        model_name, x_train, y_train, config, random_state, n_jobs

    )


    pred_train = pre.inverse_y(model.predict(x_train))

    pred_test = pre.inverse_y(model.predict(x_test))


    train_metrics = regression_metrics(y_train_raw, pred_train)

    test_metrics = regression_metrics(y_test_raw, pred_test)


    pred_df = test_df[[id_col] + features + [target]].copy()

    pred_df["PPV_pred"] = pred_test

    pred_df["abs_error"] = np.abs(pred_df[target].values - pred_test)

    pred_df.to_csv(outdir / f"predictions_{model_name.replace('-', '_')}.csv", index=False)


    dump(model, outdir / "models" / f"{model_name.replace('-', '_')}.joblib")


    return {

        "model": model_name,

        "fitness_MAE_scaled": fitness,

        **{f"train_{k}": v for k, v in train_metrics.items()},

        **{f"test_{k}": v for k, v in test_metrics.items()},

    }, params


def evaluate_nested_cv_on_training_subset(train_df, model_name, config, outdir):

    data_cfg = config["data"]

    val_cfg = config["validation"]

    features = data_cfg["features"]

    target = data_cfg["target"]

    id_col = data_cfg["id_column"]

    n_jobs = config["runtime"]["n_jobs"]


    x_all = train_df[features].values

    y_all = train_df[target].values

    ids = train_df[id_col].tolist()


    outer = RepeatedKFold(

        n_splits=val_cfg["outer_splits"],

        n_repeats=val_cfg["outer_repeats"],

        random_state=val_cfg["random_state"],

    )


    fold_metrics = []

    fold_predictions = []

    fold_indices = []

    best_params_by_fold = []


    for fold_id, (train_idx, val_idx) in enumerate(outer.split(x_all), start=1):

        x_train_raw = x_all[train_idx]

        y_train_raw = y_all[train_idx]

        x_val_raw = x_all[val_idx]

        y_val_raw = y_all[val_idx]


        fold_seed = val_cfg["random_state"] + fold_id


        pre = fit_preprocessor(x_train_raw, y_train_raw, config)

        x_train = pre.transform_x(x_train_raw)

        y_train = pre.transform_y(y_train_raw)

        x_val = pre.transform_x(x_val_raw)


        model, params, fitness = train_model(

            model_name, x_train, y_train, config, fold_seed, n_jobs

        )


        pred_val = pre.inverse_y(model.predict(x_val))

        metrics = regression_metrics(y_val_raw, pred_val)


        fold_metrics.append({

            "model": model_name,

            "fold_id": fold_id,

            "n_train": len(train_idx),

            "n_validation": len(val_idx),

            "fitness_MAE_scaled": fitness,

            **metrics,

        })

        best_params_by_fold.append({

            "model": model_name,

            "fold_id": fold_id,

            "best_params": params,

        })


        for idx in train_idx:

            fold_indices.append({

                "model": model_name,

                "fold_id": fold_id,

                id_col: ids[idx],

                "training_subset_row_index": int(idx),

                "role": "outer_train",

            })

        for local_pos, idx in enumerate(val_idx):

            fold_indices.append({

                "model": model_name,

                "fold_id": fold_id,

                id_col: ids[idx],

                "training_subset_row_index": int(idx),

                "role": "outer_validation",

            })

            fold_predictions.append({

                "model": model_name,

                "fold_id": fold_id,

                id_col: ids[idx],

                "training_subset_row_index": int(idx),

                "PPV_true": float(y_all[idx]),

                "PPV_pred": float(pred_val[local_pos]),

                "abs_error": float(abs(y_all[idx] - pred_val[local_pos])),

            })


        print(

            f"[nested/train subset] {model_name} fold={fold_id} "

            f"R2={metrics['R2']:.5f} RMSE={metrics['RMSE']:.5f} "

            f"MAE={metrics['MAE']:.5f} MAPE={metrics['MAPE']:.2f}",

            flush=True,

        )


    nested_dir = outdir / "nested_cv"

    nested_dir.mkdir(exist_ok=True)


    safe_name = model_name.replace("-", "_")


    pd.DataFrame(fold_metrics).to_csv(nested_dir / f"{safe_name}_fold_metrics.csv", index=False)

    pd.DataFrame(fold_predictions).to_csv(nested_dir / f"{safe_name}_fold_predictions.csv", index=False)

    pd.DataFrame(fold_indices).to_csv(nested_dir / f"{safe_name}_fold_indices.csv", index=False)


    with open(nested_dir / f"{safe_name}_best_params_by_fold.json", "w", encoding="utf-8") as f:

        json.dump(best_params_by_fold, f, ensure_ascii=False, indent=2, default=str)


    return pd.DataFrame(fold_metrics)


def run_experiment(config, outdir):

    outdir = Path(outdir)

    outdir.mkdir(parents=True, exist_ok=True)

    (outdir / "models").mkdir(exist_ok=True)

    (outdir / "nested_cv").mkdir(exist_ok=True)


    data_cfg = config["data"]

    df = load_dataset(

        data_cfg["file"],

        features=data_cfg["features"],

        target=data_cfg["target"],

        id_column=data_cfg["id_column"],

    )


    train_df, test_df = split_data(df, config)


    split_index = pd.concat([

        pd.DataFrame({data_cfg["id_column"]: train_df[data_cfg["id_column"]], "split": "train"}),

        pd.DataFrame({data_cfg["id_column"]: test_df[data_cfg["id_column"]], "split": "test"}),

    ], ignore_index=True)

    split_index.to_csv(outdir / "split_index.csv", index=False)


    holdout_rows = []

    nested_rows = []

    holdout_params = {}


    for model_name in config["models"]:

        print(f"\n[holdout] {model_name}", flush=True)

        metrics, params = evaluate_holdout(train_df, test_df, model_name, config, outdir)

        holdout_rows.append(metrics)

        holdout_params[model_name] = params


        print(f"\n[nested CV within training subset] {model_name}", flush=True)

        fold_df = evaluate_nested_cv_on_training_subset(train_df, model_name, config, outdir)

        nested_rows.append(fold_df)


    holdout_df = pd.DataFrame(holdout_rows)

    holdout_df.to_csv(outdir / "holdout_metrics.csv", index=False)


    nested_all = pd.concat(nested_rows, ignore_index=True)

    nested_all.to_csv(outdir / "nested_cv" / "all_models_fold_metrics.csv", index=False)


    nested_summary = (

        nested_all.groupby("model")[["R2", "RMSE", "MAE", "MAPE"]]

        .agg(["mean", "std"])

    )

    nested_summary.to_csv(outdir / "nested_cv" / "nested_cv_summary_mean_std.csv")


    with open(outdir / "holdout_best_params.json", "w", encoding="utf-8") as f:

        json.dump(holdout_params, f, ensure_ascii=False, indent=2, default=str)


    with open(outdir / "run_config.json", "w", encoding="utf-8") as f:

        json.dump(config, f, ensure_ascii=False, indent=2, default=str)


    return holdout_df, nested_all
