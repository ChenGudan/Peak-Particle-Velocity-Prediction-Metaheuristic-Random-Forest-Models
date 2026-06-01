from __future__ import annotations


import importlib

import numpy as np

from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import mean_absolute_error

from sklearn.model_selection import KFold


from .model_builders import (

    dt_params_from_vector,

    make_dt,

    make_rf,

    make_xgboost,

    rf_params_from_vector,

    xgboost_params_from_vector,

)


def inner_cv_mae_for_builder(x, y, make_model, inner_splits, random_state):

    cv = KFold(n_splits=inner_splits, shuffle=True, random_state=random_state)

    values = []

    for train_idx, val_idx in cv.split(x):

        model = make_model()

        model.fit(x[train_idx], y[train_idx])

        pred = model.predict(x[val_idx])

        values.append(mean_absolute_error(y[val_idx], pred))

    return float(np.mean(values))


def train_unoptimized_rf(x_train, y_train, config, random_state, n_jobs):

    params = config["rf_baseline"].copy()

    model = RandomForestRegressor(random_state=random_state, n_jobs=n_jobs, **params)

    model.fit(x_train, y_train)

    return model, params, None


def _optimizer_module(name):

    if name == "lso":

        return importlib.import_module("src.ppv.optimizers.lso")

    if name == "apo":

        return importlib.import_module("src.ppv.optimizers.apo")

    if name == "po":

        return importlib.import_module("src.ppv.optimizers.po")

    raise ValueError(name)


def optimize_model(model_name, x_train, y_train, config, random_state, n_jobs, population_size=None):

    val_cfg = config["validation"]

    search_cfg = config["hybrid_search"]


    selected = search_cfg["population_size"]

    if population_size is None:

        population_size = selected[model_name]


    iterations = search_cfg["iterations"]


    if model_name == "lso-rf":

        optimizer = _optimizer_module("lso")

        lower = [search_cfg["rf_bounds"]["n_estimators"][0], search_cfg["rf_bounds"]["max_depth"][0]]

        upper = [search_cfg["rf_bounds"]["n_estimators"][1], search_cfg["rf_bounds"]["max_depth"][1]]


        def objective(vector):

            params = rf_params_from_vector(vector)

            return inner_cv_mae_for_builder(

                x_train, y_train,

                lambda: make_rf(params, random_state, n_jobs),

                val_cfg["inner_splits"], random_state,

            )


        result = optimizer.optimize(objective, lower, upper, population_size, iterations, random_state)

        params = rf_params_from_vector(result.best_position)

        model = make_rf(params, random_state, n_jobs)

        model.fit(x_train, y_train)

        return model, params, result.best_fitness


    if model_name == "po-rf":

        optimizer = _optimizer_module("po")

        lower = [search_cfg["rf_bounds"]["n_estimators"][0], search_cfg["rf_bounds"]["max_depth"][0]]

        upper = [search_cfg["rf_bounds"]["n_estimators"][1], search_cfg["rf_bounds"]["max_depth"][1]]


        def objective(vector):

            params = rf_params_from_vector(vector)

            return inner_cv_mae_for_builder(

                x_train, y_train,

                lambda: make_rf(params, random_state, n_jobs),

                val_cfg["inner_splits"], random_state,

            )


        result = optimizer.optimize(objective, lower, upper, population_size, iterations, random_state)

        params = rf_params_from_vector(result.best_position)

        model = make_rf(params, random_state, n_jobs)

        model.fit(x_train, y_train)

        return model, params, result.best_fitness


    if model_name == "apo-rf":

        optimizer = _optimizer_module("apo")

        lower = [search_cfg["rf_bounds"]["n_estimators"][0], search_cfg["rf_bounds"]["max_depth"][0]]

        upper = [search_cfg["rf_bounds"]["n_estimators"][1], search_cfg["rf_bounds"]["max_depth"][1]]


        def objective(vector):

            params = rf_params_from_vector(vector)

            return inner_cv_mae_for_builder(

                x_train, y_train,

                lambda: make_rf(params, random_state, n_jobs),

                val_cfg["inner_splits"], random_state,

            )


        result = optimizer.optimize(objective, lower, upper, population_size, iterations, random_state)

        params = rf_params_from_vector(result.best_position)

        model = make_rf(params, random_state, n_jobs)

        model.fit(x_train, y_train)

        return model, params, result.best_fitness


    if model_name == "lso-dt":

        optimizer = _optimizer_module("lso")

        lower = [search_cfg["dt_bounds"]["max_depth"][0]]

        upper = [search_cfg["dt_bounds"]["max_depth"][1]]


        def objective(vector):

            params = dt_params_from_vector(vector)

            return inner_cv_mae_for_builder(

                x_train, y_train,

                lambda: make_dt(params, random_state),

                val_cfg["inner_splits"], random_state,

            )


        result = optimizer.optimize(objective, lower, upper, population_size, iterations, random_state)

        params = dt_params_from_vector(result.best_position)

        model = make_dt(params, random_state)

        model.fit(x_train, y_train)

        return model, params, result.best_fitness


    if model_name == "lso-xgboost":

        optimizer = _optimizer_module("lso")

        lower = [

            search_cfg["xgboost_bounds"]["n_estimators"][0],

            search_cfg["xgboost_bounds"]["max_depth"][0],

        ]

        upper = [

            search_cfg["xgboost_bounds"]["n_estimators"][1],

            search_cfg["xgboost_bounds"]["max_depth"][1],

        ]

        fixed = search_cfg["xgboost_fixed"]


        def objective(vector):

            params = xgboost_params_from_vector(vector, fixed)

            return inner_cv_mae_for_builder(

                x_train, y_train,

                lambda: make_xgboost(params, random_state, n_jobs),

                val_cfg["inner_splits"], random_state,

            )


        result = optimizer.optimize(objective, lower, upper, population_size, iterations, random_state)

        params = xgboost_params_from_vector(result.best_position, fixed)

        model = make_xgboost(params, random_state, n_jobs)

        model.fit(x_train, y_train)

        return model, params, result.best_fitness


    raise ValueError(f"Unknown model: {model_name}")


def train_model(model_name, x_train, y_train, config, random_state, n_jobs, population_size=None):

    if model_name == "rf":

        return train_unoptimized_rf(x_train, y_train, config, random_state, n_jobs)

    return optimize_model(model_name, x_train, y_train, config, random_state, n_jobs, population_size)
