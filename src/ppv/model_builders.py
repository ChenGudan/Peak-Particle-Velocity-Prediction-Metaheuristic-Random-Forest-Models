from __future__ import annotations


import numpy as np

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import RandomForestRegressor


def rf_params_from_vector(vector):

    v = np.asarray(vector, dtype=float).ravel()

    n_estimators = max(1, int(round(v[0])))

    max_depth_raw = int(round(v[1]))

    max_depth = None if max_depth_raw <= 0 else max_depth_raw

    return {

        "n_estimators": n_estimators,

        "max_depth": max_depth,

        "bootstrap": True,

    }


def dt_params_from_vector(vector):

    v = np.asarray(vector, dtype=float).ravel()

    max_depth_raw = int(round(v[0]))

    max_depth = None if max_depth_raw <= 0 else max_depth_raw

    return {"max_depth": max_depth}


def xgboost_params_from_vector(vector, fixed):

    v = np.asarray(vector, dtype=float).ravel()

    n_estimators = max(1, int(round(v[0])))

    max_depth_raw = int(round(v[1]))


    max_depth = max(1, min(max_depth_raw, 20))

    params = {

        "n_estimators": n_estimators,

        "max_depth": max_depth,

        **fixed,

    }

    return params


def make_rf(params, random_state, n_jobs):

    return RandomForestRegressor(random_state=random_state, n_jobs=n_jobs, **params)


def make_dt(params, random_state):

    return DecisionTreeRegressor(random_state=random_state, **params)


def make_xgboost(params, random_state, n_jobs):

    from xgboost import XGBRegressor

    return XGBRegressor(

        objective="reg:squarederror",

        random_state=random_state,

        n_jobs=n_jobs,

        verbosity=0,

        **params,

    )
