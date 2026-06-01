from __future__ import annotations


import numpy as np

from sklearn.preprocessing import MinMaxScaler, StandardScaler


class IdentityScaler:

    def fit(self, x):

        return self


    def transform(self, x):

        return x


    def inverse_transform(self, x):

        return x


def make_scaler(name):

    name = str(name).lower()

    if name == "none":

        return IdentityScaler()

    if name == "minmax":

        return MinMaxScaler()

    if name == "standard":

        return StandardScaler()

    raise ValueError(f"Unknown scaler: {name}")


class Preprocessor:

    def __init__(self, x_scaler="minmax", y_scaler="minmax"):

        self.x_scaler = make_scaler(x_scaler)

        self.y_scaler = make_scaler(y_scaler)


    def fit(self, x_train, y_train):

        self.x_scaler.fit(x_train)

        self.y_scaler.fit(np.asarray(y_train).reshape(-1, 1))

        return self


    def transform_x(self, x):

        return self.x_scaler.transform(x)


    def transform_y(self, y):

        return self.y_scaler.transform(np.asarray(y).reshape(-1, 1)).ravel()


    def inverse_y(self, y_scaled):

        return self.y_scaler.inverse_transform(np.asarray(y_scaled).reshape(-1, 1)).ravel()
