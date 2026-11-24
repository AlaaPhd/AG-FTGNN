from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    features: np.ndarray
    labels: np.ndarray
    ids: np.ndarray
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    feature_names: list[str]
    split_name: str
    categoricals: np.ndarray | None = None
    cardinalities: tuple[int, ...] = ()
    numeric_columns: tuple[int, ...] = ()
    times: np.ndarray | None = None
    groups: np.ndarray | None = None
    edges: np.ndarray | None = None
