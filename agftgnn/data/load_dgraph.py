import numpy as np

from .check_split import check_split
from .dataset import Dataset


def load_dgraph(args):
    with np.load(args.data, allow_pickle=False) as raw:
        features = raw["x"].astype(np.float32, copy=False)
        labels = raw["y"].reshape(-1)
        edges = raw["edge_index"]
        if args.split_file is None:
            masks = [raw[name] for name in ("train_mask", "valid_mask", "test_mask")]
    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError("DGraph-Fin x and y must have matching node counts.")
    if not np.isin(labels, (0, 1, 2, 3, -1)).all():
        raise ValueError("Unexpected label in the DGraph-Fin release.")
    if edges.ndim != 2 or 2 not in edges.shape:
        raise ValueError("edge_index must have shape [E, 2] or [2, E].")
    if args.split_file:
        with np.load(args.split_file, allow_pickle=False) as saved:
            masks = [saved[name] for name in ("train", "validation", "test")]
    parts = []
    for mask in masks:
        mask = mask.reshape(-1)
        binary_mask = len(mask) == len(labels) and np.isin(mask, (0, 1)).all()
        if mask.dtype == np.bool_ or binary_mask:
            if len(mask) != len(labels):
                raise ValueError("A Boolean mask must have one entry per node.")
            mask = np.flatnonzero(mask)
        parts.append(mask)
    check_split(labels, parts)
    train, validation, test = (rows.astype(np.int32) for rows in parts)
    for column in features.T:
        reference = column[train]
        finite = np.isfinite(reference)
        fill = np.median(reference[finite]) if finite.any() else 0.0
        reference[~finite] = fill
        column[~np.isfinite(column)] = fill
        scale = reference.std(dtype=np.float64)
        column -= reference.mean(dtype=np.float64)
        column /= scale if scale > 1e-8 else 1.0

    names = [f"x{i}" for i in range(features.shape[1])]
    protocol = "provided" if args.split_file else "official_masks"
    return Dataset(features, labels.astype(np.int8), np.arange(len(labels), dtype=np.int32),
                   train, validation, test, names, protocol,
                   numeric_columns=tuple(range(len(names))), edges=edges)
