import numpy as np

from .check_split import check_split
from .split import split


def transaction_split(labels, times, fractions, protocol, seed, manifest):
    if manifest:
        with np.load(manifest, allow_pickle=False) as saved:
            parts = tuple(saved[name] for name in ("train", "validation", "test"))
        protocol = "provided"
    else:
        if protocol == "chronological" and not np.isfinite(times).all():
            raise ValueError("Chronological splitting requires finite timestamps.")
        parts = split(labels, times, *fractions, protocol, seed)
    check_split(labels, parts)
    return (*[part.astype(np.int32, copy=False) for part in parts], protocol)
