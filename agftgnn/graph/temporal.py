import numpy as np


class TemporalGraph:
    """Connect transactions to strictly earlier training rows of the same group."""

    def __init__(self, times, groups, train_rows):
        self.groups = groups
        self.keys = np.empty(len(times), dtype=[("group", "i8"), ("time", "f8")])
        self.keys["group"] = groups
        self.keys["time"] = times
        eligible = train_rows[groups[train_rows] >= 0]
        order = np.argsort(self.keys[eligible], kind="stable")
        self.reference_rows = eligible[order]
        self.reference_keys = self.keys[self.reference_rows]

    def query(self, rows, k):
        neighbors = np.full((len(rows), k), -1, dtype=np.int32)
        if not len(self.reference_rows):
            return neighbors
        for start in range(0, len(rows), 32768):
            stop = min(start + 32768, len(rows))
            query = rows[start:stop]
            end = np.searchsorted(self.reference_keys, self.keys[query], side="left")
            positions = end[:, None] - np.arange(1, k + 1)
            sources = self.reference_rows[positions.clip(min=0)]
            group = self.groups[query, None]
            valid = (positions >= 0) & (group >= 0) & (self.groups[sources] == group)
            neighbors[start:stop] = np.where(valid, sources, -1)
        return neighbors
