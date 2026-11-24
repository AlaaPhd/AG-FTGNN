import numpy as np


def cache_means(features, neighbors, rows, means):
    """Cache first-layer means of fixed input features in bounded chunks."""
    block_size = max(1, 2_000_000 // (neighbors.shape[1] * features.shape[1]))
    for start in range(0, len(rows), block_size):
        block = rows[start:start + block_size]
        indices = neighbors[block]
        valid = indices >= 0
        values = features[indices.clip(min=0)]
        values[~valid] = 0
        means[block] = values.sum(axis=1) / valid.sum(axis=1, keepdims=True).clip(min=1)
