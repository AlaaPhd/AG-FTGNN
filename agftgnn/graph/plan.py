from time import perf_counter

import numpy as np

from ..training.embed import embed
from .batch_graph import BatchGraph
from .cache_means import cache_means
from .knn import KNN
from .observed import observed
from .temporal import TemporalGraph


class NeighborPlan:
    """Keep the training graph fixed and add holdout queries after selection."""

    def __init__(self, dataset, args, device, dtype, encoder=None):
        self.dataset = dataset
        self.args = args
        self.device = device
        self.dtype = dtype
        self.encoder = encoder
        self.seconds = 0.0
        self.observed_edge_count = None
        self.cached = None
        self.test_added = False
        k = max(args.k)
        if args.dataset == "european" and k >= len(dataset.train):
            raise ValueError("European k must be smaller than the number of training rows.")
        start = perf_counter()
        if args.dataset == "dgraph":
            self.neighbors, self.observed_edge_count = observed(
                dataset.edges, len(dataset.features), k, args.graph_seed,
            )
            self.index = None
        else:
            self.neighbors = np.full((len(dataset.features), k), -1, dtype=np.int32)
            if args.dataset == "ieee":
                self.index = TemporalGraph(dataset.times, dataset.groups, dataset.train)
                self.extend(dataset.train)
            else:
                training_vectors = self.vectors(dataset.train)
                self.index = KNN(training_vectors, dataset.train, args.knn, args.threads)
                self.neighbors[dataset.train] = self.index.query(training_vectors,
                                                                 dataset.train, k)
            self.extend(dataset.validation)
        self.seconds = perf_counter() - start

    def vectors(self, rows):
        if self.encoder is None:
            return self.dataset.features[rows]
        return embed(self.encoder, self.dataset, rows, self.args, self.device, self.dtype)

    def extend(self, rows):
        if self.index is None:
            return
        start = perf_counter()
        k = self.neighbors.shape[1]
        if self.args.dataset == "european":
            self.neighbors[rows] = self.index.query(self.vectors(rows), rows, k)
        else:
            self.neighbors[rows] = self.index.query(rows, k)
        self.seconds += perf_counter() - start

    def use(self, k):
        if self.cached is not None and self.cached.neighbors.shape[1] == k:
            return self.cached
        self.cached = None
        start = perf_counter()
        neighbors = self.neighbors[:, :k]
        features = self.dataset.features
        if self.index is None:
            rows = np.arange(len(features), dtype=np.int32)
        else:
            parts = [self.dataset.train, self.dataset.validation]
            if self.test_added:
                parts.append(self.dataset.test)
            rows = np.concatenate(parts)
        means = np.zeros_like(features)
        cache_means(features, neighbors, rows, means)
        self.cached = BatchGraph(neighbors, means)
        self.seconds += perf_counter() - start
        return self.cached

    def add_holdout(self):
        self.extend(self.dataset.test)
        self.test_added = True
        if self.cached is not None and self.index is not None:
            start = perf_counter()
            cache_means(self.dataset.features, self.cached.neighbors, self.dataset.test,
                        self.cached.means)
            self.seconds += perf_counter() - start
