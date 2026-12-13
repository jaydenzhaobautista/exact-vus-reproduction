"""Reuse identical nearest-neighbor queries without changing the fitted sample.

For X=None, sklearn first queries k+1 neighbors then removes each row's own
index (or the first zero-distance duplicate if its index is absent). Identical
training rows have identical k-distances and local reachability densities.
Replacing the excluded duplicate by another identical row therefore preserves
LOF scores, although neighbor identities inside a duplicate group may differ.
The complete training sample and its full-sample normalization remain intact.
"""

import numpy as np
from sklearn.neighbors import LocalOutlierFactor

original = LocalOutlierFactor.kneighbors


def reuse_identical_queries(self, X=None, n_neighbors=None, return_distance=True):
    if X is not None:
        return original(self, X, n_neighbors, return_distance)
    data = self._fit_X
    unique, first, inverse = np.unique(
        data, axis=0, return_index=True, return_inverse=True
    )
    if len(unique) > len(data) // 2:
        return original(self, X, n_neighbors, return_distance)
    k = self.n_neighbors if n_neighbors is None else n_neighbors
    distances, neighbors = original(self, unique, k + 1, True)
    mask = neighbors != first[:, None]
    no_self = np.all(mask, axis=1)
    mask[no_self, 0] = False
    distances = distances[mask].reshape(len(unique), k)[inverse]
    neighbors = neighbors[mask].reshape(len(unique), k)[inverse]
    return (distances, neighbors) if return_distance else neighbors


def enable():
    LocalOutlierFactor.kneighbors = reuse_identical_queries


def disable():
    LocalOutlierFactor.kneighbors = original
