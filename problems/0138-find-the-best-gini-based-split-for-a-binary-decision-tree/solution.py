import numpy as np
from typing import Tuple
from fractions import Fraction

def find_best_split(X: np.ndarray, y: np.ndarray) -> Tuple[int, float]:
    """Return the (feature_index, threshold) that minimises weighted Gini impurity."""
    # ✏️ TODO: implement
    n, d = X.shape
    if n == 0 or d == 0:
        raise ValueError("X 必须至少有一类特征")
    def weighted_gini(labels: np.ndarray) -> Fraction:
        size = len(labels)
        if size == 0:
            return Fraction(0)
        ones = int(np.count_nonzero(labels == 1))
        zeros = size - ones
        return Fraction(2 * zeros * ones, n * size)

    best_score = None
    best_feature = 0
    best_threshold = 0.0

    for j in range(d):
        column = X[:, j]
        for threshold in np.unique(column):
            left = column <= threshold
            score = weighted_gini(y[left]) + weighted_gini(y[~left])

            if best_score is None or score < best_score:
                best_score = score
                best_feature = j
                best_threshold = float(threshold)
    return best_feature, best_threshold
