import numpy as np

def permutation_importance(X, y, weights, bias, permutations):
    """
    Compute permutation feature importance for a linear regression model.

    Args:
        X: 2D array-like of shape (n_samples, n_features)
        y: 1D array-like of shape (n_samples,)
        weights: 1D array-like of shape (n_features,)
        bias: float, the intercept
        permutations: list of length n_features; permutations[j] is a list of
                      permutation index arrays to apply to column j

    Returns:
        List of feature importances (length n_features).
    """
    X = np.asarray(X, dtype = float)
    y = np.asarray(y, dtype = float)
    weights = np.asarray(weights, dtype = float)

    total = np.sum((y - y.mean()) ** 2)

    def r2(predictions):
        residual = np.sum((y - predictions) ** 2)
        if total == 0:
            return 1.0 if residual == 0 else 0.0
        return 1.0 - residual / total

    baseline = r2(X @ weights + bias)

    importances = []

    for j , repeats in enumerate(permutations):
        shuffled_scores = np.array([])

        for indices in repeats:
            shuffled_X = X.copy()
            shuffled_X[:, j] = X[indices, j]

            predictions = shuffled_X @ weights + bias
            shuffled_scores = np.append(shuffled_scores,r2(predictions))

        importance = baseline - sum(shuffled_scores) / len(shuffled_scores)
        importances.append(float(importance))
    return importances

