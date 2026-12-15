import numpy as np

def bagging_classifier(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, n_estimators: int = 10, seed: int = 42) -> np.ndarray:
    """
    Implement a bagging classifier using decision stumps.
    
    Args:
        X_train: Training features of shape (n_samples, n_features)
        y_train: Training labels of shape (n_samples,), binary {0, 1}
        X_test: Test features of shape (n_test_samples, n_features)
        n_estimators: Number of bootstrap samples/base estimators
        seed: Random seed for reproducibility
    
    Returns:
        np.ndarray: Predicted labels for X_test
    """
    # Your code here
    X_train = np.asarray(X_train, dtype = float)
    X_test = np.asarray(X_test, dtype = float)
    y_train = np.asarray(y_train, dtype = float)

    if n_estimators <= 0:
        raise ValueError("n_estimators must be positive")

    n_samples, n_features = X_train.shape

    if n_samples == 0 or n_features == 0:
        raise ValueError("X_train must contain samples and features")

    rng = np.random.RandomState(seed)

    votes = np.zeros(X_test.shape[0], dtype = int)

    for _ in range(n_estimators):
        indices = rng.choice(n_samples, size= n_samples, replace=True)

        X_boot = X_train[indices]
        y_boot = y_train[indices]

        best_error = n_samples + 1
        best_stump = None

        for feature in range(n_features):
            values = np.unique(X_boot[:, feature])

            # midpoints = values[:-1] / 2 + values[1:] / 2

            thresholds = np.r_[-np.inf, values, np.inf]

            for threshold in thresholds:
                base_pred = (X_boot[:, feature] > threshold).astype(int)
                for direction in (0,1):
                    pred = base_pred if direction == 0 else 1 - base_pred
                    error = np.count_nonzero(pred != y_boot)

                    if error < best_error:
                        best_error = error
                        best_stump  = (feature, threshold, direction)

        feature, threshold, direction = best_stump
        test_pred = (X_test[:, feature] > threshold).astype(int)
        if direction == 1:
            test_pred = 1 - test_pred
        votes += test_pred

    return (votes > n_estimators / 2).astype(int)
