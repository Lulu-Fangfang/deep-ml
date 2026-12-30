import numpy as np

def gradient_boosting_step(X, y, current_predictions, learning_rate=0.1):
    """
    Perform one step of gradient boosting regression using a decision stump.
    
    Args:
        X: Feature matrix (list of lists), shape (n_samples, n_features)
        y: Target values (list), shape (n_samples,)
        current_predictions: Current ensemble predictions (list), shape (n_samples,)
        learning_rate: Learning rate for the update (default 0.1)
    
    Returns:
        List of updated predictions rounded to 4 decimal places
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    current_predictions = np.asarray(current_predictions, dtype = float)

    if y.size == 0:
        return []

    residuals = y - current_predictions

    best_predictions = np.full(residuals.shape, residuals.mean())
    best_mse = np.inf

    for feature in range(X.shape[1]):
        values = np.unique(X[:, feature])
        thresholds = (values[:-1] + values[1:]) / 2

        for threshold in thresholds:
            left = X[:, feature] <= threshold
            right = ~left

            if not left.any() or not right.any():
                continue

            left_mean = residuals[left].mean()
            right_mean = residuals[right].mean()
            
            stump_predictions = np.where(left, left_mean, right_mean)
            mse = np.mean((residuals - stump_predictions) ** 2)
            if mse < best_mse:
                best_mse = mse
                best_predictions = stump_predictions.copy()

    updated = current_predictions + learning_rate * best_predictions
    return np.round(updated, 4).tolist()
