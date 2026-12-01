import numpy as np

def learning_curve(X_train, y_train, X_val, y_val, train_sizes, degree, bias_threshold=0.5, variance_threshold=0.5):
    """
    Generate a learning curve and diagnose bias vs variance.

    Returns a dict with 'train_errors', 'val_errors', and 'diagnosis'.
    """
    def make_features(X):
        X = np.asarray(X, dtype=float).ravel()
        return np.array(
            [[xi ** k for k in range(degree + 1)] for xi in X],
            dtype = float
        )
    
    A_train = make_features(X_train)
    A_val = make_features(X_val)

    y_train = np.asarray(y_train, dtype = float).ravel()
    y_val = np.asarray(y_val, dtype = float).ravel()

    train_errors = []
    val_errors = []

    for n in train_sizes:
        A = A_train[:n]
        y = y_train[:n]

        coef = np.linalg.pinv(A) @ y
        pred = A @ coef

        train_errors.append(float(np.mean((pred - y)**2)))
        val_errors.append(float(np.mean((A_val @ coef - y_val)** 2)))

    train_error = train_errors[-1]
    val_error = val_errors[-1]

    if train_error > bias_threshold:
        diagnosis = "high_bias"
    elif val_error - train_error > variance_threshold:
        diagnosis = "high_variance"
    else :
        diagnosis = "good_fit"
    return {
        "train_errors": train_errors,
        "val_errors": val_errors,
        "diagnosis": diagnosis

    }

    