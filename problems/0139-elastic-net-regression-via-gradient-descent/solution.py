import numpy as np

def elastic_net_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    alpha1: float = 0.1,
    alpha2: float = 0.1,
    learning_rate: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-4,
) -> tuple:
    # Implement Elastic Net regression here
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    n_samples, n_features = X.shape

    w = np.zeros(n_features, dtype=float)
    b = 0.0

    for i in range(max_iter):
        e = X @ w + b - y

        grad_w = (1 / n_samples) * X.T @ e + alpha1 * np.sign(w) + 2 * alpha2 * w
        grad_b = np.mean(e)

        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

        if np.abs(grad_w).sum() < tol:
            break
    return w,b

