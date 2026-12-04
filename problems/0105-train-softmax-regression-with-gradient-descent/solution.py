import numpy as np

def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """
    # Your code here
    X = np.asarray(X, dtype = float)
    y = np.asarray(y, dtype = int)

    n_samples = X.shape[0]
    n_classes = int(y.max()) + 1

    X_bias = np.column_stack((np.ones(n_samples), X))
    W = np.zeros((n_classes, X_bias.shape[1]))
    rows = np.arange(n_samples)

    losses = []

    for _ in range(iterations):
        scores = X_bias @ W.T
        shifted = scores - scores.max(axis = 1, keepdims = True)
        exp_scores = np.exp(shifted)
        totals = exp_scores.sum(axis = 1, keepdims = True)
        probs = exp_scores / totals

        log_probs = shifted - np.log(totals)

        loss = -log_probs[rows, y].sum()
        losses.append(round(float(loss), 4))

        error = probs.copy()

        error[rows, y] -= 1
        grad = error.T @ X_bias

        W -= learning_rate * grad

    return np.round(W, 4).tolist(), losses

