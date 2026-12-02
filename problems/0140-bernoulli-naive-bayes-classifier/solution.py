import numpy as np

class NaiveBayes():
    def __init__(self, smoothing=1.0):
        # Initialize smoothing
        self.smoothing = smoothing

    def forward(self, X, y):
        # Fit model to binary features X and labels y
        self.classes, counts = np.unique(y, return_counts = True)
        if self.classes.size == 0:
            return
        self.log_prior = np.log(counts / y.size)
        ones = np.array([X[y == c].sum(axis = 0) for c in self.classes])
        alpha = self.smoothing
        p = (ones + alpha) / (counts[:, None] + 2 * alpha)

        self.log_p1 = np.log(p)
        self.log_p0 = np.log1p(-p)


    def predict(self, X):
        # Predict class labels for test set X
        if self.classes.size == 1:
            return np.full(X.shape[0], self.classes[0], dtype = int)

        scores = X @ self.log_p1.T + (1 - X) @ self.log_p0.T
        scores += self.log_prior

        best = np.argmax(scores, axis = 1)
        return self.classes[best].astype(int)

