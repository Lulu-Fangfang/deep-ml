import numpy as np
import math

def adaboost_fit(X, y, n_clf):
    n_samples, n_features = np.shape(X)
    w = np.full(n_samples, (1 / n_samples))
    clfs = []

    # Your code here
    X = np.asarray(X)
    y = np.asarray(y)

    for _ in range(n_clf):
        best_error = float("inf")
        best_stump = None
        best_predictions = None

        for j in range(n_features):
            for t in np.unique(X[:, j]):
                polarity = 1
                predictions = np.where(X[:, j] >= t, 1, -1)
                error = np.sum(w[predictions != y])

                if error > 0.5:
                    polarity = -1
                    error = 1.0 - error
                    predictions = -predictions

                if error < best_error:
                    best_error = error
                    best_stump = {
                        "polarity": polarity,
                        "threshold": t.item(),
                        "feature_index": j,
                    }
                    best_predictions = predictions
        
        alpha = 0.5 * np.log(
            (1.0 - best_error) / (best_error + 1e-10)
        )

        best_stump["alpha"] = alpha

        w *= np.exp(-alpha * y * best_predictions)
        w /= np.sum(w)

        clfs.append(best_stump)

    


    return clfs
    