import numpy as np

def gaussian_naive_bayes(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """
    Implements Gaussian Naive Bayes classifier.
    
    Args:
        X_train: Training features (shape: N_train x D)
        y_train: Training labels (shape: N_train)
        X_test: Test features (shape: N_test x D)
    
    Returns:
        Predicted class labels for X_test (shape: N_test)
    """
    X_train = np.asarray(X_train, dtype = float)
    y_train = np.asarray(y_train, dtype = float)
    X_test = np.asarray(X_test, dtype = float)

    classes = np.unique(y_train)
    n_train = X_train.shape[0]

    scores = np.empty((X_test.shape[0], len(classes)))

    for i , c in enumerate(classes):
        X_c = X_train[y_train == c]
        prior = X_c.shape[0] / n_train
        mean = X_c.mean(axis=0)

        var = X_c.var(axis = 0)+ 1e-9
        log_likelihood = -0.5 * (
            np.log(2 * np.pi * var) + (X_test - mean) ** 2 / var
        )
        scores[:, i] = np.log(prior) + log_likelihood.sum(axis = 1)
    return classes[np.argmax(scores, axis=1)]




    