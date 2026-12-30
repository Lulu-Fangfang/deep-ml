import numpy as np

def stacking_classifier(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                        base_classifiers: list, meta_classifier, n_folds: int = 5) -> np.ndarray:
    """
    Implement a stacking classifier ensemble.
    
    Args:
        X_train: Training features of shape (n_samples, n_features)
        y_train: Training labels of shape (n_samples,)
        X_test: Test features of shape (m_samples, n_features)
        base_classifiers: List of classifier functions
        meta_classifier: Meta-level classifier function
        n_folds: Number of cross-validation folds
    
    Returns:
        np.ndarray: Final predictions on X_test
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    X_test = np.asarray(X_test)

    n_samples = X_train.shape[0]
    n_test = X_test.shape[0]
    n_base = len(base_classifiers)

    meta_train = np.zeros((n_samples, n_base))
    meta_test = np.zeros((n_test, n_base))


    fold_size = n_samples // n_folds

    for fold in range(n_folds):
        start = fold * fold_size

        if fold == n_folds - 1:
            end = n_samples
        else:
            end = start + fold_size

        train_mask = np.ones(n_samples, dtype = bool)

        train_mask[start:end] = False

        X_fit = X_train[train_mask]
        y_fit = y_train[train_mask]
        X_valid = X_train[start:end]

        for j , clf in enumerate(base_classifiers):
            predictions = clf(X_fit, y_fit, X_valid)
            meta_train[start:end, j] = np.asarray(predictions)

    for j , clf in enumerate(base_classifiers):
        predictions = clf(X_train, y_train, X_test)
        meta_test[:, j] = np.asarray(predictions)

    final_predictions = meta_classifier(
        meta_train, y_train, meta_test
    )

    return np.asarray(final_predictions, dtype = int)


    