import numpy as np

def stratified_kfold_indices(y, n_splits):
    """
    Generate train/test indices for stratified K-fold cross-validation.

    Args:
        y: 1D array-like of integer class labels
        n_splits: number of folds

    Returns:
        A list of [train_indices, test_indices] pairs, one per fold.
    """
    y = np.asarray(y)
    labels, counts = np.unique(y, return_counts=True)

    if not 2 <= n_splits <= counts.min():
        raise ValueError("n_splits必须至少为2；")

    test_folds = [[] for _ in range(n_splits)]

    for label in labels:
        class_indices = np.flatnonzero(y == label)
        groups = np.array_split(class_indices, n_splits)
        for i , group in enumerate(groups):
            test_folds[i].extend(group.tolist())
    
    result = []
    for test_indices in test_folds:
        test_indices.sort()
        test_set = set(test_indices)

        train_indices = [i for i in range(y.size) if i not in test_set]
        result.append([train_indices, test_indices])

    return result
    