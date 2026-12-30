from collections import Counter

def calculate_oob_score(n_samples: int, bootstrap_indices: list, predictions: list, y_true: list) -> float:
    """
    Calculate the Out-of-Bag score for a bagging ensemble.
    
    Args:
        n_samples: Total number of samples in the dataset
        bootstrap_indices: List of lists containing indices used to train each estimator
        predictions: List of lists containing predictions from each estimator for all samples
        y_true: True labels for all samples
    
    Returns:
        OOB accuracy score as a float
    """
    in_bag_sets = [set(indices) for indices in bootstrap_indices]

    correct = 0
    evaluated = 0

    for i in range(n_samples):
        votes = []

        for j , in_bag in enumerate(in_bag_sets):
            if i not in in_bag:
                votes.append(predictions[j][i])

        if not votes:
            continue
        counts = Counter(votes)

        oob_prediction = min(
            counts,
            key=lambda label: (-counts[label], label)
        )

        evaluated += 1
        if oob_prediction == y_true[i]:
            correct += 1

    if evaluated == 0:
        return 0.0

    return round(correct / evaluated, 4)


    