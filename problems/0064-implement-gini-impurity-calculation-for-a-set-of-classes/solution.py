
import numpy as np

def gini_impurity(y):
    """
    Calculate Gini Impurity for a list of class labels.

    :param y: List of class labels
    :return: Gini Impurity rounded to three decimal places
    """
    v, c = np.unique(y, return_counts = True)
    normal_c = c / len(y)
    gini_base = np.sum((normal_c) ** 2)
    val = 1 - gini_base
    return round(val,3)