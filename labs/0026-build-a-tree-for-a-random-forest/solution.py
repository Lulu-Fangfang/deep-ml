# --- cell 1 ---
import numpy as np


class DecisionTree:
    """
    A decision tree classifier that the harness will use as the base learner
    in a Random Forest. The harness will create many DecisionTree instances,
    train each on a different bootstrap sample of the data, and aggregate
    their predictions by majority vote.

    For the ensemble to beat a single tree by a meaningful margin, your trees
    must be DIVERSE. Bootstrap sampling (handled by the harness) gives some
    diversity. The most effective additional source of diversity is to
    randomize WHICH features each split considers -- this is what makes a
    Random Forest different from plain Bagging.

    Use `self.random_state` for any randomness inside your tree so that
    different harness seeds produce different trees.
    """

    def __init__(self, max_depth=10, min_samples_split=2,
                 max_features='sqrt', random_state=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features      # 'sqrt', None, or int
        self.random_state = random_state

    def fit(self, X, y):
        """
        Fit the tree on (X, y).

        Args:
            X: numpy array of shape (n_samples, n_features), dtype float
            y: numpy array of shape (n_samples,), integer class labels in [0, n_classes)

        Returns:
            self
        """
        # TODO: build the tree, storing it on self
        X = np.asarray(X, dtype = float)
        y = np.asarray(y, dtype = float)
        self.classes_ , y_encoded = np.unique(y, return_inverse=True)
        self._rng = np.random.default_rng(self.random_state)
        n_features = X.shape[1]
        
        if self.max_features is None or self.max_features == "sqrt":
            self._m = max(1, int(np.sqrt(n_features)))
        else:
            self._m = min(n_features , max(1, int(self.max_features)))
        self.tree_ = self._grow(X, y_encoded, depth=0)
        return self
    
    def _grow(self, X, y, depth):
        counts = np.bincount(y, minlength=len(self.classes_))
        majority = int(counts.argmax())
        
        if counts[majority] == len(y):
            return majority
        if self.max_depth is not None and depth >= self.max_depth:
            return majority
        if len(y) < 2 * self.min_samples_split:
            return majority
        
        split = self._best_split(X, y)
        if split is None:
            return majority
        feature , threshold = split
        
        left = X[:, feature] <= threshold
        return (
            feature,
            threshold,
            self._grow(X[left], y[left], depth + 1),
            self._grow(X[~left], y[~left], depth + 1),
            
        )
    def _best_split(self, X, y):
        n, n_features = X.shape
        n_classes = len(self.classes_)
        
        candidates = np.flatnonzero(X.min(axis=0) < X.max(axis = 0))
        if candidates.size == 0:
            return None
            
        features = self._rng.choice(
        candidates, size=min(self._m, candidates.size),
        replace=False
        )
        
        indicators = np.zeros((n, n_classes), dtype=int)
        indicators[np.arange(n), y] = 1
        total_counts = indicators.sum(axis=0)
        
        best_score = np.inf
        best_split = None
        
        for feature in features:
            order = np.argsort(X[:, feature])
            values = X[order, feature]
            
            positions = np.flatnonzero(values[:-1] < values[1:]) + 1
            positions = positions[(positions >= self.min_samples_split)
                                & (n - positions >= self.min_samples_split)]
            if positions.size == 0:
                continue
            
            cumulative = indicators[order].cumsum(axis=0)
            
            left_counts = cumulative[positions - 1]
            right_counts = total_counts - left_counts

            left_prob = left_counts / positions[:, None]
            right_prob = right_counts / (n - positions)[:, None]
            
            left_gini = 1 - (left_prob ** 2).sum(axis=1)
            right_gini = 1 - (right_prob ** 2).sum(axis=1)
            
            scores = (
                positions * left_gini + (n - positions) * right_gini
            ) / n
            
            i = scores.argmin()
            if scores[i] < best_score:
                best_score = scores[i]
                p = positions[i]
                threshold = (values[p - 1] + values[p]) / 2
                best_split = (feature, threshold)
        return best_split
    def predict(self, X):
        """
        Predict integer class labels for X.

        Args:
            X: numpy array of shape (n_samples, n_features)

        Returns:
            numpy array of shape (n_samples,) with integer class labels
        """
        X = np.asarray(X, dtype = float)
        predictions = np.empty(len(X), dtype=int)
        for i, row in enumerate(X):
            node = self.tree_
            while isinstance(node, tuple):
                feature, threshold, left, right = node
                node = left if row[feature] <= threshold else right
            predictions[i] = node
            
            
        return self.classes_[predictions]