# --- cell 1 ---
import numpy as np
import pandas as pd
# You may import numpy, pandas, scipy, and sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder


def train(X_train, y_train, X_val, y_val):
    """
    Design your own tabular binary classifier on real census data.

    X_* are pandas DataFrames with MIXED dtypes (numeric + categorical).
    Features are RAW — you own imputation, encoding, scaling, imbalance
    handling, model choice, and calibration.

    Target: predict whether income is >50K (class 1, minority).

    Args:
        X_train: pd.DataFrame (n_train, n_features)
        y_train: np.ndarray (n_train,) binary labels {0, 1}
        X_val:   pd.DataFrame (n_val, n_features)
        y_val:   np.ndarray (n_val,) binary labels {0, 1}

    Returns:
        predict_proba: callable predict_proba(X) -> np.ndarray (n,)
            Positive-class scores for a DataFrame X with the same
            columns as X_train. Finite scores; ranking is what matters
            for PR-AUC.
    """
    # TODO: build any classical pipeline you like
    # Ideas:
    #   - ColumnTransformer: impute + scale numerics, encode categoricals
    #   - class_weight, resampling / SMOTE on the train fold only
    #   - logistic / SVM / RF / HistGradientBoosting / stacking
    #   - tune on val, refit on train+val
    #   - calibrate on val
    def encode_target(y):
        values= pd.Series(np.asarray(y).reshape(-1))
        labels = values.astype(str).str.strip().str.rstrip(".")
        if labels.isin([">50K", "<=50K"]).all():
            return labels.eq(">50K").to_numpy(dtype=np.int64)

        if values.isin([0,1]).all():
            return values.to_numpy(dtype=np.int64)
        raise ValueError("Expected income labels '>50K' and '<=50K', or 0 and 1")
        
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [col for col in X_train.columns if col not in num_cols]
    
    def clean(X):
        X = X.loc[:, X_train.columns].copy()
        for col in cat_cols:
            s = X[col].astype("string").str.strip()
            X[col] = s.replace("?", pd.NA).fillna("__MISSING__").astype(object)
        return X
    
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])
    
    Z_train = prep.fit_transform(clean(X_train))
    target = encode_target(y_train)
    model = GradientBoostingClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=3,
        min_samples_leaf=10,
        subsample=0.85,
        random_state=42,
    )
    model.fit(Z_train, target)
    positive_col = int(np.flatnonzero(model.classes_ == 1)[0])
    best_round = 400
    
    if X_val is not None and y_val is not None:
        Z_val = prep.transform(clean(X_val))
        val_target = encode_target(y_val)
        if np.unique(val_target).size == 2:
            best_score = -np.inf
            for step, proba in enumerate(model.staged_predict_proba(Z_val), 1):
                if step >= 100 and step % 25 == 0:
                    score = average_precision_score(
                        val_target, proba[:, positive_col]
                    )
                    if score > best_score:
                        best_score = score
                        best_round = step
        
    def predict_proba(X):
        Z = prep.transform(clean(X))
        if best_round == model.n_estimators:
            return model.predict_proba(Z)[:, positive_col]
        for step, proba in enumerate(model.staged_predict_proba(Z), 1):
            if step == best_round:
                return proba[:, positive_col]
        # raise NotImplementedError("Return positive-class scores for X")

    return predict_proba