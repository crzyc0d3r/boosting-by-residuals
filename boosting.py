"""A boosting regressor built by hand from sklearn decision trees.

The whole trick of boosting fits in one loop: fit a tree, subtract its
predictions from the targets, fit the next tree on what is left over
(the residuals), and repeat. The ensemble prediction is the sum of all
tree predictions.
"""

from __future__ import annotations

import numpy as np
from sklearn.tree import DecisionTreeRegressor


class ResidualBoostingRegressor:
    """Gradient boosting with squared loss, written out explicitly.

    Design choices that define any boosting algorithm:
      1. how each tree is constructed  -> here: CART with ``max_depth``
      2. how the next tree uses the current ensemble -> here: fit on residuals
         (the negative gradient of squared loss)
      3. how each tree is weighted in the final model -> here: a constant
         ``learning_rate``
    Varying these three knobs is what separates AdaBoost, GBM, XGBoost, etc.
    """

    def __init__(self, n_estimators: int = 10, max_depth: int = 2,
                 learning_rate: float = 1.0, random_state: int = 0):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.trees_: list[DecisionTreeRegressor] = []

    def fit(self, X, y) -> "ResidualBoostingRegressor":
        X = np.asarray(X)
        residual = np.asarray(y, dtype=float).copy()
        self.trees_ = []
        for _ in range(self.n_estimators):
            tree = DecisionTreeRegressor(max_depth=self.max_depth,
                                         random_state=self.random_state)
            tree.fit(X, residual)                      # fit on what's left
            residual -= self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def staged_predict(self, X):
        """Yield the ensemble prediction after each tree is added."""
        X = np.asarray(X)
        pred = np.zeros(len(X))
        for tree in self.trees_:
            pred = pred + self.learning_rate * tree.predict(X)
            yield pred.copy()

    def predict(self, X) -> np.ndarray:
        pred = np.zeros(len(np.asarray(X)))
        for pred in self.staged_predict(X):
            pass
        return pred
