import numpy as np

from decision_tree import DecisionTreeClassifier

class RandomForestClassifier:
    def __init__(
        self,
        n_estimators = 100,
        max_depth = None,
        min_samples_split = 2,
        min_samples_leaf = 1,
        max_features = "sqrt",
        random_state = None
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.trees = []

    def _bootstrap(self, X, y):
        n_samples = X.shape[0]
        idxs = np.random.choice(n_samples, n_samples, replace = True)
        return X[idxs], y[idxs]

    def _get_max_features(self, n_features):  # convert "sqrt" → int
        if self.max_features == "sqrt":
            return int(np.sqrt(n_features))
        elif self.max_features == "log2":
            return int(np.log2(n_features))
        elif self.max_features is None:
            return n_features
        else:
            return int(self.max_features)

    def fit(self, X, y):
        if self.random_state is not None:
            np.random.seed(self.random_state)

        self.trees = []
        n_features = X.shape[1]
        max_feat = self._get_max_features(n_features)

        for _ in range(self.n_estimators):
            X_sample, y_sample = self._bootstrap(X, y)

            tree = DecisionTreeClassifier(
                max_depth = self.max_depth,
                min_samples_split = self.min_samples_split,
                min_samples_leaf = self.min_samples_leaf,
                max_features = max_feat
            )

            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X):
        # Collect predictions from all trees
        tree_preds = np.array([tree.predict(X) for tree in self.trees])

        # Majority vote
        n_samples = X.shape[0]
        final_preds = np.empty(n_samples, dtype=tree_preds.dtype)
        for i in range(n_samples):
            labels, counts = np.unique(tree_preds[:, i], return_counts=True)
            final_preds[i] = labels[np.argmax(counts)]
        return final_preds