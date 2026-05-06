from ucimlrepo import fetch_ucirepo
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from random_forest import RandomForestClassifier

wine = fetch_ucirepo(id = 186)
X = wine.data.features.values.astype(np.float64)
y = wine.data.targets.values.ravel()

print(X.shape)
print(np.unique(y))

# Train - Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size = 0.2,
    random_state = 42,
    stratify = y
)

model = RandomForestClassifier(
    max_depth = 15,
    min_samples_split = 15,
    min_samples_leaf = 2
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

P = precision_score(y_test, y_pred, average='macro', zero_division=0)
R = recall_score   (y_test, y_pred, average='macro', zero_division=0)
F1 = f1_score       (y_test, y_pred, average='macro', zero_division=0)
F1_w = f1_score       (y_test, y_pred, average='weighted', zero_division=0)

print("\n=== FINAL EVALUATION ===")
print(f"Precision (Macro): {P:.4f}")
print(f"Recall (Macro):    {R:.4f}")
print(f"F1-Score (Macro):  {F1:.4f}")
print(f"F1-Score (Weighted): {F1_w:.4f}")

print(classification_report(y_test, y_pred, zero_division=0))
