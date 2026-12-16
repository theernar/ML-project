"""Train once and save the final model (Team 56, Week 3 best model).

Run:  python train_model.py
The Streamlit app only LOADS model.joblib; it never retrains.
"""
import json

import joblib
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from features import FEATURES, clean_and_engineer

df = pd.read_csv("diabetes.csv")
X, y = df[FEATURES], df["Outcome"]

# Same split as the notebook: 80/20, random_state=42
X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, test_size=0.2)

# Pipeline = zeros->NaN + new feature -> train-median imputation -> scaling -> LR
model = Pipeline([
    ("clean", FunctionTransformer(clean_and_engineer)),
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(random_state=511)),
])
model.fit(X_train, y_train)
pred = model.predict(X_test)

cm = confusion_matrix(y_test, pred)
metrics = {
    "accuracy": accuracy_score(y_test, pred),
    "precision_w": precision_score(y_test, pred, average="weighted"),
    "recall_w": recall_score(y_test, pred, average="weighted"),
    "f1_w": f1_score(y_test, pred, average="weighted"),
    "recall_diabetes": recall_score(y_test, pred),
    "confusion_matrix": cm.tolist(),
    "train_size": len(X_train), "test_size": len(X_test),
}
cv = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
metrics["cv_mean_pipeline"] = cv.mean()
metrics["cv_std_pipeline"] = cv.std()

coefs = dict(zip(FEATURES + ["pregnancies_per_Age"],
                 model.named_steps["clf"].coef_[0].round(4).tolist()))
metrics["coefficients"] = coefs

joblib.dump(model, "model.joblib")
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
