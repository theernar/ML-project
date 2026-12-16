"""Custom preprocessing step shared by train_model.py and app.py.

Reproduces the Week 2 notebook (Team 56):
  1. Zeros in Glucose, BloodPressure, BMI, Insulin, SkinThickness are not
     physiologically valid, so they are replaced with NaN.
  2. Engineered feature: pregnancies_per_Age = Pregnancies / Age.
"""
import numpy as np
import pandas as pd

FEATURES = ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "BMI", "Insulin", "SkinThickness"]


def clean_and_engineer(X: pd.DataFrame) -> pd.DataFrame:
    X = X[FEATURES].copy().astype(float)
    X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, np.nan)
    X["pregnancies_per_Age"] = X["Pregnancies"] / X["Age"]
    return X
