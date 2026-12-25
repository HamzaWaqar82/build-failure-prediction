"""Trains the random forest on the historical builds and saves it as model.pkl."""
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate

from inference import FEATURES

data = pd.read_csv("data/cicd_build_training_dataset.csv")
# build_id only numbers the rows, and build_status is the answer: neither is an input
x, y = data[FEATURES], data["build_status"]

model = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, random_state=42)

# Test on data the model has not seen: train on 4/5, check on 1/5, five times
folds = StratifiedKFold(5, shuffle=True, random_state=42)
scores = cross_validate(model, x, y, cv=folds, scoring=["accuracy", "precision", "recall"])
for name in ("accuracy", "precision", "recall"):
    print(f"Cross-validation {name}: {scores['test_' + name].mean():.3f}")

model.fit(x, y)
for name, weight in zip(FEATURES, model.feature_importances_):
    print(f"Importance of {name}: {weight:.2f}")
with open("model.pkl", "wb") as file:
    pickle.dump(model, file)
print("Saved model.pkl")
