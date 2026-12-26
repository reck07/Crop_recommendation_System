"""Reproduce the Smart Farming evaluation numbers quoted in the portfolio.

Run from the repository root after installing the packages in requirements.txt:
    python evaluate_baselines.py

Uses the 2,200-row Crop Recommendation dataset (22 crops x 100 rows) included
at data/crop_recommendation.csv. The 80/20 split is unstratified with
random_state=42, matching the portfolio methodology.
"""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "crop_recommendation.csv"
FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

df = pd.read_csv(DATA)
print("shape:", df.shape)
print("crops:", df["label"].nunique(), sorted(df["label"].unique()))
print("rows per crop:", df["label"].value_counts().min(), "-", df["label"].value_counts().max())
print("missing:", int(df.isna().sum().sum()), "duplicates:", int(df.duplicated().sum()))

X = df[FEATURES]
y = df["label"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("split:", len(X_train), len(X_test), "test crops:", y_test.nunique())

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
dummy_pred = dummy.predict(X_test)
print(
    "majority-class baseline:",
    round(accuracy_score(y_test, dummy_pred) * 100, 2),
    "%",
    f"({int((dummy_pred == y_test).sum())}/{len(y_test)})",
    "predicting:",
    dummy.classes_[0],
)

logreg = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=2000)
).fit(X_train, y_train)
print(
    "logistic regression (scaled):",
    round(accuracy_score(y_test, logreg.predict(X_test)) * 100, 2),
    "%",
)

scaler = StandardScaler()
Xtr = scaler.fit_transform(X_train)
Xte = scaler.transform(X_test)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(Xtr, y_train)
rf_pred = rf.predict(Xte)
print(
    "random forest (scaled, 100 trees):",
    round(accuracy_score(y_test, rf_pred) * 100, 2),
    "%",
    f"({int((rf_pred == y_test).sum())}/{len(y_test)})",
)
print("random forest train accuracy:", round(accuracy_score(y_train, rf.predict(Xtr)) * 100, 2), "%")

errors = pd.DataFrame(
    {"actual": y_test.to_numpy(), "predicted": rf_pred},
)[lambda d: d["actual"] != d["predicted"]]
print("test errors:", len(errors))
print(errors.value_counts().to_string())

print("feature importances:")
for name, value in sorted(zip(FEATURES, rf.feature_importances_), key=lambda p: -p[1]):
    print(f"  {name}: {value:.3f} ({value * 100:.1f}%)")
