"""Train a Logistic Regression model on the synthetic readmission dataset and save the artifact.
Usage: python scripts/train.py --data data/synthetic_readmission.csv --out models/model.pkl
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib


def build_pipeline():
    numeric_features = ["age", "prior_admissions", "comorbidity_score", "length_of_stay"]
    categorical_features = ["gender"]

    numeric_transformer = "passthrough"
    categorical_transformer = OneHotEncoder(drop="if_binary", sparse=False)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    clf = LogisticRegression(max_iter=1000)

    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("clf", clf)])
    return pipe


def train(data_path: str, out_path: str, test_size: float = 0.15, random_state: int = 42):
    df = pd.read_csv(data_path)
    X = df.drop(columns=["readmitted_30d"])
    y = df["readmitted_30d"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    preds = pipe.predict(X_test)
    precision = precision_score(y_test, preds)
    recall = recall_score(y_test, preds)
    f1 = f1_score(y_test, preds)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out)

    print(f"Saved model to {out.resolve()}")
    print(f"Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
    return {"precision": precision, "recall": recall, "f1": f1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/synthetic_readmission.csv")
    parser.add_argument("--out", type=str, default="models/model.pkl")
    args = parser.parse_args()
    train(args.data, args.out)
