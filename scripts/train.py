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
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def build_pipeline():
    numeric_features = ["age", "prior_admissions", "comorbidity_score", "length_of_stay"]
    categorical_features = ["gender"]

    numeric_transformer = "passthrough"
    categorical_transformer = OneHotEncoder(drop="if_binary", sparse_output=False)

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
    """Train a logistic regression model on the dataset.

    Args:
        data_path: Path to the training data CSV
        out_path: Path to save the trained model
        test_size: Fraction of data to use for testing
        random_state: Random seed for reproducibility

    Returns:
        Dict with precision, recall, and f1 scores

    Raises:
        FileNotFoundError: If data file doesn't exist
        ValueError: If data is invalid or parameters are wrong
        IOError: If model cannot be saved
    """
    try:
        # Input validation
        if not (0 < test_size < 1):
            raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
        if not isinstance(random_state, int) or random_state < 0:
            raise ValueError(f"random_state must be a non-negative integer, got {random_state}")

        logger.info(f"Loading training data from {data_path}")
        df = pd.read_csv(data_path)

        if "readmitted_30d" not in df.columns:
            raise ValueError("Training data must contain 'readmitted_30d' column")

        X = df.drop(columns=["readmitted_30d"])
        y = df["readmitted_30d"].astype(int)

        logger.info(f"Data loaded: {len(df)} samples, {len(X.columns)} features")

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
        logger.info(f"Train/test split: {len(X_train)} train, {len(X_test)} test samples")

        pipe = build_pipeline()
        logger.info("Training model...")
        pipe.fit(X_train, y_train)

        preds = pipe.predict(X_test)
        precision = precision_score(y_test, preds)
        recall = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, out)

        logger.info(f"Model saved to {out.resolve()}")
        logger.info(f"Performance - Precision: {precision:.3f}, Recall: {recall:.3f}, F1: {f1:.3f}")
        return {"precision": precision, "recall": recall, "f1": f1}

    except FileNotFoundError:
        logger.error(f"Training data file not found: {data_path}")
        raise
    except ValueError as e:
        logger.error(f"Data validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during training: {e}")
        raise IOError(f"Failed to train model: {e}") from e


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/synthetic_readmission.csv")
    parser.add_argument("--out", type=str, default="models/model.pkl")
    args = parser.parse_args()
    train(args.data, args.out)
