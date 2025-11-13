"""Load a trained model and run predictions on new data.
Usage: python scripts/predict.py --model models/model.pkl --input data/synthetic_readmission.csv --rows 5
"""
import argparse
import pandas as pd
import joblib
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def predict(model_path: str, input_path: str, rows: int = 5):
    """Load a trained model and make predictions on new data.

    Args:
        model_path: Path to the trained model file
        input_path: Path to the input data CSV
        rows: Number of rows to display in output

    Returns:
        DataFrame with predictions

    Raises:
        FileNotFoundError: If model or input files don't exist
        ValueError: If data is invalid
    """
    try:
        # Input validation
        if not isinstance(rows, int) or rows < 0:
            raise ValueError(f"rows must be a non-negative integer, got {rows}")

        logger.info(f"Loading model from {model_path}")
        model = joblib.load(model_path)

        logger.info(f"Loading input data from {input_path}")
        df = pd.read_csv(input_path)

        X = df.drop(columns=["readmitted_30d"]) if "readmitted_30d" in df.columns else df
        logger.info(f"Making predictions on {len(X)} samples")

        preds = model.predict_proba(X)[:, 1]
        df_out = X.copy()
        df_out["pred_proba_readmit_30d"] = preds

        logger.info(f"Predictions completed. Displaying first {rows} rows.")
        print(df_out.head(rows).to_string(index=False))
        return df_out

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise
    except ValueError as e:
        logger.error(f"Data validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during prediction: {e}")
        raise IOError(f"Failed to make predictions: {e}") from e


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/model.pkl")
    parser.add_argument("--input", type=str, default="data/synthetic_readmission.csv")
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()
    predict(args.model, args.input, args.rows)
