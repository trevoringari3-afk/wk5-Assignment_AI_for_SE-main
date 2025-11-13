"""Load a trained student dropout model and run predictions on new data.
Usage: python scripts/predict_student.py --model models/student_model.pkl --input data/synthetic_student_dropout.csv --rows 5
"""
import argparse
import pandas as pd
import joblib
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def predict(model_path: str, input_path: str, rows: int = 5):
    """Load a trained student model and make predictions on new data.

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

        logger.info(f"Loading student model from {model_path}")
        model = joblib.load(model_path)

        logger.info(f"Loading student input data from {input_path}")
        df = pd.read_csv(input_path)

        X = df.drop(columns=["dropout"]) if "dropout" in df.columns else df
        logger.info(f"Making predictions on {len(X)} student samples")

        preds = model.predict_proba(X)[:, 1]
        df_out = X.copy()
        df_out["pred_proba_dropout"] = preds

        logger.info(f"Student predictions completed. Displaying first {rows} rows.")
        print(df_out.head(rows).to_string(index=False))
        return df_out

    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        raise
    except ValueError as e:
        logger.error(f"Data validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during student prediction: {e}")
        raise IOError(f"Failed to make student predictions: {e}") from e


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/student_model.pkl")
    parser.add_argument("--input", type=str, default="data/synthetic_student_dropout.csv")
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()
    predict(args.model, args.input, args.rows)