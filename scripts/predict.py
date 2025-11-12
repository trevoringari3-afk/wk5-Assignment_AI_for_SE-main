"""Load a trained model and run predictions on new data.
Usage: python scripts/predict.py --model models/model.pkl --input data/synthetic_readmission.csv --rows 5
"""
import argparse
import pandas as pd
import joblib


def predict(model_path: str, input_path: str, rows: int = 5):
    model = joblib.load(model_path)
    df = pd.read_csv(input_path)
    X = df.drop(columns=["readmitted_30d"]) if "readmitted_30d" in df.columns else df
    preds = model.predict_proba(X)[:, 1]
    df_out = X.copy()
    df_out["pred_proba_readmit_30d"] = preds
    print(df_out.head(rows).to_string(index=False))
    return df_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="models/model.pkl")
    parser.add_argument("--input", type=str, default="data/synthetic_readmission.csv")
    parser.add_argument("--rows", type=int, default=5)
    args = parser.parse_args()
    predict(args.model, args.input, args.rows)
