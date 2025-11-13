"""
Model monitoring and performance tracking for AI Development Workflow.
"""
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import json
import joblib
from sklearn.metrics import precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ModelMonitor:
    """Monitor model performance and detect drift."""

    def __init__(self, model_path: str, model_name: str, reference_data_path: str = None):
        self.model_path = Path(model_path)
        self.model_name = model_name
        self.reference_data_path = reference_data_path
        self.monitoring_data_path = Path("monitoring") / f"{model_name}_metrics.json"
        self.monitoring_data_path.parent.mkdir(exist_ok=True)

        # Load model
        try:
            self.model = joblib.load(model_path)
            logger.info(f"Loaded model {model_name} from {model_path}")
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            raise

        # Load or initialize monitoring data
        self.load_monitoring_data()

    def load_monitoring_data(self):
        """Load existing monitoring data or initialize new."""
        if self.monitoring_data_path.exists():
            try:
                with open(self.monitoring_data_path, 'r') as f:
                    self.monitoring_data = json.load(f)
                logger.info(f"Loaded monitoring data for {self.model_name}")
            except Exception as e:
                logger.warning(f"Failed to load monitoring data: {e}")
                self.monitoring_data = self.initialize_monitoring_data()
        else:
            self.monitoring_data = self.initialize_monitoring_data()

    def initialize_monitoring_data(self):
        """Initialize monitoring data structure."""
        return {
            "model_name": self.model_name,
            "model_path": str(self.model_path),
            "created_at": datetime.now().isoformat(),
            "last_updated": datetime.now().isoformat(),
            "performance_history": [],
            "drift_alerts": [],
            "prediction_counts": {
                "total": 0,
                "last_24h": 0,
                "last_7d": 0
            }
        }

    def record_prediction(self, features: dict, prediction: float, actual: float = None):
        """Record a prediction for monitoring."""
        timestamp = datetime.now()

        prediction_record = {
            "timestamp": timestamp.isoformat(),
            "features": features,
            "prediction": prediction,
            "actual": actual
        }

        # Update counts
        self.monitoring_data["prediction_counts"]["total"] += 1
        self.monitoring_data["prediction_counts"]["last_24h"] += 1
        self.monitoring_data["prediction_counts"]["last_7d"] += 1

        # Store prediction (in practice, you'd want to limit storage)
        if "predictions" not in self.monitoring_data:
            self.monitoring_data["predictions"] = []

        self.monitoring_data["predictions"].append(prediction_record)

        # Keep only last 1000 predictions to avoid memory issues
        if len(self.monitoring_data["predictions"]) > 1000:
            self.monitoring_data["predictions"] = self.monitoring_data["predictions"][-1000:]

        self.monitoring_data["last_updated"] = timestamp.isoformat()
        self.save_monitoring_data()

    def evaluate_performance(self, test_data_path: str):
        """Evaluate model performance on test data."""
        try:
            df = pd.read_csv(test_data_path)

            # Determine target column
            if "readmitted_30d" in df.columns:
                target_col = "readmitted_30d"
            elif "dropout" in df.columns:
                target_col = "dropout"
            else:
                raise ValueError("No target column found in test data")

            X = df.drop(columns=[target_col])
            y_true = df[target_col]

            # Make predictions
            y_pred_proba = self.model.predict_proba(X)[:, 1]
            y_pred = (y_pred_proba >= 0.5).astype(int)

            # Calculate metrics
            precision = precision_score(y_true, y_pred)
            recall = recall_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)

            # Record performance
            performance_record = {
                "timestamp": datetime.now().isoformat(),
                "test_data_path": test_data_path,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "sample_size": len(df)
            }

            self.monitoring_data["performance_history"].append(performance_record)
            self.monitoring_data["last_updated"] = datetime.now().isoformat()
            self.save_monitoring_data()

            logger.info(f"Performance evaluation completed for {self.model_name}: F1={f1:.3f}")

            return performance_record

        except Exception as e:
            logger.error(f"Performance evaluation failed: {e}")
            raise

    def check_drift(self, threshold: float = 0.1):
        """Check for model drift based on recent performance."""
        if len(self.monitoring_data["performance_history"]) < 2:
            return False, "Insufficient performance history"

        # Get recent performance
        recent = self.monitoring_data["performance_history"][-1]
        baseline = self.monitoring_data["performance_history"][0]  # Use first as baseline

        # Check for significant drop in F1 score
        f1_drop = baseline["f1"] - recent["f1"]

        if f1_drop > threshold:
            alert = {
                "timestamp": datetime.now().isoformat(),
                "alert_type": "performance_drift",
                "message": f"F1 score dropped by {f1_drop:.3f} (threshold: {threshold})",
                "baseline_f1": baseline["f1"],
                "current_f1": recent["f1"]
            }

            self.monitoring_data["drift_alerts"].append(alert)
            self.save_monitoring_data()

            logger.warning(f"Drift detected for {self.model_name}: {alert['message']}")
            return True, alert["message"]

        return False, "No drift detected"

    def save_monitoring_data(self):
        """Save monitoring data to disk."""
        try:
            with open(self.monitoring_data_path, 'w') as f:
                json.dump(self.monitoring_data, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save monitoring data: {e}")

    def get_summary(self):
        """Get monitoring summary."""
        return {
            "model_name": self.model_name,
            "total_predictions": self.monitoring_data["prediction_counts"]["total"],
            "performance_evaluations": len(self.monitoring_data["performance_history"]),
            "drift_alerts": len(self.monitoring_data["drift_alerts"]),
            "last_updated": self.monitoring_data["last_updated"]
        }


def create_monitoring_report(models_dir: str = "models", output_path: str = "monitoring/report.html"):
    """Create an HTML monitoring report for all models."""
    models_dir = Path(models_dir)
    monitoring_dir = Path("monitoring")

    html_content = f"""
    <html>
    <head>
        <title>AI Model Monitoring Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .model-card {{ border: 1px solid #ddd; padding: 15px; margin: 10px 0; border-radius: 5px; }}
            .metric {{ display: inline-block; margin: 5px 10px 5px 0; }}
            .alert {{ color: red; font-weight: bold; }}
            h1, h2 {{ color: #333; }}
        </style>
    </head>
    <body>
        <h1>AI Model Monitoring Report</h1>
        <p>Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
    """

    # Check each model
    for model_file in models_dir.glob("*.pkl"):
        model_name = model_file.stem
        monitoring_file = monitoring_dir / f"{model_name}_metrics.json"

        html_content += f"<div class='model-card'><h2>{model_name}</h2>"

        if monitoring_file.exists():
            try:
                with open(monitoring_file, 'r') as f:
                    data = json.load(f)

                html_content += f"""
                <div class='metric'>Total Predictions: {data['prediction_counts']['total']}</div>
                <div class='metric'>Performance Evaluations: {len(data['performance_history'])}</div>
                <div class='metric'>Drift Alerts: {len(data['drift_alerts'])}</div>
                <div class='metric'>Last Updated: {data['last_updated']}</div>
                """

                if data['drift_alerts']:
                    html_content += "<div class='alert'>⚠️ Drift Detected!</div>"

                # Show recent performance
                if data['performance_history']:
                    recent = data['performance_history'][-1]
                    html_content += f"""
                    <h3>Recent Performance</h3>
                    <div class='metric'>Precision: {recent['precision']:.3f}</div>
                    <div class='metric'>Recall: {recent['recall']:.3f}</div>
                    <div class='metric'>F1: {recent['f1']:.3f}</div>
                    """

            except Exception as e:
                html_content += f"<div class='alert'>Error loading monitoring data: {e}</div>"
        else:
            html_content += "<div class='alert'>No monitoring data available</div>"

        html_content += "</div>"

    html_content += "</body></html>"

    # Save report
    output_path = Path(output_path)
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, 'w') as f:
        f.write(html_content)

    logger.info(f"Monitoring report saved to {output_path}")
    return str(output_path)


if __name__ == "__main__":
    # Example usage
    monitor = ModelMonitor("models/model.pkl", "healthcare")
    print("Monitoring summary:", monitor.get_summary())

    # Create report
    create_monitoring_report()