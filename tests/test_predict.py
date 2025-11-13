import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import io
import sys
from scripts.predict import predict
from scripts.generate_synthetic_data import generate
from scripts.train import train


class TestPredict:
    @pytest.fixture
    def trained_model(self, tmp_path):
        """Create a trained model for testing."""
        data_path = tmp_path / "train_data.csv"
        model_path = tmp_path / "model.pkl"

        generate(path=str(data_path), n=500, seed=42)
        train(data_path=str(data_path), out_path=str(model_path))

        return str(model_path)

    @pytest.fixture
    def test_data(self, tmp_path):
        """Create test data for prediction."""
        data_path = tmp_path / "test_data.csv"
        generate(path=str(data_path), n=100, seed=123)
        return str(data_path)

    def test_predict_with_target_column(self, trained_model, test_data, capsys):
        """Test prediction when data includes target column."""
        predict(model_path=trained_model, input_path=test_data, rows=5)

        captured = capsys.readouterr()
        assert "pred_proba_readmit_30d" in captured.out
        # Should print 5 rows
        lines = captured.out.strip().split('\n')
        assert len(lines) >= 6  # Header + 5 data rows

    def test_predict_without_target_column(self, trained_model, tmp_path, capsys):
        """Test prediction when data doesn't include target column."""
        # Create data without target column
        df = pd.DataFrame({
            'age': np.random.randint(18, 90, 50),
            'gender': np.random.choice(['M', 'F'], 50),
            'prior_admissions': np.random.randint(0, 5, 50),
            'comorbidity_score': np.random.randint(0, 10, 50),
            'length_of_stay': np.random.randint(1, 20, 50)
        })
        data_path = tmp_path / "no_target.csv"
        df.to_csv(data_path, index=False)

        predict(model_path=trained_model, input_path=str(data_path), rows=3)

        captured = capsys.readouterr()
        assert "pred_proba_readmit_30d" in captured.out

    def test_predict_returns_dataframe(self, trained_model, test_data):
        """Test that predict returns a DataFrame."""
        result = predict(model_path=trained_model, input_path=test_data, rows=5)
        assert isinstance(result, pd.DataFrame)
        assert "pred_proba_readmit_30d" in result.columns

    def test_predict_proba_values(self, trained_model, test_data):
        """Test that predicted probabilities are valid."""
        result = predict(model_path=trained_model, input_path=test_data, rows=10)
        proba_col = result["pred_proba_readmit_30d"]
        assert proba_col.between(0, 1).all()

    def test_predict_rows_parameter(self, trained_model, test_data, capsys):
        """Test that rows parameter controls output."""
        predict(model_path=trained_model, input_path=test_data, rows=2)
        captured = capsys.readouterr()
        lines = captured.out.strip().split('\n')
        assert len(lines) == 3  # Header + 2 data rows

    def test_predict_data_integrity(self, trained_model, test_data):
        """Test that original data columns are preserved."""
        original_df = pd.read_csv(test_data)
        result = predict(model_path=trained_model, input_path=test_data, rows=5)

        original_cols = set(original_df.columns)
        if "readmitted_30d" in original_cols:
            original_cols.remove("readmitted_30d")

        result_cols = set(result.columns) - {"pred_proba_readmit_30d"}
        assert original_cols == result_cols

    def test_predict_model_loading(self, trained_model, test_data):
        """Test that model can be loaded and used."""
        # This should not raise an exception
        result = predict(model_path=trained_model, input_path=test_data, rows=1)
        assert len(result) > 0

    def test_predict_output_format(self, trained_model, test_data, capsys):
        """Test that output is properly formatted."""
        predict(model_path=trained_model, input_path=test_data, rows=1)
        captured = capsys.readouterr()

        # Should contain column headers
        assert "age" in captured.out
        assert "gender" in captured.out
        assert "pred_proba_readmit_30d" in captured.out