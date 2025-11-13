import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import io
import sys
from scripts.predict_student import predict
from scripts.generate_student_data import generate
from scripts.train_student import train


class TestStudentPredict:
    @pytest.fixture
    def trained_student_model(self, tmp_path):
        """Create a trained student model for testing."""
        data_path = tmp_path / "train_student_data.csv"
        model_path = tmp_path / "student_model.pkl"

        generate(path=str(data_path), n=500, seed=42)
        train(data_path=str(data_path), out_path=str(model_path))

        return str(model_path)

    @pytest.fixture
    def test_student_data(self, tmp_path):
        """Create test student data for prediction."""
        data_path = tmp_path / "test_student_data.csv"
        generate(path=str(data_path), n=100, seed=123)
        return str(data_path)

    def test_predict_student_with_target_column(self, trained_student_model, test_student_data, capsys):
        """Test student prediction when data includes target column."""
        predict(model_path=trained_student_model, input_path=test_student_data, rows=5)

        captured = capsys.readouterr()
        assert "pred_proba_dropout" in captured.out
        # Should print 5 rows
        lines = captured.out.strip().split('\n')
        assert len(lines) >= 6  # Header + 5 data rows

    def test_predict_student_without_target_column(self, trained_student_model, tmp_path, capsys):
        """Test student prediction when data doesn't include target column."""
        # Create data without target column
        df = pd.DataFrame({
            'age': np.random.randint(18, 25, 50),
            'gender': np.random.choice(['M', 'F'], 50),
            'gpa': np.random.uniform(1.0, 4.0, 50),
            'attendance_rate': np.random.uniform(0.5, 1.0, 50),
            'study_hours_week': np.random.randint(5, 40, 50),
            'family_income': np.random.choice(['Low', 'Medium', 'High'], 50),
            'parental_education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], 50),
            'extracurricular_activities': np.random.randint(0, 5, 50),
            'previous_failures': np.random.randint(0, 3, 50)
        })
        data_path = tmp_path / "no_dropout.csv"
        df.to_csv(data_path, index=False)

        predict(model_path=trained_student_model, input_path=str(data_path), rows=3)

        captured = capsys.readouterr()
        assert "pred_proba_dropout" in captured.out

    def test_predict_student_returns_dataframe(self, trained_student_model, test_student_data):
        """Test that student predict returns a DataFrame."""
        result = predict(model_path=trained_student_model, input_path=test_student_data, rows=5)
        assert isinstance(result, pd.DataFrame)
        assert "pred_proba_dropout" in result.columns

    def test_predict_student_proba_values(self, trained_student_model, test_student_data):
        """Test that student predicted probabilities are valid."""
        result = predict(model_path=trained_student_model, input_path=test_student_data, rows=10)
        proba_col = result["pred_proba_dropout"]
        assert proba_col.between(0, 1).all()

    def test_predict_student_rows_parameter(self, trained_student_model, test_student_data, capsys):
        """Test that rows parameter controls student output."""
        predict(model_path=trained_student_model, input_path=test_student_data, rows=2)
        captured = capsys.readouterr()
        lines = captured.out.strip().split('\n')
        assert len(lines) == 3  # Header + 2 data rows

    def test_predict_student_data_integrity(self, trained_student_model, test_student_data):
        """Test that original student data columns are preserved."""
        original_df = pd.read_csv(test_student_data)
        result = predict(model_path=trained_student_model, input_path=test_student_data, rows=5)

        original_cols = set(original_df.columns)
        if "dropout" in original_cols:
            original_cols.remove("dropout")

        result_cols = set(result.columns) - {"pred_proba_dropout"}
        assert original_cols == result_cols

    def test_predict_student_model_loading(self, trained_student_model, test_student_data):
        """Test that student model can be loaded and used."""
        # This should not raise an exception
        result = predict(model_path=trained_student_model, input_path=test_student_data, rows=1)
        assert len(result) > 0

    def test_predict_student_output_format(self, trained_student_model, test_student_data, capsys):
        """Test that student output is properly formatted."""
        predict(model_path=trained_student_model, input_path=test_student_data, rows=1)
        captured = capsys.readouterr()

        # Should contain column headers
        assert "age" in captured.out
        assert "gender" in captured.out
        assert "pred_proba_dropout" in captured.out