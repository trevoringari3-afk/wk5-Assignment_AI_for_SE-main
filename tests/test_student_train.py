import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from scripts.train_student import build_student_pipeline, train
from scripts.generate_student_data import generate


class TestBuildStudentPipeline:
    def test_build_student_pipeline_structure(self):
        """Test that build_student_pipeline returns a Pipeline with correct steps."""
        pipe = build_student_pipeline()
        assert hasattr(pipe, 'steps')
        assert len(pipe.steps) == 2
        assert pipe.steps[0][0] == 'preprocessor'
        assert pipe.steps[1][0] == 'clf'

    def test_build_student_pipeline_preprocessor(self):
        """Test student preprocessor configuration."""
        pipe = build_student_pipeline()
        preprocessor = pipe.named_steps['preprocessor']
        assert 'num' in preprocessor.named_transformers_
        assert 'cat' in preprocessor.named_transformers_

    def test_build_student_pipeline_classifier(self):
        """Test student classifier configuration."""
        pipe = build_student_pipeline()
        clf = pipe.named_steps['classifier']
        assert clf.__class__.__name__ == 'LogisticRegression'
        assert clf.max_iter == 1000


class TestStudentTrain:
    @pytest.fixture
    def sample_student_data(self, tmp_path):
        """Create sample student data for testing."""
        data_path = tmp_path / "sample_student_data.csv"
        generate(path=str(data_path), n=500, seed=42)
        return str(data_path)

    def test_train_student_creates_model_file(self, sample_student_data, tmp_path):
        """Test that student train function creates a model file."""
        model_path = tmp_path / "test_student_model.pkl"
        result = train(data_path=sample_student_data, out_path=str(model_path))
        assert model_path.exists()
        assert isinstance(result, dict)
        assert 'precision' in result
        assert 'recall' in result
        assert 'f1' in result

    def test_train_student_model_loadable(self, sample_student_data, tmp_path):
        """Test that saved student model can be loaded and used."""
        model_path = tmp_path / "test_student_model.pkl"
        train(data_path=sample_student_data, out_path=str(model_path))

        model = joblib.load(model_path)
        df = pd.read_csv(sample_student_data)
        X = df.drop(columns=["dropout"])
        predictions = model.predict(X)
        assert len(predictions) == len(X)

    def test_train_student_metrics_calculation(self, sample_student_data, tmp_path):
        """Test that student metrics are calculated correctly."""
        model_path = tmp_path / "test_student_model.pkl"
        result = train(data_path=sample_student_data, out_path=str(model_path))

        # Metrics should be floats between 0 and 1
        assert 0 <= result['precision'] <= 1
        assert 0 <= result['recall'] <= 1
        assert 0 <= result['f1'] <= 1

    def test_train_student_pipeline_fitted(self, sample_student_data, tmp_path):
        """Test that the student pipeline is properly fitted."""
        model_path = tmp_path / "test_student_model.pkl"
        train(data_path=sample_student_data, out_path=str(model_path))

        model = joblib.load(model_path)
        df = pd.read_csv(sample_student_data)
        X = df.drop(columns=["dropout"])

        # Should be able to predict without errors
        preds = model.predict(X)
        proba = model.predict_proba(X)
        assert len(preds) == len(X)
        assert proba.shape[0] == len(X)
        assert proba.shape[1] == 2  # Binary classification

    def test_train_student_directory_creation(self, tmp_path):
        """Test that student model directory is created if it doesn't exist."""
        data_path = tmp_path / "student_data.csv"
        generate(path=str(data_path), n=200, seed=42)

        model_path = tmp_path / "models" / "student" / "nested" / "model.pkl"
        train(data_path=str(data_path), out_path=str(model_path))
        assert model_path.exists()