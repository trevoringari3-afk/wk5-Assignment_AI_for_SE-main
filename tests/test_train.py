import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score
from scripts.train import build_pipeline, train
from scripts.generate_synthetic_data import generate


class TestBuildPipeline:
    def test_build_pipeline_structure(self):
        """Test that build_pipeline returns a Pipeline with correct steps."""
        pipe = build_pipeline()
        assert hasattr(pipe, 'steps')
        assert len(pipe.steps) == 2
        assert pipe.steps[0][0] == 'preprocessor'
        assert pipe.steps[1][0] == 'clf'

    def test_build_pipeline_preprocessor(self):
        """Test preprocessor configuration."""
        pipe = build_pipeline()
        preprocessor = pipe.named_steps['preprocessor']
        assert 'num' in preprocessor.named_transformers_
        assert 'cat' in preprocessor.named_transformers_

    def test_build_pipeline_classifier(self):
        """Test classifier configuration."""
        pipe = build_pipeline()
        clf = pipe.named_steps['clf']
        assert clf.__class__.__name__ == 'LogisticRegression'
        assert clf.max_iter == 1000


class TestTrain:
    @pytest.fixture
    def sample_data(self, tmp_path):
        """Create sample data for testing."""
        data_path = tmp_path / "sample_data.csv"
        generate(path=str(data_path), n=500, seed=42)
        return str(data_path)

    def test_train_creates_model_file(self, sample_data, tmp_path):
        """Test that train function creates a model file."""
        model_path = tmp_path / "test_model.pkl"
        result = train(data_path=sample_data, out_path=str(model_path))
        assert model_path.exists()
        assert isinstance(result, dict)
        assert 'precision' in result
        assert 'recall' in result
        assert 'f1' in result

    def test_train_model_loadable(self, sample_data, tmp_path):
        """Test that saved model can be loaded and used."""
        model_path = tmp_path / "test_model.pkl"
        train(data_path=sample_data, out_path=str(model_path))

        model = joblib.load(model_path)
        df = pd.read_csv(sample_data)
        X = df.drop(columns=["readmitted_30d"])
        predictions = model.predict(X)
        assert len(predictions) == len(X)

    def test_train_metrics_calculation(self, sample_data, tmp_path):
        """Test that metrics are calculated correctly."""
        model_path = tmp_path / "test_model.pkl"
        result = train(data_path=sample_data, out_path=str(model_path))

        # Metrics should be floats between 0 and 1
        assert 0 <= result['precision'] <= 1
        assert 0 <= result['recall'] <= 1
        assert 0 <= result['f1'] <= 1

    def test_train_data_split(self, sample_data, tmp_path):
        """Test that data is properly split."""
        model_path = tmp_path / "test_model.pkl"
        train(data_path=sample_data, out_path=str(model_path), test_size=0.2, random_state=42)

        # Model should still be created
        assert model_path.exists()

    def test_train_with_different_parameters(self, sample_data, tmp_path):
        """Test training with different test_size."""
        model_path = tmp_path / "test_model.pkl"
        result = train(data_path=sample_data, out_path=str(model_path), test_size=0.3)
        assert model_path.exists()

    def test_train_pipeline_fitted(self, sample_data, tmp_path):
        """Test that the pipeline is properly fitted."""
        model_path = tmp_path / "test_model.pkl"
        train(data_path=sample_data, out_path=str(model_path))

        model = joblib.load(model_path)
        df = pd.read_csv(sample_data)
        X = df.drop(columns=["readmitted_30d"])

        # Should be able to predict without errors
        preds = model.predict(X)
        proba = model.predict_proba(X)
        assert len(preds) == len(X)
        assert proba.shape[0] == len(X)
        assert proba.shape[1] == 2  # Binary classification

    def test_train_directory_creation(self, tmp_path):
        """Test that model directory is created if it doesn't exist."""
        data_path = tmp_path / "data.csv"
        generate(path=str(data_path), n=200, seed=42)

        model_path = tmp_path / "models" / "nested" / "model.pkl"
        train(data_path=str(data_path), out_path=str(model_path))
        assert model_path.exists()