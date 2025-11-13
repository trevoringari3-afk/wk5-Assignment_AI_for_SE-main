import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import os
from scripts.generate_student_data import generate


class TestGenerateStudentData:
    def test_generate_creates_file(self):
        """Test that student generate function creates a CSV file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_student_data.csv"
            generate(path=str(path), n=100, seed=42)
            assert path.exists()

    def test_generate_student_data_structure(self):
        """Test that generated student data has correct columns and shape."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_student_data.csv"
            n = 500
            generate(path=str(path), n=n, seed=42)

            df = pd.read_csv(path)
            expected_columns = ["age", "gender", "gpa", "attendance_rate", "study_hours_week",
                              "family_income", "parental_education", "extracurricular_activities",
                              "previous_failures", "dropout"]
            assert list(df.columns) == expected_columns
            assert len(df) == n

    def test_generate_student_data_types(self):
        """Test that student data has correct types."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_student_data.csv"
            generate(path=str(path), n=100, seed=42)

            df = pd.read_csv(path)
            assert df["age"].dtype == "int64"
            assert df["gender"].dtype == "object"
            assert df["gpa"].dtype == "float64"
            assert df["attendance_rate"].dtype == "float64"
            assert df["dropout"].dtype == "int64"

    def test_generate_student_reproducibility(self):
        """Test that student data generation is reproducible with same seed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path1 = Path(tmpdir) / "test_student_data1.csv"
            path2 = Path(tmpdir) / "test_student_data2.csv"

            generate(path=str(path1), n=100, seed=42)
            generate(path=str(path2), n=100, seed=42)

            df1 = pd.read_csv(path1)
            df2 = pd.read_csv(path2)

            pd.testing.assert_frame_equal(df1, df2)

    def test_generate_student_value_ranges(self):
        """Test that generated student values are within expected ranges."""
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "test_student_data.csv"
            generate(path=str(path), n=1000, seed=42)

            df = pd.read_csv(path)
            assert df["age"].between(18, 24).all()
            assert df["gender"].isin(["M", "F"]).all()
            assert df["gpa"].between(1.0, 4.0).all()
            assert df["attendance_rate"].between(0.5, 1.0).all()
            assert df["study_hours_week"].between(5, 39).all()
            assert df["family_income"].isin(["Low", "Medium", "High"]).all()
            assert df["parental_education"].isin(["High School", "Bachelor", "Master", "PhD"]).all()
            assert df["extracurricular_activities"].between(0, 4).all()
            assert df["previous_failures"].between(0, 2).all()
            assert df["dropout"].isin([0, 1]).all()

    def test_generate_student_directory_creation(self):
        """Test that parent directories are created if they don't exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_path = Path(tmpdir) / "data" / "student" / "nested" / "test.csv"
            generate(path=str(nested_path), n=50, seed=42)
            assert nested_path.exists()
            df = pd.read_csv(nested_path)
            assert len(df) == 50