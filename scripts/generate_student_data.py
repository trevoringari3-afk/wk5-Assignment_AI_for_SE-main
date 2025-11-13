"""Generate synthetic student dropout dataset.
This script creates a CSV with a reproducible random seed for student dropout prediction.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def generate(path: str = "data/synthetic_student_dropout.csv", n: int = 1000, seed: int = 42):
    """Generate synthetic student dropout data.

    Args:
        path: Output file path
        n: Number of samples to generate
        seed: Random seed for reproducibility

    Raises:
        ValueError: If n is not positive or seed is invalid
        IOError: If file cannot be written
    """
    try:
        # Input validation
        if not isinstance(n, int) or n <= 0:
            raise ValueError(f"Number of samples 'n' must be a positive integer, got {n}")
        if not isinstance(seed, int) or seed < 0:
            raise ValueError(f"Seed must be a non-negative integer, got {seed}")

        logger.info(f"Generating {n} synthetic student samples with seed {seed}")

        rng = np.random.default_rng(seed)

        # Generate features
        age = rng.integers(18, 25, size=n)
        gender = rng.choice(["M", "F"], size=n)
        gpa = rng.uniform(1.0, 4.0, size=n)
        attendance_rate = rng.uniform(0.5, 1.0, size=n)
        study_hours_week = rng.integers(5, 40, size=n)
        family_income = rng.choice(["Low", "Medium", "High"], size=n)
        parental_education = rng.choice(["High School", "Bachelor", "Master", "PhD"], size=n)
        extracurricular_activities = rng.integers(0, 5, size=n)
        previous_failures = rng.integers(0, 3, size=n)

        # synthetic signal: factors influencing dropout
        # Lower GPA, attendance, study hours increase dropout risk
        # Higher income, parental education, activities decrease risk
        income_score = pd.Categorical(family_income, categories=["Low", "Medium", "High"]).codes
        education_score = pd.Categorical(parental_education, categories=["High School", "Bachelor", "Master", "PhD"]).codes

        logits = (-2 +
                  -0.8 * gpa +
                  -2.0 * attendance_rate +
                  -0.05 * study_hours_week +
                  -0.3 * income_score +
                  -0.2 * education_score +
                  -0.4 * extracurricular_activities +
                  0.6 * previous_failures +
                  0.02 * age)

        probs = 1 / (1 + np.exp(-logits))
        dropout = rng.binomial(1, probs)

        df = pd.DataFrame(
            {
                "age": age,
                "gender": gender,
                "gpa": gpa,
                "attendance_rate": attendance_rate,
                "study_hours_week": study_hours_week,
                "family_income": family_income,
                "parental_education": parental_education,
                "extracurricular_activities": extracurricular_activities,
                "previous_failures": previous_failures,
                "dropout": dropout,
            }
        )

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        logger.info(f"Successfully wrote synthetic student data to {out.resolve()}")

    except ValueError as e:
        logger.error(f"Input validation error: {e}")
        raise
    except Exception as e:
        logger.error(f"Unexpected error during student data generation: {e}")
        raise IOError(f"Failed to generate synthetic student data: {e}") from e


if __name__ == "__main__":
    generate()