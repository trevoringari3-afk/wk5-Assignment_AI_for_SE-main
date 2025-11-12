"""Generate a small synthetic dataset for patient readmission.
This script creates a CSV with a reproducible random seed.
"""
import pandas as pd
import numpy as np
from pathlib import Path


def generate(path: str = "data/synthetic_readmission.csv", n: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 90, size=n)
    gender = rng.choice(["M", "F"], size=n)
    prior_admissions = rng.integers(0, 5, size=n)
    comorbidity_score = rng.integers(0, 10, size=n)
    length_of_stay = rng.integers(1, 20, size=n)
    # synthetic signal: higher prior_admissions and comorbidity increase readmission
    logits = -3 + 0.03 * age + 0.6 * prior_admissions + 0.25 * comorbidity_score + 0.05 * length_of_stay
    probs = 1 / (1 + np.exp(-logits))
    readmit = rng.binomial(1, probs)

    df = pd.DataFrame(
        {
            "age": age,
            "gender": gender,
            "prior_admissions": prior_admissions,
            "comorbidity_score": comorbidity_score,
            "length_of_stay": length_of_stay,
            "readmitted_30d": readmit,
        }
    )

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Wrote synthetic data to {out.resolve()}")


if __name__ == "__main__":
    generate()
