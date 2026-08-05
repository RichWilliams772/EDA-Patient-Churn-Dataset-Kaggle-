"""Helpers to build synthetic patient churn rows matching the notebook schema."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data.schema import RAW_COLUMNS, TARGET_COLUMN


def make_synthetic_dataset(
    n_samples: int = 200,
    *,
    random_state: int = 42,
    churn_rate: float = 0.65,
) -> pd.DataFrame:
    """Generate a synthetic dataframe with the notebook's column schema.

    Used for unit tests and local smoke training when the Kaggle CSV is absent.
    Values are drawn to resemble observed dtypes/ranges from notebook outputs;
    they are not the real Kaggle rows.
    """
    rng = np.random.default_rng(random_state)

    genders = np.asarray(["Female", "Male"])
    states = np.asarray(["PA", "GA", "MI", "FL", "CA", "NY", "TX", "OH"])
    specialties = np.asarray(
        [
            "Pediatrics",
            "Internal Medicine",
            "General Practice",
            "Cardiology",
            "Dermatology",
        ]
    )
    insurance = np.asarray(["Medicaid", "Self-Pay", "Private", "Medicare"])

    days_since = rng.integers(0, 800, size=n_samples)
    base = pd.Timestamp("2024-01-01")
    last_dates = [base - pd.Timedelta(days=int(d)) for d in days_since]

    overall = rng.uniform(1.0, 5.0, size=n_samples)
    wait = rng.uniform(1.0, 5.0, size=n_samples)
    staff = rng.uniform(1.0, 5.0, size=n_samples)
    provider = rng.uniform(1.0, 5.0, size=n_samples)
    missed = rng.integers(0, 8, size=n_samples)
    visits = rng.integers(0, 20, size=n_samples)

    # Soft label signal from satisfaction + recency (for learnable tests).
    risk = (
        (5.0 - overall) * 0.25
        + (days_since / 800.0) * 0.35
        + (missed / 8.0) * 0.25
        + rng.normal(0, 0.15, size=n_samples)
    )
    threshold = np.quantile(risk, 1.0 - churn_rate)
    churned = (risk >= threshold).astype(int)

    df = pd.DataFrame(
        {
            "PatientID": [f"C{20000 + i}" for i in range(n_samples)],
            "Age": rng.integers(18, 90, size=n_samples),
            "Gender": rng.choice(genders, size=n_samples),
            "State": rng.choice(states, size=n_samples),
            "Tenure_Months": rng.integers(1, 180, size=n_samples),
            "Specialty": rng.choice(specialties, size=n_samples),
            "Insurance_Type": rng.choice(insurance, size=n_samples),
            "Visits_Last_Year": visits,
            "Missed_Appointments": missed,
            "Days_Since_Last_Visit": days_since,
            "Last_Interaction_Date": last_dates,
            "Overall_Satisfaction": np.round(overall, 1),
            "Wait_Time_Satisfaction": np.round(wait, 1),
            "Staff_Satisfaction": np.round(staff, 1),
            "Provider_Rating": np.round(provider, 1),
            "Avg_Out_Of_Pocket_Cost": rng.integers(50, 2500, size=n_samples),
            "Billing_Issues": rng.integers(0, 2, size=n_samples),
            "Portal_Usage": rng.integers(0, 15, size=n_samples),
            "Referrals_Made": rng.integers(0, 6, size=n_samples),
            "Distance_To_Facility_Miles": np.round(
                rng.uniform(0.5, 60.0, size=n_samples), 1
            ),
            TARGET_COLUMN: churned,
        }
    )
    df["Last_Interaction_Date"] = pd.to_datetime(df["Last_Interaction_Date"]).dt.strftime(
        "%Y-%m-%d"
    )
    return df.loc[:, list(RAW_COLUMNS)]


def write_synthetic_csv(path: str | Path, n_samples: int = 200) -> Path:
    """Write a synthetic CSV to ``path`` and return the path."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    make_synthetic_dataset(n_samples=n_samples).to_csv(out, index=False)
    return out
