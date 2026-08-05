"""Column schema and constants for the patient churn dataset.

All column names are taken from ``richellew-patientchurn-eda.ipynb`` outputs.
"""

from __future__ import annotations

from typing import Final

TARGET_COLUMN: Final[str] = "Churned"
ID_COLUMN: Final[str] = "PatientID"
DATE_COLUMN: Final[str] = "Last_Interaction_Date"

RAW_COLUMNS: Final[tuple[str, ...]] = (
    "PatientID",
    "Age",
    "Gender",
    "State",
    "Tenure_Months",
    "Specialty",
    "Insurance_Type",
    "Visits_Last_Year",
    "Missed_Appointments",
    "Days_Since_Last_Visit",
    "Last_Interaction_Date",
    "Overall_Satisfaction",
    "Wait_Time_Satisfaction",
    "Staff_Satisfaction",
    "Provider_Rating",
    "Avg_Out_Of_Pocket_Cost",
    "Billing_Issues",
    "Portal_Usage",
    "Referrals_Made",
    "Distance_To_Facility_Miles",
    "Churned",
)

CATEGORICAL_COLUMNS: Final[tuple[str, ...]] = (
    "Gender",
    "State",
    "Specialty",
    "Insurance_Type",
)

SATISFACTION_COLUMNS: Final[tuple[str, ...]] = (
    "Overall_Satisfaction",
    "Wait_Time_Satisfaction",
    "Staff_Satisfaction",
    "Provider_Rating",
)

# Columns present after FeatureEngineer.transform (excludes ID, date, target).
NUMERIC_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "Age",
    "Tenure_Months",
    "Visits_Last_Year",
    "Missed_Appointments",
    "Days_Since_Last_Visit",
    "Overall_Satisfaction",
    "Wait_Time_Satisfaction",
    "Staff_Satisfaction",
    "Provider_Rating",
    "Avg_Out_Of_Pocket_Cost",
    "Billing_Issues",
    "Portal_Usage",
    "Referrals_Made",
    "Distance_To_Facility_Miles",
    "Days_Since_Last_Interaction",
    "Missed_Rate",
    "Portal_Usage_Per_Visit",
    "Avg_Satisfaction_Score",
)

FEATURE_COLUMNS: Final[tuple[str, ...]] = CATEGORICAL_COLUMNS + NUMERIC_FEATURE_COLUMNS

RANDOM_STATE: Final[int] = 42
TEST_SIZE: Final[float] = 0.2
