"""Approved operational intervention categories for AI-assisted summaries.

These are operational follow-up themes derived from the project notebook
takeaways. They are not diagnoses, treatments, or clinical orders.
"""

from __future__ import annotations

from typing import Final

# Fixed allow-list. Gemini may only recommend from this set.
APPROVED_INTERVENTION_CATEGORIES: Final[tuple[str, ...]] = (
    "Proactive outreach for low satisfaction and long visit gaps",
    "Appointment reminders and flexible rescheduling workflows",
    "Billing transparency and payment-plan options",
    "Encourage patient portal adoption for results and messaging",
)

SUMMARY_LABEL: Final[str] = "AI-assisted operational summary"

SUMMARY_DISCLAIMER: Final[str] = (
    "AI-assisted text for operations planning only. The deterministic ML "
    "churn probability is the source of truth. This is not a diagnosis, "
    "clinical finding, or care directive."
)

FORBIDDEN_PAYLOAD_KEYS: Final[frozenset[str]] = frozenset(
    {
        "patientid",
        "patient_id",
        "name",
        "firstname",
        "lastname",
        "full_name",
        "fullname",
        "email",
        "e-mail",
        "phone",
        "phonenumber",
        "ssn",
        "mrn",
        "medical_record_number",
        "dob",
        "date_of_birth",
        "address",
        "ssn_last4",
    }
)
