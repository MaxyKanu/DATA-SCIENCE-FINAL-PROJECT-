"""Estimate reported mobile-money saving for eligible 2024 survey profiles."""

from numbers import Integral
from pathlib import Path

import joblib
import pandas as pd


# Use the same order and codes as notebook 06. Age covers the observed
# evaluation population, including the oldest person in the held-out group.
INPUT_RANGES = {
    "age": (15, 85),
    "female": (1, 2),          # 1 female, 2 male
    "educ": (1, 3),            # Primary or less, secondary, tertiary or higher
    "inc_q": (1, 5),           # Household income quintile, poorest to richest
    "urbanicity": (1, 2),      # 1 rural, 2 urban
    "ever_read_text": (0, 1),  # Derived yes/no fields use 1 yes, 0 no
    "phone_has_lock": (0, 1),
}

MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "outputs/models/mobile_saving_capability_logistic.joblib"
)


def load_model(path=MODEL_PATH):
    """Load the trusted fitted pipeline saved by notebook 06 once at startup."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Run notebook 06 to create the saved model at {path}.")
    model = joblib.load(path)
    if list(model.feature_names_in_) != list(INPUT_RANGES) or list(model.classes_) != [0, 1]:
        raise ValueError("Select the seven-input capability model from notebook 06.")
    return model


def probability_of_mobile_saving(model, profile):
    """Return a probability from 0 to 1 for one complete, eligible profile."""
    if set(profile) != set(INPUT_RANGES):
        raise ValueError("Supply exactly the seven model inputs listed in INPUT_RANGES.")
    for field, (minimum, maximum) in INPUT_RANGES.items():
        value = profile[field]
        if isinstance(value, bool) or not isinstance(value, Integral) or not minimum <= value <= maximum:
            raise ValueError(f"{field} must be a whole number from {minimum} to {maximum}.")

    # Use column names so the pipeline applies its original scaling and encoding.
    row = pd.DataFrame([profile], columns=list(INPUT_RANGES))
    yes_column = list(model.classes_).index(1)
    return float(model.predict_proba(row)[0, yes_column])
