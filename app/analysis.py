"""Survey calculations shared by the dashboard pages.

The same available-answer denominators and positive survey weights used in
notebooks 04 to 07 are applied after every demographic filter.
"""

import numpy as np
import pandas as pd


SAVINGS = {
    "bank_saving": "Financial institution",
    "mobile_money_saving": "Mobile money",
    "group_or_person_saving": "Group or outside-family person",
}
SAVING_COLORS = ["#24587A", "#176B87", "#34796B"]
DIGITAL = {
    "ever_read_text": "Ever read a text message",
    "ever_sent_text": "Ever sent a text message",
    "phone_has_lock": "Phone has a lock",
    "independent_pin_change": "Can change phone PIN/password alone",
}
ACCESS = {
    "reading_typing_phone_barrier": "Reading/typing barrier to phone ownership",
    "reading_typing_smartphone_barrier": "Reading/typing barrier to smartphone ownership",
}
RISKS = {
    "received_unknown_money_request": "Received unknown request for money",
    "sent_money_after_unknown_request": "Sent money after unknown request",
    "stranger_requested_mobile_money_pin": "Stranger asked for mobile-money PIN",
    "sent_to_wrong_number": "Sent mobile money to wrong number",
    "recovered_wrong_number_transfer": "Recovered wrong-number transfer",
}
BARRIERS = {
    "barrier_distance": "Distance",
    "barrier_expense": "Expense",
    "barrier_documentation": "Documentation",
    "barrier_lack_money": "Lack of money",
    "barrier_security": "Security concerns",
}
DEMOGRAPHICS = {
    "Sex": ("female", {1: "Female", 2: "Male"}),
    "Education": ("educ", {1: "Primary or less", 2: "Secondary", 3: "Tertiary or more"}),
    "Income quintile": ("inc_q", {
        1: "Poorest quintile", 2: "Second quintile", 3: "Middle quintile",
        4: "Fourth quintile", 5: "Richest quintile",
    }),
    "Residence": ("urbanicity", {1: "Rural", 2: "Urban"}),
}
EMERGENCY = {1: "Very difficult", 2: "Somewhat difficult", 3: "Not difficult"}
DURATION = {
    1: "Less than two weeks", 2: "About one month",
    3: "About two months", 4: "More than two months",
}
CASH = {
    1: "Merchant accepts cash only", 2: "Digital payment costs more",
    3: "Distrust of digital payments", 4: "Habit of paying cash", 5: "Other reason",
}
BINARY = {**SAVINGS, **DIGITAL, **ACCESS, **RISKS, **BARRIERS, "phone_ownership": "Owns a phone"}


def validate_data(data):
    """Reject an old cleaning export or invalid respondent records early."""
    needed = {
        "wpid_random", "wgt", "age", "female", "educ", "inc_q", "urbanicity",
        "emergency_difficulty", "expense_duration", "cash_payment_reason",
        *BINARY, *(f"{column}_status" for column in BINARY),
    }
    missing = sorted(needed - set(data.columns))
    if missing:
        raise ValueError("Run updated notebook 04. Missing columns: " + ", ".join(missing))
    if data.empty or data.wpid_random.isna().any() or data.wpid_random.duplicated().any():
        raise ValueError("The cleaned file must contain unique, non-empty respondent IDs.")
    numeric = ["wgt", "age", "female", "educ", "inc_q", "urbanicity", *BINARY,
               "emergency_difficulty", "expense_duration", "cash_payment_reason"]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="raise")
    if not np.isfinite(data[["wgt", "age"]]).all().all() or not data.wgt.gt(0).all():
        raise ValueError("Survey weights must be finite and positive, and ages must be recorded.")
    if not data.age.between(15, 99).all():
        raise ValueError("Expected respondents aged 15 to 99.")
    for _, (column, labels) in DEMOGRAPHICS.items():
        if not data[column].isin(labels).all():
            raise ValueError(f"Unexpected demographic codes in {column}.")
    for column in BINARY:
        if not data[column].dropna().isin([0, 1]).all():
            raise ValueError(f"Expected 0, 1 or missing in {column}.")
        if not data[column + "_status"].eq("Answered").equals(data[column].notna()):
            raise ValueError(f"The answer and status fields disagree in {column}.")
    for column, categories in [("emergency_difficulty", EMERGENCY),
                               ("expense_duration", DURATION), ("cash_payment_reason", CASH)]:
        if not data[column].dropna().isin(categories).all():
            raise ValueError(f"Unexpected answer codes in {column}.")
    return data


def filter_data(data, ages, selections):
    """An empty category selection intentionally produces an empty cohort."""
    mask = data.age.between(*ages)
    for column, chosen in selections.items():
        mask &= data[column].isin(chosen)
    return data.loc[mask]


def summary(data, indicators):
    """Return weighted Yes rates and unweighted counts for valid answers."""
    records = []
    for column, label in indicators.items():
        available = data.loc[data[column].isin([0, 1]) & data.wgt.gt(0)]
        weight_sum = float(available.wgt.sum())
        yes_n = int(available[column].eq(1).sum())
        percent = (
            100 * available.loc[available[column].eq(1), "wgt"].sum() / weight_sum
            if weight_sum > 0 else np.nan
        )
        records.append({
            "indicator": column, "label": label, "answered_n": len(available),
            "yes_n": yes_n, "unavailable_n": len(data) - len(available),
            "weight_sum": weight_sum, "weighted_yes_percent": percent,
            "small_group": len(available) < 30,
        })
    return pd.DataFrame(records)


def demographic_summary(data, indicator, group):
    """Use each subgroup's own available answers as its denominator."""
    column, labels = DEMOGRAPHICS[group]
    records = []
    for code, label in labels.items():
        row = summary(data.loc[data[column].eq(code)], {indicator: BINARY[indicator]}).iloc[0].to_dict()
        row["label"] = label
        records.append(row)
    return pd.DataFrame(records)


def distribution(data, column, labels):
    """Describe a categorical answer within its substantive-response group."""
    available = data.loc[data[column].isin(labels) & data.wgt.gt(0)]
    denominator = float(available.wgt.sum())
    records = []
    for code, label in labels.items():
        chosen = available.loc[available[column].eq(code)]
        records.append({
            "code": code, "label": label, "category_n": len(chosen),
            "answered_n": len(available),
            "weighted_percent": 100 * chosen.wgt.sum() / denominator if denominator else np.nan,
            "small_group": len(available) < 30,
        })
    return pd.DataFrame(records)


def savings_by_capability(data, indicator):
    """Only paired substantive answers enter each skill and savings comparison."""
    records = []
    for method, label in SAVINGS.items():
        for answer in [0, 1]:
            subset = data.loc[data[indicator].eq(answer)]
            row = summary(subset, {method: label}).iloc[0].to_dict()
            row["capability_answer"] = "Yes" if answer else "No"
            records.append(row)
    return pd.DataFrame(records)


def savings_overlap(data):
    """Count overlaps using respondents with answers to both saving questions."""
    joint = data.loc[data.mobile_money_saving.isin([0, 1]) & data.group_or_person_saving.isin([0, 1])]
    return distribution(
        joint.assign(overlap=joint.mobile_money_saving * 2 + joint.group_or_person_saving),
        "overlap", {0: "Neither method", 1: "Group/person only", 2: "Mobile money only", 3: "Both methods"},
    )
