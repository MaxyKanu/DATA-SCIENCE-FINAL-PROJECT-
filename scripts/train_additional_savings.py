"""Fit and evaluate two separate demographic models using the cleaned survey."""
import json
from pathlib import Path
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["age", "female", "educ", "inc_q", "urbanicity"]
data = pd.read_csv(ROOT / "data/processed/findex_sl_clean.csv")
results = {}
for target in ["bank_saving", "group_or_person_saving"]:
    rows = data.dropna(subset=FEATURES + [target, "wgt"])
    rows = rows[rows[target].isin([0, 1]) & rows.wgt.gt(0)]
    train, test = train_test_split(rows, test_size=.2, stratify=rows[target], random_state=42)
    # Scale age using training data. Treat each demographic category separately.
    def design(frame):
        matrix = pd.get_dummies(frame[FEATURES], columns=FEATURES[1:], dtype=float)
        matrix["age"] = (frame.age - train.age.mean()) / train.age.std()
        return matrix

    x = design(train)
    model = LogisticRegression(max_iter=1000).fit(x, train[target], sample_weight=train.wgt)
    probabilities = model.predict_proba(design(test).reindex(columns=x.columns, fill_value=0))[:, 1]
    results[target] = dict(coef=dict(zip(x.columns, model.coef_[0])), intercept=model.intercept_[0],
        mean=train.age.mean(), sd=train.age.std(), ages=[int(train.age.min()), int(train.age.max())],
        training=len(train), tested=len(test), positives=int(test[target].sum()),
        auc=roc_auc_score(test[target], probabilities),
        accuracy=float(((probabilities >= .5) == test[target]).mean()),
        baseline=float((test[target] == train[target].mode()[0]).mean()))
(ROOT / "outputs/models/additional_savings.json").write_text(json.dumps(results, indent=2))
