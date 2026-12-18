from __future__ import annotations

import pandas as pd
from sklearn.linear_model import LogisticRegression

from rice_model_card.config import EXPECTED_ROWS, FEATURES, TARGET
from rice_model_card.data import split_data
from rice_model_card.modeling import calibration_table, evaluate, numerical_pipeline


def make_frame() -> pd.DataFrame:
    frame = pd.DataFrame({feature: range(EXPECTED_ROWS) for feature in FEATURES})
    frame[TARGET] = ["Cammeo"] * (EXPECTED_ROWS // 2) + ["Osmancik"] * (EXPECTED_ROWS // 2)
    return frame


def test_evaluation_and_calibration_are_bounded() -> None:
    train, test = split_data(make_frame())
    model = numerical_pipeline(LogisticRegression(max_iter=500), scale=True)
    model.fit(train[FEATURES], train[TARGET])
    metrics, _, _, probabilities = evaluate(model, test)
    assert all(0 <= value <= 1 for name, value in metrics.items() if name != "log_loss")
    assert metrics["log_loss"] >= 0
    curve = calibration_table(test[TARGET], probabilities, "Osmancik")
    assert curve["mean_predicted_probability"].between(0, 1).all()
