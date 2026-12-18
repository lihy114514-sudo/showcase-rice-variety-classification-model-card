from __future__ import annotations

import pandas as pd

from rice_model_card.config import EXPECTED_ROWS, FEATURES, TARGET
from rice_model_card.data import quality_report, split_data, validate_split


def make_frame() -> pd.DataFrame:
    data = pd.DataFrame({feature: range(EXPECTED_ROWS) for feature in FEATURES})
    data[TARGET] = ["Cammeo", "Osmancik"] * (EXPECTED_ROWS // 2)
    return data


def test_quality_report_contains_expected_checks() -> None:
    overview, features, distribution = quality_report(make_frame())
    assert int(overview.loc[overview["check"].eq("rows"), "value"].iloc[0]) == EXPECTED_ROWS
    assert len(features) == len(FEATURES)
    assert distribution["records"].sum() == EXPECTED_ROWS


def test_split_is_stratified_and_reconstructs_source() -> None:
    train, test = split_data(make_frame())
    validate_split(train, test)
    assert len(train) + len(test) == EXPECTED_ROWS
    assert set(train[TARGET]) == set(test[TARGET]) == {"Cammeo", "Osmancik"}
