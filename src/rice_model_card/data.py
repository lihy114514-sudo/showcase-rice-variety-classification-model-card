from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split

from .config import ARFF_NAME, EXPECTED_ROWS, FEATURES, RANDOM_SEED, RAW_DIR, TARGET, TEST_SIZE


class SchemaError(ValueError):
    pass


def preview_dataset(path: Path, nrows: int = 5) -> pd.DataFrame:
    """Load a small sample only for initial manual inspection."""
    return load_dataset(path).head(nrows)


def load_dataset(path: Path = RAW_DIR / ARFF_NAME) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m rice_model_card.download` first.")
    values, _ = arff.loadarff(path)
    frame = pd.DataFrame(values)
    frame.columns = [str(column) for column in frame.columns]
    if "Class" not in frame.columns:
        raise SchemaError("The UCI ARFF file has no `Class` target column.")
    for column in frame.select_dtypes(include="object").columns:
        frame[column] = frame[column].map(lambda value: value.decode("utf-8") if isinstance(value, bytes) else value)
    missing = set(FEATURES) - set(frame.columns)
    if missing:
        raise SchemaError(f"UCI Rice file is missing expected features: {sorted(missing)}")
    if len(frame) != EXPECTED_ROWS:
        raise SchemaError(f"Expected {EXPECTED_ROWS} rows from the official UCI dataset, found {len(frame)}.")
    renamed = frame.loc[:, [*FEATURES, "Class"]].rename(columns={"Class": TARGET})
    for feature in FEATURES:
        renamed[feature] = pd.to_numeric(renamed[feature], errors="coerce")
    return renamed


def quality_report(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return feature quality, label distribution, and data-set level checks."""
    feature_rows: list[dict[str, object]] = []
    for feature in FEATURES:
        values = frame[feature]
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()
        feature_rows.append(
            {
                "feature": feature,
                "dtype": str(values.dtype),
                "missing_count": int(values.isna().sum()),
                "minimum": float(values.min()),
                "maximum": float(values.max()),
                "mean": float(values.mean()),
                "iqr_outlier_count": int(outliers),
            }
        )
    overview = pd.DataFrame(
        [
            {"check": "rows", "value": int(len(frame))},
            {"check": "columns", "value": int(len(frame.columns))},
            {"check": "duplicate_rows", "value": int(frame.duplicated().sum())},
            {"check": "missing_cells", "value": int(frame.isna().sum().sum())},
            {"check": "classes", "value": int(frame[TARGET].nunique())},
        ]
    )
    distribution = frame[TARGET].value_counts().rename_axis(TARGET).reset_index(name="records")
    return overview, pd.DataFrame(feature_rows), distribution


def split_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train, test = train_test_split(
        frame,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=frame[TARGET],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def validate_split(train: pd.DataFrame, test: pd.DataFrame) -> None:
    if len(train) + len(test) != EXPECTED_ROWS:
        raise AssertionError("Split rows do not reconstruct the source dataset.")
    if set(train[TARGET].unique()) != set(test[TARGET].unique()):
        raise AssertionError("Stratified split must retain every class in both sets.")
