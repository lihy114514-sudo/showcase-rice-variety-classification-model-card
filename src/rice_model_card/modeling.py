from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import os
import sys

# Windows no longer provides WMIC on many installations; use a deterministic
# local worker count and avoid joblib's noisy physical-core fallback.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FEATURES, PROJECT_ROOT, RANDOM_SEED, TARGET


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: Pipeline
    parameters: dict[str, list[object]]


def numerical_pipeline(estimator: object, scale: bool) -> Pipeline:
    steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)


def model_specs() -> list[ModelSpec]:
    return [
        ModelSpec(
            "Logistic Regression",
            numerical_pipeline(LogisticRegression(random_state=RANDOM_SEED, max_iter=2_000), scale=True),
            {"model__C": [0.01, 0.1, 1.0, 10.0], "model__class_weight": [None, "balanced"]},
        ),
        ModelSpec(
            "K-Nearest Neighbors",
            numerical_pipeline(KNeighborsClassifier(), scale=True),
            {"model__n_neighbors": [3, 5, 7, 11], "model__weights": ["uniform", "distance"], "model__p": [1, 2]},
        ),
        ModelSpec(
            "Random Forest",
            numerical_pipeline(RandomForestClassifier(random_state=RANDOM_SEED, n_jobs=1), scale=False),
            {"model__n_estimators": [200], "model__max_depth": [None, 6], "model__min_samples_leaf": [1, 3], "model__max_features": ["sqrt"]},
        ),
        ModelSpec(
            "Histogram Gradient Boosting",
            numerical_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_SEED), scale=False),
            {"model__learning_rate": [0.03, 0.1], "model__max_leaf_nodes": [7, 15], "model__l2_regularization": [0.0, 1.0]},
        ),
    ]


def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)


def tune_models(train: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, GridSearchCV]]:
    searches: dict[str, GridSearchCV] = {}
    records: list[dict[str, object]] = []
    for spec in model_specs():
        search = GridSearchCV(
            estimator=spec.estimator,
            param_grid=spec.parameters,
            scoring="f1_macro",
            cv=cv_splitter(),
            n_jobs=1,
            refit=True,
            return_train_score=False,
        )
        search.fit(train[FEATURES], train[TARGET])
        searches[spec.name] = search
        records.append(
            {
                "model": spec.name,
                "cv_macro_f1_mean": float(search.best_score_),
                "cv_macro_f1_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                "best_parameters": str(search.best_params_),
            }
        )
    return pd.DataFrame(records).sort_values("cv_macro_f1_mean", ascending=False).reset_index(drop=True), searches


def positive_label(model: Pipeline) -> str:
    return str(model.named_steps["model"].classes_[1])


def evaluate(model: Pipeline | CalibratedClassifierCV, frame: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame, np.ndarray, np.ndarray]:
    predictions = model.predict(frame[FEATURES])
    probabilities = model.predict_proba(frame[FEATURES])
    labels = [str(label) for label in model.classes_]
    positive = labels[1]
    y_binary = frame[TARGET].eq(positive).astype(int)
    positive_probability = probabilities[:, 1]
    metrics = {
        "macro_f1": float(f1_score(frame[TARGET], predictions, average="macro")),
        "accuracy": float(accuracy_score(frame[TARGET], predictions)),
        "roc_auc": float(roc_auc_score(y_binary, positive_probability)),
        "pr_auc": float(average_precision_score(y_binary, positive_probability)),
        "brier_score": float(brier_score_loss(y_binary, positive_probability)),
        "log_loss": float(log_loss(frame[TARGET], probabilities, labels=labels)),
    }
    report = pd.DataFrame(classification_report(frame[TARGET], predictions, labels=labels, output_dict=True, zero_division=0)).T
    return metrics, report, confusion_matrix(frame[TARGET], predictions, labels=labels), positive_probability


def calibrate(model: Pipeline, train: pd.DataFrame) -> CalibratedClassifierCV:
    calibrated = CalibratedClassifierCV(estimator=clone(model), method="sigmoid", cv=cv_splitter())
    calibrated.fit(train[FEATURES], train[TARGET])
    return calibrated


def calibration_table(y_true: pd.Series, probabilities: np.ndarray, positive: str) -> pd.DataFrame:
    observed, predicted = calibration_curve(y_true.eq(positive).astype(int), probabilities, n_bins=10, strategy="quantile")
    return pd.DataFrame({"mean_predicted_probability": predicted, "fraction_positive": observed})


def shap_explanations(model: Pipeline, train: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create bounded global and local SHAP explanations for the selected uncalibrated estimator."""
    try:
        import shap
    except ImportError as exc:
        vendor_dir = PROJECT_ROOT / ".vendor"
        if vendor_dir.exists():
            sys.path.insert(0, str(vendor_dir))
            import shap
        else:
            raise RuntimeError("SHAP is required. Install project dependencies before running the analysis.") from exc

    background = train[FEATURES].sample(n=min(100, len(train)), random_state=RANDOM_SEED)
    sample = train[FEATURES].sample(n=min(200, len(train)), random_state=RANDOM_SEED + 1)
    transformer = Pipeline(model.steps[:-1])
    estimator = model.named_steps["model"]
    background_values = transformer.transform(background)
    sample_values = transformer.transform(sample)
    classes = [str(label) for label in estimator.classes_]
    positive_index = 1

    if isinstance(estimator, LogisticRegression):
        values = shap.LinearExplainer(estimator, background_values)(sample_values).values
    elif isinstance(estimator, (RandomForestClassifier, HistGradientBoostingClassifier)):
        values = shap.TreeExplainer(estimator)(sample_values).values
    else:
        values = shap.PermutationExplainer(estimator.predict_proba, background_values)(sample_values, max_evals=2 * len(FEATURES) + 1).values

    if isinstance(values, list):
        values = values[positive_index]
    elif values.ndim == 3:
        values = values[:, :, positive_index] if values.shape[-1] == len(classes) else values[positive_index]

    global_importance = pd.DataFrame(
        {"feature": FEATURES, "mean_abs_shap": np.abs(values).mean(axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    local = pd.DataFrame(values, columns=FEATURES)
    local.insert(0, "sample_index", sample.index.to_numpy())
    return global_importance, local
