from __future__ import annotations

import json
from argparse import ArgumentParser

import pandas as pd

from .config import FEATURES, PROCESSED_DIR, RESULTS_DIR, TARGET
from .data import load_dataset, quality_report, split_data, validate_split
from .download import download_data
from .modeling import calibration_table, calibrate, evaluate, shap_explanations, tune_models


def write_model_card(summary: dict[str, object]) -> None:
    metrics = summary["test_metrics"]
    body = f"""# Rice Variety Classification Model Card

## Intended use
An explanatory demonstration of supervised classification on the public UCI Rice (Cammeo and Osmancik) dataset. It is intended for portfolio discussion of data quality, model selection, probability calibration, and explainability.

## Data
The analysis uses seven morphological measurements derived from grain images. Raw data is downloaded from UCI and tracked in a local provenance manifest; it is not committed to Git.

## Model selection
Four candidate models were tuned with five-fold stratified cross-validation on the training split. The selected model was **{summary['selected_model']}**. The 20% test split was held back until final evaluation.

## Locked test metrics
- Macro F1: {metrics['macro_f1']:.3f}
- Accuracy: {metrics['accuracy']:.3f}
- ROC-AUC: {metrics['roc_auc']:.3f}
- PR-AUC: {metrics['pr_auc']:.3f}
- Brier score: {metrics['brier_score']:.3f}
- Log loss: {metrics['log_loss']:.3f}

## Limitations and responsible use
This is not a causal analysis, a grain-quality certification tool, or a substitute for laboratory testing. The data is limited to two labelled varieties and image-derived morphology; performance should not be generalized to other varieties, collection conditions, or real production decisions without validation.
"""
    (RESULTS_DIR / "model_card.md").write_text(body, encoding="utf-8")


def run_pipeline(skip_download: bool = False) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not skip_download:
        download_data()

    data = load_dataset()
    overview, feature_quality, class_distribution = quality_report(data)
    train, test = split_data(data)
    validate_split(train, test)
    data.to_parquet(PROCESSED_DIR / "rice_model_data.parquet", index=False)
    train.to_parquet(PROCESSED_DIR / "train_split.parquet", index=False)
    test.to_parquet(PROCESSED_DIR / "test_split.parquet", index=False)
    overview.to_csv(RESULTS_DIR / "quality_overview.csv", index=False)
    feature_quality.to_csv(RESULTS_DIR / "feature_quality.csv", index=False)
    class_distribution.to_csv(RESULTS_DIR / "class_distribution.csv", index=False)

    comparison, searches = tune_models(train)
    comparison.to_csv(RESULTS_DIR / "cv_model_comparison.csv", index=False)
    selected_name = str(comparison.iloc[0]["model"])
    selected_model = searches[selected_name].best_estimator_
    calibrated = calibrate(selected_model, train)

    uncalibrated_metrics, _, _, uncalibrated_probabilities = evaluate(selected_model, test)
    test_metrics, class_report, matrix, probabilities = evaluate(calibrated, test)
    calibration = calibration_table(test[TARGET], probabilities, str(calibrated.classes_[1]))
    uncalibrated_calibration = calibration_table(test[TARGET], uncalibrated_probabilities, str(selected_model.classes_[1]))
    calibration.insert(0, "variant", "Calibrated")
    uncalibrated_calibration.insert(0, "variant", "Uncalibrated")
    pd.concat([uncalibrated_calibration, calibration], ignore_index=True).to_csv(RESULTS_DIR / "calibration_curve.csv", index=False)
    pd.DataFrame(
        [
            {"variant": "Uncalibrated", **uncalibrated_metrics},
            {"variant": "Calibrated", **test_metrics},
        ]
    ).to_csv(RESULTS_DIR / "test_calibration_comparison.csv", index=False)
    pd.DataFrame([test_metrics]).to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    class_report.to_csv(RESULTS_DIR / "test_class_report.csv")
    labels = [str(label) for label in calibrated.classes_]
    pd.DataFrame(matrix, index=labels, columns=labels).rename_axis("actual").to_csv(RESULTS_DIR / "test_confusion_matrix.csv")
    importance, local_values = shap_explanations(selected_model, train)
    importance.to_csv(RESULTS_DIR / "shap_global_importance.csv", index=False)
    local_values.to_csv(RESULTS_DIR / "shap_local_values.csv", index=False)

    summary = {
        "selected_model": selected_name,
        "selected_parameters": searches[selected_name].best_params_,
        "train_rows": len(train),
        "test_rows": len(test),
        "test_metrics": test_metrics,
        "uncalibrated_test_metrics": uncalibrated_metrics,
    }
    (RESULTS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_model_card(summary)
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = ArgumentParser(description="Run the independent UCI rice model-card project.")
    parser.add_argument("--skip-download", action="store_true", help="Use an ARFF file already in data/raw.")
    args = parser.parse_args()
    run_pipeline(skip_download=args.skip_download)


if __name__ == "__main__":
    main()
