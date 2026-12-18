# Rice Variety Classification Model Card

[中文说明](README.zh-CN.md)  ·  [Portfolio case study (中文)](https://hangyi-data-portfolio.foggycinch32.chatgpt.site/#p3)

## Do better classifications imply better probabilities?

Starting from 3,810 grain measurements, I compared four models using five-fold cross-validation on training data only. Logistic regression had the highest mean Macro F1 (**0.9256**). I then assessed calibration and used SHAP to explain feature contributions.

Held-out accuracy rose from 94.36% to **94.49%**, but the Brier score rose from 0.05080 to 0.05090 (lower is better). Calibration did not improve this probability metric. The chart shows model selection, not test performance.

![Cross-validation by classifier](assets/results.png)

[Quality checks](src/rice_model_card/data.py) · [Selection and calibration](src/rice_model_card/modeling.py) · [Streamlit](app.py) · [Tests](tests/)

Chart source for this run (generated locally): `results/cv_model_comparison.csv` · `results/test_calibration_comparison.csv`

## Data

The project downloads the [UCI Rice (Cammeo and Osmancik) dataset](https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik): 3,810 records, seven numeric morphology features, and a binary variety label. UCI licenses the dataset under CC BY 4.0. The downloader records the source URL, access time, and SHA-256 hashes in `data/raw/source_manifest.json`.

Raw data, processed data, results, trained artifacts, and archives are excluded from Git.

## Workflow

1. Validate schema, row count, missingness, duplicates, ranges, class balance, and IQR outliers.
2. Make a fixed 80/20 stratified train/test split.
3. Tune Logistic Regression, KNN, Random Forest, and Histogram Gradient Boosting with 5-fold stratified CV on the training split only.
4. Select by Macro F1, calibrate the selected model with training-only cross-validation, then evaluate the test set once.
5. Report Macro F1, accuracy, ROC-AUC, PR-AUC, Brier score, log loss, calibration curves, SHAP importance, and a model card.

## Run locally

Use a separate Python 3.11 or 3.12 environment in the repository root. Initial data download requires network access.

```powershell
python -m pip install -e ".[dev]"
python -m rice_model_card.pipeline
python -m streamlit run app.py
```

If automatic download is unavailable, download the UCI archive from the source page, save it as `data/raw/rice_cammeo_osmancik.zip`, then run:

```powershell
python -m rice_model_card.pipeline --skip-download
```

Run tests with `python -m pytest`.

## Responsible use and coursework boundary

This is a clean-room recreation inspired by a university assignment's analytical theme and sequence. It does **not** include University of Sydney course materials, assignment questions, submitted work, team contributions, code, reports, notebooks, or personal information.

This is an explanatory portfolio project, not a grain-quality certification, agricultural production recommendation, causal analysis, or substitute for laboratory validation.
