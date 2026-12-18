from __future__ import annotations

import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from rice_model_card.config import FEATURES, PROCESSED_DIR, RESULTS_DIR, TARGET


st.set_page_config(page_title="Rice Variety Model Card", page_icon="Rice", layout="wide")


@st.cache_data
def read_csv(name: str, **kwargs: object) -> pd.DataFrame | None:
    path = RESULTS_DIR / name
    return pd.read_csv(path, **kwargs) if path.exists() else None


@st.cache_data
def read_data() -> pd.DataFrame | None:
    path = PROCESSED_DIR / "rice_model_data.parquet"
    return pd.read_parquet(path) if path.exists() else None


def pending() -> None:
    st.info("Analysis artifacts are not available yet. Run `python -m rice_model_card.pipeline` from the project root.")


data = read_data()
page = st.sidebar.radio("View", ["Overview", "Data Quality", "Model Comparison", "Explainability", "Model Card"])

if page == "Overview":
    st.title("Rice Variety Classification")
    st.caption("A reproducible UCI tabular-ML project with calibration, explainability, and model governance.")
    summary_path = RESULTS_DIR / "run_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        left, middle, right = st.columns(3)
        left.metric("Selected model", summary["selected_model"])
        middle.metric("Locked test macro F1", f"{summary['test_metrics']['macro_f1']:.3f}")
        right.metric("Locked test ROC-AUC", f"{summary['test_metrics']['roc_auc']:.3f}")
    else:
        pending()
    st.warning("This project is an explanatory portfolio demonstration, not a grain-quality certification or production decision system.")

elif page == "Data Quality":
    st.title("Data Quality")
    overview = read_csv("quality_overview.csv")
    feature_quality = read_csv("feature_quality.csv")
    distribution = read_csv("class_distribution.csv")
    if overview is None or feature_quality is None or distribution is None:
        pending()
    else:
        st.dataframe(overview, use_container_width=True, hide_index=True)
        left, right = st.columns(2)
        left.plotly_chart(px.bar(distribution, x=TARGET, y="records", color=TARGET, title="Class distribution"), use_container_width=True)
        right.plotly_chart(px.bar(feature_quality, x="iqr_outlier_count", y="feature", orientation="h", title="IQR outlier count"), use_container_width=True)
        st.dataframe(feature_quality, use_container_width=True, hide_index=True)
        if data is not None:
            st.dataframe(data.head(10), use_container_width=True)

elif page == "Model Comparison":
    st.title("Model Comparison & Calibration")
    comparison = read_csv("cv_model_comparison.csv")
    calibration = read_csv("calibration_curve.csv")
    metrics = read_csv("test_calibration_comparison.csv")
    matrix = read_csv("test_confusion_matrix.csv", index_col=0)
    if comparison is None or calibration is None or metrics is None:
        pending()
    else:
        st.plotly_chart(px.bar(comparison, x="model", y="cv_macro_f1_mean", color="model", title="5-fold training CV Macro F1"), use_container_width=True)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
        st.plotly_chart(px.line(calibration, x="mean_predicted_probability", y="fraction_positive", color="variant", markers=True, title="Reliability curve on locked test set"), use_container_width=True)
        st.dataframe(metrics, use_container_width=True, hide_index=True)
        if matrix is not None:
            heatmap = go.Figure(go.Heatmap(z=matrix.values, x=matrix.columns, y=matrix.index, colorscale="Greens"))
            heatmap.update_layout(title="Calibrated model confusion matrix", xaxis_title="Predicted", yaxis_title="Actual")
            st.plotly_chart(heatmap, use_container_width=True)

elif page == "Explainability":
    st.title("Explainability")
    importance = read_csv("shap_global_importance.csv")
    local = read_csv("shap_local_values.csv")
    if importance is None or local is None:
        pending()
    else:
        st.plotly_chart(px.bar(importance.sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature", orientation="h", title="Global mean absolute SHAP value"), use_container_width=True)
        selected = st.selectbox("Explanation sample", local["sample_index"].tolist())
        sample_values = local.loc[local["sample_index"].eq(selected), FEATURES].melt(var_name="feature", value_name="shap_value")
        st.plotly_chart(px.bar(sample_values, x="feature", y="shap_value", title="Local SHAP contribution"), use_container_width=True)

else:
    st.title("Model Card")
    card = RESULTS_DIR / "model_card.md"
    if card.exists():
        st.markdown(card.read_text(encoding="utf-8"))
    else:
        pending()
