"""Streamlit web app for the Indian Logistics Delivery Delay Predictor."""

import json
from pathlib import Path

import altair as alt
import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "delay_pipeline.pkl"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
DATA_PATH = BASE_DIR / "data" / "shipments.csv"

COURIER_PARTNERS = [
    "BlueDart",
    "Delhivery",
    "DTDC",
    "Xpressbees",
    "Ecom Express",
]
ORIGIN_HUBS = [
    "Mumbai",
    "Delhi",
    "Bengaluru",
    "Hyderabad",
    "Chennai",
    "Kolkata",
]
PAYMENT_MODES = ["Prepaid", "COD"]
WEATHER_CONDITIONS = ["Clear", "Rainy", "Foggy"]


@st.cache_resource
def load_pipeline():
    """Load the trained preprocessing and classification pipeline."""
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_shipments() -> pd.DataFrame:
    """Load the synthetic shipments dataset."""
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics() -> dict:
    """Load evaluation metrics for the winning model."""
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def format_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer output names into readable labels."""
    clean = raw_name.replace("num__", "").replace("cat__", "")
    label_map = {
        "distance_km": "Distance (km)",
        "weight_kg": "Weight (kg)",
        "order_value_inr": "Order value (₹)",
    }
    if clean in label_map:
        return label_map[clean]
    for prefix, title in [
        ("courier_partner_", "Courier: "),
        ("origin_hub_", "Hub: "),
        ("payment_mode_", "Payment: "),
        ("weather_condition_", "Weather: "),
    ]:
        if clean.startswith(prefix):
            return title + clean.removeprefix(prefix)
    return clean


def build_feature_weights_df(pipeline) -> tuple[pd.DataFrame, str]:
    """Extract feature coefficients or importances from the trained pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = [
        format_feature_name(name)
        for name in preprocessor.get_feature_names_out()
    ]

    if hasattr(classifier, "coef_"):
        values = classifier.coef_[0]
        metric_label = "Log-odds coefficient"
    elif hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
        metric_label = "Feature importance"
    else:
        return pd.DataFrame(), ""

    weights_df = pd.DataFrame(
        {
            "feature": feature_names,
            "value": values,
            "abs_value": abs(values),
            "direction": [
                "Increases delay risk" if v >= 0 else "Reduces delay risk"
                for v in values
            ],
        }
    ).sort_values("abs_value", ascending=False)
    return weights_df, metric_label


st.set_page_config(
    page_title="Indian Logistics Delivery Delay Predictor",
    page_icon=":material/local_shipping:",
    layout="wide",
)

st.title("Indian Logistics Delivery Delay Predictor")
st.caption(
    "Estimate shipment delay risk across Indian hubs, couriers, and transit conditions."
)

if not MODEL_PATH.exists():
    st.error(
        "Model file not found at `models/delay_pipeline.pkl`. "
        "Run `python generate_data.py` and `python train.py` first.",
        icon=":material/error:",
        title="Model not trained",
    )
    st.stop()

pipeline = load_pipeline()

predict_tab, insights_tab = st.tabs(["Predict Delay", "EDA & Model Insights"])

with predict_tab:
    with st.form("shipment_form"):
        col1, col2 = st.columns(2)

        with col1:
            distance_km = st.number_input(
                "Distance (km)",
                min_value=30,
                max_value=2200,
                value=650,
                step=10,
                format="%d",
                help="Transit distance between origin hub and destination (30–2,200 km).",
                key="distance_km",
            )
            weight_kg = st.number_input(
                "Weight (kg)",
                min_value=0.3,
                max_value=25.0,
                value=2.5,
                step=0.1,
                format="%.2f",
                help="Package weight in kilograms (0.30–25.00 kg).",
                key="weight_kg",
            )
            order_value_inr = st.number_input(
                "Order value (₹)",
                min_value=250,
                max_value=35000,
                value=2500,
                step=100,
                format="%d",
                icon=":material/currency_rupee:",
                help="Declared order value in INR (₹250 to ₹35,000).",
                key="order_value_inr",
            )
            courier_partner = st.selectbox(
                "Courier partner",
                options=COURIER_PARTNERS,
                index=1,
                key="courier_partner",
            )

        with col2:
            origin_hub = st.selectbox(
                "Origin hub",
                options=ORIGIN_HUBS,
                index=0,
                key="origin_hub",
            )
            payment_mode = st.selectbox(
                "Payment mode",
                options=PAYMENT_MODES,
                index=0,
                key="payment_mode",
            )
            weather_condition = st.selectbox(
                "Weather condition",
                options=WEATHER_CONDITIONS,
                index=0,
                key="weather_condition",
            )

        submitted = st.form_submit_button(
            "Predict delivery risk",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        )

    if submitted:
        input_df = pd.DataFrame(
            [
                {
                    "distance_km": int(distance_km),
                    "weight_kg": float(weight_kg),
                    "order_value_inr": int(order_value_inr),
                    "courier_partner": courier_partner,
                    "origin_hub": origin_hub,
                    "payment_mode": payment_mode,
                    "weather_condition": weather_condition,
                }
            ]
        )

        delay_prob = float(pipeline.predict_proba(input_df)[0, 1])
        delay_prob_clamped = max(0.0, min(1.0, delay_prob))
        delay_pct = delay_prob_clamped * 100.0
        is_high_risk = delay_prob_clamped >= 0.5

        if is_high_risk:
            st.error(
                f"Estimated delay probability: **{delay_pct:.2f}%** for a ₹{int(order_value_inr):,} "
                f"{payment_mode} shipment via {courier_partner} from {origin_hub}.",
                icon=":material/warning:",
                title="High Risk of Delay",
            )
        else:
            st.success(
                f"Estimated delay probability: **{delay_pct:.2f}%** for a ₹{int(order_value_inr):,} "
                f"{payment_mode} shipment via {courier_partner} from {origin_hub}.",
                icon=":material/check_circle:",
                title="Likely On-Time",
            )

        st.progress(
            delay_prob_clamped,
            text=f"Delay probability: {delay_pct:.2f}%",
        )

with insights_tab:
    if not DATA_PATH.exists() or not METRICS_PATH.exists():
        st.warning(
            "Dataset or metrics file is missing. Run `python generate_data.py` and `python train.py`.",
            icon=":material/info:",
            title="Insights unavailable",
        )
    else:
        df = load_shipments()
        metrics = load_metrics()

        kpi_cols = st.columns(4)
        kpi_cols[0].metric(
            "Total shipments",
            f"{len(df):,}",
            border=True,
            height="stretch",
        )
        kpi_cols[1].metric(
            "Overall delay rate",
            f"{df['is_delayed'].mean() * 100:.2f}%",
            border=True,
            height="stretch",
        )
        kpi_cols[2].metric(
            f"ROC-AUC ({metrics.get('model_name', 'Model')})",
            f"{metrics['roc_auc']:.4f}",
            border=True,
            height="stretch",
        )
        kpi_cols[3].metric(
            "F1-score",
            f"{metrics['f1_score']:.4f}",
            border=True,
            height="stretch",
        )

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            with st.container(border=True):
                st.subheader("Delay rate by courier partner")
                courier_df = (
                    df.groupby("courier_partner", as_index=False)
                    .agg(
                        delay_rate=("is_delayed", lambda s: s.mean() * 100),
                        shipments=("is_delayed", "count"),
                    )
                    .sort_values("delay_rate", ascending=False)
                )
                courier_chart = (
                    alt.Chart(courier_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X(
                            "courier_partner:N",
                            sort="-y",
                            title="Courier partner",
                        ),
                        y=alt.Y("delay_rate:Q", title="Delay rate (%)"),
                        color=alt.Color(
                            "courier_partner:N",
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("courier_partner:N", title="Courier"),
                            alt.Tooltip("shipments:Q", title="Shipments", format=","),
                            alt.Tooltip("delay_rate:Q", title="Delay rate (%)", format=".2f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(
                    courier_chart,
                    width="stretch",
                    alt="Delay rate by courier partner, highest for Ecom Express and lowest for BlueDart",
                )

        with chart_col2:
            with st.container(border=True):
                st.subheader("Delay rate by weather condition")
                weather_df = (
                    df.groupby("weather_condition", as_index=False)
                    .agg(
                        delay_rate=("is_delayed", lambda s: s.mean() * 100),
                        shipments=("is_delayed", "count"),
                    )
                    .sort_values("delay_rate", ascending=False)
                )
                weather_chart = (
                    alt.Chart(weather_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                    .encode(
                        x=alt.X(
                            "weather_condition:N",
                            sort="-y",
                            title="Weather condition",
                        ),
                        y=alt.Y("delay_rate:Q", title="Delay rate (%)"),
                        color=alt.Color(
                            "weather_condition:N",
                            legend=None,
                        ),
                        tooltip=[
                            alt.Tooltip("weather_condition:N", title="Weather"),
                            alt.Tooltip("shipments:Q", title="Shipments", format=","),
                            alt.Tooltip("delay_rate:Q", title="Delay rate (%)", format=".2f"),
                        ],
                    )
                    .properties(height=320)
                )
                st.altair_chart(
                    weather_chart,
                    width="stretch",
                    alt="Delay rate by weather condition, higher under Foggy and Rainy conditions than Clear weather",
                )

        weights_df, weight_label = build_feature_weights_df(pipeline)
        if not weights_df.empty:
            with st.container(border=True):
                st.subheader(f"Model feature impact ({metrics.get('model_name', 'Model')})")
                feature_chart = (
                    alt.Chart(weights_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
                    .encode(
                        x=alt.X("value:Q", title=weight_label),
                        y=alt.Y(
                            "feature:N",
                            sort=alt.EncodingSortField(
                                field="abs_value", order="descending"
                            ),
                            title="Feature",
                        ),
                        color=alt.Color(
                            "direction:N",
                            title="Effect",
                            scale=alt.Scale(
                                domain=["Increases delay risk", "Reduces delay risk"],
                                range=["#d62728", "#2ca02c"],
                            ),
                        ),
                        tooltip=[
                            alt.Tooltip("feature:N", title="Feature"),
                            alt.Tooltip("value:Q", title=weight_label, format=".4f"),
                            alt.Tooltip("direction:N", title="Effect"),
                        ],
                    )
                    .properties(height=420)
                )
                st.altair_chart(
                    feature_chart,
                    width="stretch",
                    alt="Feature coefficients showing distance and adverse weather increase delay risk most strongly",
                )
