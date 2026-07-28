"""
SmartForecast Studio — AI-Powered Sales Forecasting for Any Business
"""
import io
import os
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", category=UserWarning, message="X has feature names")

import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from src import config
from src.data_preprocessing import run as load_kaggle_and_clean
from src.feature_engineering import run as add_kaggle_time_features
from src.generic_pipeline import (
    to_standard_schema, engineer_features, time_based_split,
    train_random_forest, predict_with_confidence,
)

st.set_page_config(
    page_title="SmartForecast Studio",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling — colorful, elegant, glowing
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    :root {
        --accent: #6366F1;
        --accent2: #A855F7;
        --accent3: #EC4899;
        --teal: #0D9488;
        --amber: #D97706;
        --accent-hover: #4F46E5;
        --heading: #0F1E36;
        --body-text: #334E68;
        --card-bg: #F0F4F8;
        --card-border: #CBD5E1;
        --page-bg: #E2E8F0;
    }

    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"]  { font-family: 'Inter', sans-serif; }
    .stApp { background: linear-gradient(180deg, #E2E8F0 0%, #EAF0F7 100%); }

    h1, h2, h3, h4, h5, h6 { color: var(--heading) !important; }
    p, span, label, .stMarkdown { color: var(--body-text); }

    /* ---------- Brand bar ---------- */
    .brand-bar {
        display: flex; align-items: center; gap: 0.9rem;
        padding: 0.9rem 1.4rem; margin-bottom: 1.1rem;
        background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 14px;
        box-shadow: 0 4px 20px rgba(99,102,241,0.15);
    }
    .brand-mark {
        width: 48px; height: 48px; border-radius: 12px;
        background: linear-gradient(135deg, var(--accent) 0%, var(--accent2) 55%, var(--accent3) 100%);
        display: flex; align-items: center; justify-content: center;
        color: white; font-weight: 800; font-size: 1.15rem; letter-spacing: 0.5px;
        flex-shrink: 0;
        box-shadow: 0 0 18px rgba(168,85,247,0.55);
    }
    .brand-text h1 {
        font-size: 1.4rem; font-weight: 800; margin: 0;
        background: linear-gradient(90deg, var(--accent), var(--accent3));
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        line-height: 1.2;
    }
    .brand-text p {
        font-size: 0.85rem; color: var(--body-text); margin: 0; font-weight: 500;
    }
    .brand-badge {
        margin-left: auto;
        background: linear-gradient(90deg, var(--accent), var(--accent2));
        color: #FFFFFF;
        padding: 0.35rem 0.9rem; border-radius: 999px; font-size: 0.78rem;
        font-weight: 700; white-space: nowrap;
        box-shadow: 0 0 14px rgba(99,102,241,0.45);
    }

    /* ---------- Mode radio ---------- */
    div[role="radiogroup"] { gap: 0.5rem; }

    /* ---------- Loading / spinner ---------- */
    div[data-testid="stSpinner"] > div { color: var(--accent) !important; font-weight: 600; }
    div[data-testid="stSpinner"] svg { color: var(--accent) !important; }

    /* ---------- KPI cards (each with its own accent + glow) ---------- */
    .kpi-card {
        background: var(--card-bg); border: 1px solid var(--card-border);
        border-radius: 14px; padding: 1.1rem 1.3rem; transition: all 0.22s ease;
        box-shadow: 0 2px 8px rgba(15,30,54,0.06);
        position: relative; overflow: hidden;
    }
    .kpi-card::before {
        content: ''; position: absolute; top: 0; left: 0; right: 0; height: 4px;
    }
    .kpi-card.c1::before { background: linear-gradient(90deg, #6366F1, #A855F7); }
    .kpi-card.c2::before { background: linear-gradient(90deg, #0D9488, #34D399); }
    .kpi-card.c3::before { background: linear-gradient(90deg, #D97706, #FBBF24); }
    .kpi-card.c4::before { background: linear-gradient(90deg, #EC4899, #F472B6); }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 28px rgba(99,102,241,0.28);
    }
    .kpi-label { font-size: 0.8rem; color: var(--body-text); font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
    .kpi-value { font-size: 1.7rem; color: var(--heading); font-weight: 800; margin-top: 0.2rem; }
    .kpi-delta-pos { color: #0D9488; font-size: 0.85rem; font-weight: 700; }
    .kpi-delta-neg { color: #DC2626; font-size: 0.85rem; font-weight: 700; }
    .kpi-delta-flat { color: #64748B; font-size: 0.85rem; font-weight: 700; }

    /* ---------- Section headers ---------- */
    .section-title {
        font-size: 1.2rem; font-weight: 700; color: var(--heading); margin: 0.2rem 0 0.9rem 0;
        display: flex; align-items: center; gap: 0.6rem;
    }
    .section-title::before {
        content: ''; width: 5px; height: 1.2rem;
        background: linear-gradient(180deg, var(--accent), var(--accent3));
        border-radius: 3px; display: inline-block;
        box-shadow: 0 0 8px rgba(99,102,241,0.5);
    }

    /* ---------- Onboarding step cards ---------- */
    .step-card {
        background: var(--card-bg); border: 1px solid var(--card-border); border-radius: 14px;
        padding: 1.25rem; height: 100%; transition: all 0.22s ease;
        box-shadow: 0 2px 8px rgba(15,30,54,0.05);
    }
    .step-card:hover {
        box-shadow: 0 10px 24px rgba(168,85,247,0.25);
        transform: translateY(-4px);
    }
    .step-number {
        width: 30px; height: 30px; border-radius: 9px;
        background: linear-gradient(135deg, var(--accent), var(--accent2));
        color: white; display: flex; align-items: center; justify-content: center;
        font-weight: 700; font-size: 0.9rem; margin-bottom: 0.6rem;
        box-shadow: 0 0 10px rgba(99,102,241,0.5);
    }
    .step-card h4 { color: var(--heading) !important; margin: 0 0 0.3rem 0; font-size: 1.02rem; }
    .step-card p { color: var(--body-text); font-size: 0.9rem; margin: 0; line-height: 1.45; }

    /* ---------- Insight / narrative panel ---------- */
    .insight-panel {
        background: linear-gradient(135deg, #EEF2FF 0%, #FDF2FF 100%);
        border: 1px solid #DDD6FE; border-radius: 16px; padding: 1.5rem 1.7rem;
        line-height: 1.7; color: var(--body-text); font-size: 0.97rem;
        box-shadow: 0 4px 18px rgba(168,85,247,0.12);
    }
    .insight-panel b {
        background: linear-gradient(90deg, var(--accent), var(--accent3));
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }

    /* ---------- Tabs ---------- */
    button[data-baseweb="tab"] { font-weight: 600; font-size: 0.97rem; color: var(--body-text); }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--accent-hover) !important;
    }
    div[data-baseweb="tab-highlight"] {
        background: linear-gradient(90deg, var(--accent), var(--accent3)) !important;
        height: 3px !important;
        box-shadow: 0 0 10px rgba(99,102,241,0.6);
    }
    div[data-baseweb="tab-border"] { background-color: var(--card-border) !important; }

    /* ---------- Alerts ---------- */
    div[data-testid="stAlert"] { border-radius: 14px; }

    /* ---------- Glowing buttons ---------- */
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px; font-weight: 700; border: none; color: white;
        background: linear-gradient(90deg, var(--accent) 0%, var(--accent2) 100%);
        padding: 0.55rem 1.3rem;
        box-shadow: 0 0 0 rgba(99,102,241,0);
        transition: all 0.25s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        box-shadow: 0 0 24px rgba(168,85,247,0.65), 0 0 8px rgba(99,102,241,0.5);
        transform: translateY(-2px);
        background: linear-gradient(90deg, var(--accent-hover) 0%, var(--accent3) 100%);
        color: white;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #6366F1, #A855F7, #EC4899);
        background-size: 200% auto;
        animation: shine 4s linear infinite;
    }
    @keyframes shine {
        0% { background-position: 0% center; }
        100% { background-position: 200% center; }
    }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #F0F4F8 0%, #E9EEF5 100%);
        border-right: 1px solid var(--card-border);
    }
    section[data-testid="stSidebar"] h3 { color: var(--heading) !important; }
    section[data-testid="stSidebar"] label { color: var(--body-text) !important; }

    /* ---------- Dataframes ---------- */
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--card-border); border-radius: 14px; overflow: hidden;
    }

    /* ---------- Slider ---------- */
    div[data-testid="stSlider"] div[role="slider"] {
        background: linear-gradient(135deg, var(--accent), var(--accent2)) !important;
        box-shadow: 0 0 10px rgba(99,102,241,0.6) !important;
    }
    div[data-testid="stSlider"] > div > div > div {
        background: linear-gradient(90deg, var(--accent), var(--accent2)) !important;
    }

    /* ---------- Selectbox / file uploader ---------- */
    div[data-baseweb="select"] > div { border-color: var(--card-border) !important; }
    section[data-testid="stFileUploaderDropzone"] {
        background: var(--card-bg);
        border: 2px dashed var(--accent2); border-radius: 14px;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Brand bar
# ---------------------------------------------------------------------------

st.markdown("""
<div class="brand-bar">
    <div class="brand-mark">SF</div>
    <div class="brand-text">
        <h1>SmartForecast Studio</h1>
        <p>AI-powered sales forecasting &amp; business intelligence</p>
    </div>
    <div class="brand-badge">Random Forest Engine</div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Mode selection
# ---------------------------------------------------------------------------

mode = st.radio(
    "Choose how to start:",
    [
        "Try Live Demo (sample retail data)",
        "Upload My Own Sales Data",
    ],
    index=0,
    horizontal=True,
)

with st.expander("How SmartForecast Studio works", expanded=False):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("""<div class="step-card"><div class="step-number">1</div>
        <h4>Bring your data</h4>
        <p>Upload a CSV export from Shopify, Square, Excel, or any POS system
        — just a date and a sales column.</p></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown("""<div class="step-card"><div class="step-number">2</div>
        <h4>We learn the patterns</h4>
        <p>A Random Forest model learns your seasonality, trends, and
        promotional effects — with an honest confidence range, not a guess.</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown("""<div class="step-card"><div class="step-number">3</div>
        <h4>Get decisions, not just charts</h4>
        <p>Anomaly alerts, store rankings, a what-if simulator, and a
        plain-English summary you can act on immediately.</p></div>""",
        unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading and preparing sample retail data...")
def get_demo_data():
    df = load_kaggle_and_clean()
    df = add_kaggle_time_features(df)
    return df


@st.cache_resource(show_spinner="Training forecasting model on sample data...")
def get_demo_model(df):
    from src.train_model import time_based_split as kaggle_split
    X_train, X_test, y_train, y_test, test_data = kaggle_split(df)
    if os.path.exists(config.MODEL_PATH):
        model = joblib.load(config.MODEL_PATH)
    else:
        model = train_random_forest(X_train, y_train)
        os.makedirs(config.MODELS_DIR, exist_ok=True)
        joblib.dump(model, config.MODEL_PATH)
    preds, lower, upper = predict_with_confidence(model, X_test)
    test_data = test_data.copy()
    test_data["predicted_sales"] = preds
    test_data["lower_bound"] = lower
    test_data["upper_bound"] = upper
    test_data["residual"] = test_data["sales"] - test_data["predicted_sales"]
    test_data = test_data.rename(columns={"store_nbr": "store_id"})
    return model, X_test, test_data


@st.cache_data(show_spinner="Analyzing your data and training a custom model...")
def run_custom_pipeline(file_bytes, date_col, target_col, group_col, promo_col):
    raw = pd.read_csv(io.BytesIO(file_bytes))
    std_df = to_standard_schema(raw, date_col, target_col,
                                 group_col if group_col != "None" else None,
                                 promo_col if promo_col != "None" else None)
    feat_df = engineer_features(std_df)
    X_train, X_test, y_train, y_test, test_data, cutoff = time_based_split(feat_df)
    model = train_random_forest(X_train, y_train)
    preds, lower, upper = predict_with_confidence(model, X_test)
    test_data = test_data.copy()
    test_data["predicted_sales"] = preds
    test_data["lower_bound"] = lower
    test_data["upper_bound"] = upper
    test_data["residual"] = test_data["sales"] - test_data["predicted_sales"]
    has_groups = std_df["store_id"].nunique() > 1
    has_promo = (std_df["onpromotion"] != 0).any()
    return model, X_test, test_data, has_groups, has_promo


# ---------------------------------------------------------------------------
# Load data depending on mode
# ---------------------------------------------------------------------------

ready = False
has_groups, has_promo = True, True

if (mode or "Try Live Demo (sample retail data)").startswith("Try Live Demo"):
    df = get_demo_data()
    model, X_test, test_data = get_demo_model(df)
    ready = True

else:
    st.markdown("#### Upload your sales data")
    uploaded = st.file_uploader(
        "CSV file with at least a date column and a sales/revenue column",
        type=["csv"],
    )

    if uploaded is not None:
        file_bytes = uploaded.getvalue()
        preview_df = pd.read_csv(io.BytesIO(file_bytes), nrows=20)
        st.caption("Preview of your file:")
        st.dataframe(preview_df.head(5), use_container_width=True)

        all_cols = preview_df.columns.tolist()
        c1, c2, c3, c4 = st.columns(4)
        date_col = c1.selectbox("Date column", all_cols)
        target_col = c2.selectbox(
            "Sales/revenue column",
            all_cols,
            index=all_cols.index("sales") if "sales" in all_cols else 1,
        )
        group_col = c3.selectbox("Store/category column (optional)", ["None"] + all_cols)
        promo_col = c4.selectbox("Promotion column (optional)", ["None"] + all_cols)

        if st.button("Generate Forecast", type="primary"):
            try:
                model, X_test, test_data, has_groups, has_promo = run_custom_pipeline(
                    file_bytes, date_col, target_col, group_col, promo_col
                )
                st.session_state["custom_ready"] = True
                st.session_state["custom_results"] = (model, X_test, test_data, has_groups, has_promo)
            except ValueError as e:
                st.error(str(e))

    if st.session_state.get("custom_ready"):
        model, X_test, test_data, has_groups, has_promo = st.session_state["custom_results"]
        ready = True

# ---------------------------------------------------------------------------
# Shared dashboard rendering
# ---------------------------------------------------------------------------

if ready:
    st.sidebar.markdown("### Filters")
    if has_groups:
        store_options = ["All"] + sorted(test_data["store_id"].astype(str).unique().tolist())
        selected_store = st.sidebar.selectbox("Store / Category", store_options)
    else:
        selected_store = "All"

    st.sidebar.markdown("---")
    st.sidebar.markdown("### What-If Promotion Simulator")
    if has_promo:
        promo_change_pct = st.sidebar.slider(
            "Adjust promotion activity", -50, 100, 0, 5, format="%d%%",
            help="Simulate more/less promotional activity and see the forecast shift.",
        )
    else:
        promo_change_pct = 0
        st.sidebar.caption("No promotion column detected — simulator disabled for this dataset.")

    view = test_data if selected_store == "All" else test_data[test_data["store_id"].astype(str) == selected_store]

    daily_actual = view.groupby("date")["sales"].sum()
    daily_pred = view.groupby("date")["predicted_sales"].sum()
    daily_lower = view.groupby("date")["lower_bound"].sum()
    daily_upper = view.groupby("date")["upper_bound"].sum()

    total_sales = daily_actual.sum()
    avg_daily = daily_actual.mean()
    half = max(len(daily_actual) // 2, 1)
    first_half, second_half = daily_actual.iloc[:half].mean(), daily_actual.iloc[half:].mean()
    growth = ((second_half - first_half) / first_half * 100) if first_half else 0
    ss_res = (view["residual"] ** 2).sum()
    ss_tot = ((view["sales"] - view["sales"].mean()) ** 2).sum()
    r2_score = 1 - (ss_res / ss_tot) if ss_tot else 0
    mae = view["residual"].abs().mean()

    st.markdown("## Live Demo Forecast Results")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""<div class="kpi-card c1"><div class="kpi-label">Total Actual Sales</div>
        <div class="kpi-value">${total_sales:,.0f}</div></div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""<div class="kpi-card c2"><div class="kpi-label">Total Forecast Sales</div>
        <div class="kpi-value">${daily_pred.sum():,.0f}</div></div>""", unsafe_allow_html=True)
    with col3:
        st.markdown(f"""<div class="kpi-card c3"><div class="kpi-label">Average Daily Sales</div>
        <div class="kpi-value">${avg_daily:,.0f}</div></div>""", unsafe_allow_html=True)
    with col4:
        st.markdown(f"""<div class="kpi-card c4"><div class="kpi-label">Model Accuracy</div>
        <div class="kpi-value">{r2_score:.1%}</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(
        ["Sales Forecast", "Anomalies", "Download Report"]
    )

    with tab1:
        st.markdown('<div class="section-title">Actual Sales vs Predicted Sales</div>', unsafe_allow_html=True)

        forecast_chart = go.Figure()

        forecast_chart.add_trace(go.Scatter(
            x=daily_actual.index,
            y=daily_actual.values,
            mode="lines",
            name="Actual Sales",
            line=dict(color="#0F1E36", width=3),
        ))

        forecast_chart.add_trace(go.Scatter(
            x=daily_pred.index,
            y=daily_pred.values,
            mode="lines",
            name="Predicted Sales",
            line=dict(color="#6366F1", width=3, dash="dash"),
        ))

        forecast_chart.add_trace(go.Scatter(
            x=daily_upper.index,
            y=daily_upper.values,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))

        forecast_chart.add_trace(go.Scatter(
            x=daily_lower.index,
            y=daily_lower.values,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(168, 85, 247, 0.18)",
            name="Confidence Range",
            hoverinfo="skip",
        ))

        forecast_chart.update_layout(
            template="plotly_white",
            height=500,
            hovermode="x unified",
            xaxis_title="Date",
            yaxis_title="Sales",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter, sans-serif", color="#0F1E36"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )

        st.plotly_chart(forecast_chart, use_container_width=True)
        st.caption(f"Average forecast error: ${mae:,.2f}")

        trend_word = "climbing" if growth > 2 else "declining" if growth < -2 else "holding steady"
        narrative = (
            f"Total sales came to <b>${total_sales:,.0f}</b>, averaging <b>${avg_daily:,.0f} per day</b>, "
            f"with the overall trend <b>{trend_word}</b> ({growth:+.1f}% between the first and second "
            f"half of the period). The model explains about <b>{r2_score*100:.1f}%</b> of the variation "
            f"in daily sales, with an average forecast error of <b>${mae:,.2f}</b>."
        )
        st.markdown(f'<div class="insight-panel">{narrative}</div>', unsafe_allow_html=True)

    with tab2:
        st.markdown('<div class="section-title">Unusual Sales Days</div>', unsafe_allow_html=True)

        residual_std = view["residual"].std()
        anomalies = view[
            view["residual"].abs() > 2 * residual_std
        ].copy()

        if anomalies.empty:
            st.success("No unusual sales records were found.")
        else:
            anomalies["Status"] = np.where(
                anomalies["residual"] > 0,
                "Above Forecast",
                "Below Forecast",
            )

            anomalies = anomalies[
                ["date", "store_id", "sales", "predicted_sales", "residual", "Status"]
            ].sort_values("date", ascending=False)

            anomalies.columns = [
                "Date", "Store", "Actual Sales",
                "Forecast Sales", "Difference", "Status"
            ]

            st.warning(f"{len(anomalies):,} unusual sales records found.")
            st.dataframe(anomalies.head(100), use_container_width=True)

    with tab3:
        st.markdown('<div class="section-title">Download Forecast Results</div>', unsafe_allow_html=True)

        report = view[
            ["date", "store_id", "sales", "predicted_sales",
             "lower_bound", "upper_bound", "residual"]
        ].copy()

        report.columns = [
            "Date", "Store", "Actual Sales", "Forecast Sales",
            "Lower Range", "Upper Range", "Difference"
        ]

        st.download_button(
            "Download CSV Report",
            report.to_csv(index=False).encode("utf-8"),
            file_name="smartforecast_report.csv",
            mime="text/csv",
        )

        st.dataframe(report.head(100), use_container_width=True)