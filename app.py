"""Streamlit serving application for the Car Price Prediction MLOps Pipeline.

Features:
- Live MSRP valuation with log-target inversion (np.expm1) and estimated price range.
- Dynamic categorical dropdowns populated from the reference car dataset.
- Production payload and prediction logging for data drift tracking.
- Interactive model metadata, multi-criteria benchmark, and lineage inspector.
- Real-time data drift monitoring dashboard.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)

MODEL_PATH = Path(__file__).parent / "models" / "model.pkl"
SELECTION_PATH = Path(__file__).parent / "reports" / "model_selection.json"
METRICS_PATH = Path(__file__).parent / "reports" / "metrics.json"
RAW_DATA_PATH = Path(__file__).parent / "data" / "raw" / "car_MSRP_cleaned.csv"

FEATURES = [
    "make",
    "model",
    "year",
    "engine_fuel_type",
    "engine_hp",
    "engine_cylinders",
    "transmission_type",
    "driven_wheels",
    "number_of_doors",
    "market_category",
    "vehicle_size",
    "vehicle_style",
    "highway_mpg",
    "city_mpg",
    "popularity",
]

st.set_page_config(
    page_title="AutoValuate AI | Car MSRP MLOps Portal",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for a sleek automotive dashboard look
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 60%, #0284c7 100%);
        padding: 1.75rem 2rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.5rem;
        border: 1px solid rgba(255, 255, 255, 0.1);
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.25);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.4rem 0 0 0;
        color: #cbd5e1;
        font-size: 1rem;
    }
    .price-card {
        background: linear-gradient(135deg, #064e3b 0%, #047857 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        text-align: center;
        border: 1px solid #10b981;
        box-shadow: 0 8px 20px rgba(4, 120, 87, 0.2);
        margin-top: 1rem;
    }
    .price-card .label {
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #a7f3d0;
        font-weight: 600;
    }
    .price-card .amount {
        font-size: 2.75rem;
        font-weight: 800;
        margin: 0.25rem 0;
    }
    .price-card .subtext {
        font-size: 0.9rem;
        color: #d1fae5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.rename(
        columns={"MSRP (Manufacturer's suggested retail Price)": "MSRP"},
        inplace=True,
    )
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    df = df.drop_duplicates().reset_index(drop=True)
    for col in ["engine_hp", "engine_cylinders", "number_of_doors"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    if "engine_fuel_type" in df.columns:
        df["engine_fuel_type"] = df["engine_fuel_type"].fillna(df["engine_fuel_type"].mode()[0])
    if "market_category" in df.columns:
        df["market_category"] = df["market_category"].fillna("Unknown")
    return df


@st.cache_data
def load_reference_options():
    """Load unique vehicle attributes from dataset to populate clean UI dropdowns."""
    source_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else RAW_DATA_PATH
    if source_path.exists():
        df = _clean_dataframe(pd.read_csv(source_path))
        make_models = (
            df.groupby("make")["model"]
            .apply(lambda s: sorted(s.dropna().unique().tolist()))
            .to_dict()
        )
        return {
            "df": df,
            "makes": sorted(df["make"].dropna().unique().tolist()),
            "make_models": make_models,
            "fuel_types": sorted(df["engine_fuel_type"].dropna().unique().tolist()),
            "transmissions": sorted(df["transmission_type"].dropna().unique().tolist()),
            "driven_wheels": sorted(df["driven_wheels"].dropna().unique().tolist()),
            "market_categories": sorted(df["market_category"].dropna().unique().tolist()),
            "vehicle_sizes": sorted(df["vehicle_size"].dropna().unique().tolist()),
            "vehicle_styles": sorted(df["vehicle_style"].dropna().unique().tolist()),
        }

    # Fallback options if CSV is not yet available
    return {
        "df": None,
        "makes": ["Toyota", "Honda", "BMW", "Ford", "Audi", "Chevrolet", "Porsche"],
        "make_models": {
            "Toyota": ["Camry", "Corolla", "RAV4"],
            "Honda": ["Civic", "Accord", "CR-V"],
            "BMW": ["3 Series", "1 Series M", "X5"],
            "Ford": ["Mustang", "F-150", "Focus"],
            "Audi": ["A4", "Q5", "R8"],
            "Chevrolet": ["Malibu", "Camaro", "Silverado 1500"],
            "Porsche": ["911", "Cayenne", "Macan"],
        },
        "fuel_types": [
            "regular unleaded",
            "premium unleaded (required)",
            "premium unleaded (recommended)",
            "flex-fuel (unleaded/E85)",
            "diesel",
            "electric",
        ],
        "transmissions": ["AUTOMATIC", "MANUAL", "AUTOMATED_MANUAL", "DIRECT_DRIVE"],
        "driven_wheels": ["front wheel drive", "rear wheel drive", "all wheel drive", "four wheel drive"],
        "market_categories": ["Unknown", "Luxury", "Performance", "Luxury,Performance", "Crossover", "Hatchback"],
        "vehicle_sizes": ["Compact", "Midsize", "Large"],
        "vehicle_styles": ["Sedan", "Coupe", "4dr SUV", "4dr Hatchback", "Convertible", "Pickup"],
    }


@st.cache_resource
def load_champion_model():
    if not MODEL_PATH.exists():
        # Cloud deployment fallback: auto-train champion if raw dataset exists
        if RAW_DATA_PATH.exists():
            from sklearn.compose import ColumnTransformer
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import OneHotEncoder, StandardScaler

            raw_data = _clean_dataframe(pd.read_csv(RAW_DATA_PATH)).dropna(subset=["msrp"])
            X = raw_data[FEATURES]
            y = np.log1p(raw_data["msrp"])

            cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
            num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", StandardScaler(), num_cols),
                    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ],
                remainder="drop",
            )
            fallback_pipeline = Pipeline([
                ("Preprocessor", preprocessor),
                ("Model", RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)),
            ])
            fallback_pipeline.fit(X, y)
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(fallback_pipeline, MODEL_PATH)
            return fallback_pipeline
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reports():
    selection, metrics = None, None
    if SELECTION_PATH.exists():
        with open(SELECTION_PATH, "r", encoding="utf-8") as f:
            selection = json.load(f)
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return selection, metrics


# -----------------------------------------------------------------------------
# Load Artifacts & Reference Data
# -----------------------------------------------------------------------------
model = load_champion_model()
selection, metrics = load_reports()
ref_options = load_reference_options()

# -----------------------------------------------------------------------------
# Sidebar: MLOps Model Lineage & System Info
# -----------------------------------------------------------------------------
with st.sidebar:
    st.title("🚗 AutoValuate MLOps")
    st.caption("End-to-End Vehicle MSRP Valuation Engine")

    if selection and "champion" in selection:
        champ = selection["champion"]
        crit = champ.get("criteria", {})
        st.subheader("🏆 Active Champion")
        st.info(f"**Model:** {champ.get('display_name', champ.get('model_name'))}")

        col_a, col_b = st.columns(2)
        with col_a:
            val_r2 = crit.get("validation_r2", crit.get("validation_accuracy_pct", 0.0))
            st.metric("CV / Val R²", f"{val_r2:.4f}" if val_r2 <= 1 else f"{val_r2:.2f}%")
            st.metric("Latency", f"{crit.get('prediction_time_ms', 0.0):.2f} ms")
        with col_b:
            if metrics:
                test_r2 = metrics.get("test_r2", metrics.get("r2_score", metrics.get("accuracy", 0.0)))
                st.metric("Test R²", f"{test_r2:.4f}")
            st.metric("Size", f"{crit.get('model_size_mb', 0.0):.2f} MB")

        with st.expander("Selection Rationale"):
            st.write(champ.get("explanation", "Selected via multi-criteria MLOps rules."))
    else:
        st.warning("Model metadata not found. Run `dvc repro` to generate reports.")

    st.divider()
    st.subheader("📡 Live Telemetry")
    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    st.metric("Logged Valuations", len(log_df))
    st.caption("Stack: DVC • MLflow • Optuna • Scikit-Learn • Streamlit")

# -----------------------------------------------------------------------------
# Hero Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🚗 Vehicle MSRP Valuation & MLOps Portal</h1>
        <p>Real-time automotive price prediction powered by Optuna-tuned pipelines, MLflow tracking, and automated KS drift monitoring.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Main Application Tabs
# -----------------------------------------------------------------------------
tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "💰 Live MSRP Valuation",
    "📊 Model Lineage & Benchmark",
    "🛡️ Data Drift & Monitoring",
])

# ------------------ TAB 1: PREDICTION ------------------
with tab_predict:
    if model is None:
        st.error(
            f"Champion model not found at `{MODEL_PATH}`. "
            "Please run `dvc repro` to train and export the champion model."
        )
        st.stop()

    st.subheader("Configure Vehicle Specifications")
    st.caption("Select vehicle identity, powertrain, body style, and fuel economy metrics to estimate market MSRP.")

    col1, col2, col3 = st.columns(3, gap="large")

    with col1:
        st.markdown("##### 🏷️ Identity & Segment")
        default_make_idx = ref_options["makes"].index("Toyota") if "Toyota" in ref_options["makes"] else 0
        make = st.selectbox("Make (Manufacturer)", ref_options["makes"], index=default_make_idx)

        available_models = ref_options["make_models"].get(make, ["Standard"])
        model_name = st.selectbox("Model", available_models)

        year = st.slider("Model Year", min_value=1990, max_value=2026, value=2017, step=1)
        market_category = st.selectbox("Market Category", ref_options["market_categories"])
        popularity = st.number_input("Brand Popularity Index", min_value=1, max_value=10000, value=2031, step=50)

    with col2:
        st.markdown("##### ⚙️ Engine & Drivetrain")
        engine_fuel_type = st.selectbox("Engine Fuel Type", ref_options["fuel_types"])
        engine_hp = st.slider("Engine Horsepower (HP)", min_value=50, max_value=1050, value=220, step=5)
        engine_cylinders = st.select_slider("Engine Cylinders", options=[0, 3, 4, 5, 6, 8, 10, 12, 16], value=4)
        transmission_type = st.selectbox("Transmission Type", ref_options["transmissions"])
        driven_wheels = st.selectbox("Driven Wheels", ref_options["driven_wheels"])

    with col3:
        st.markdown("##### 🚘 Body & Fuel Economy")
        vehicle_size = st.selectbox("Vehicle Size", ref_options["vehicle_sizes"])
        vehicle_style = st.selectbox("Vehicle Style", ref_options["vehicle_styles"])
        number_of_doors = st.select_slider("Number of Doors", options=[2, 3, 4], value=4)
        city_mpg = st.slider("City MPG", min_value=5, max_value=150, value=22, step=1)
        highway_mpg = st.slider("Highway MPG", min_value=10, max_value=150, value=31, step=1)

    input_data = pd.DataFrame(
        [[
            make,
            model_name,
            int(year),
            engine_fuel_type,
            float(engine_hp),
            float(engine_cylinders),
            transmission_type,
            driven_wheels,
            float(number_of_doors),
            market_category,
            vehicle_size,
            vehicle_style,
            int(highway_mpg),
            int(city_mpg),
            int(popularity),
        ]],
        columns=FEATURES,
    )

    st.divider()
    _, btn_col, _ = st.columns([1, 1, 1])
    with btn_col:
        predict_clicked = st.button("Estimate Vehicle MSRP", type="primary", use_container_width=True)

    if predict_clicked:
        log_pred = float(model.predict(input_data)[0])
        predicted_msrp = float(np.expm1(log_pred))

        # Log inference to production monitoring store
        log_inference(input_data, predicted_msrp)

        # Estimate confidence band using test MAE/RMSE if available, else ±8%
        margin = metrics.get("test_mae", predicted_msrp * 0.08) if metrics else predicted_msrp * 0.08
        low_est = max(1000.0, predicted_msrp - margin)
        high_est = predicted_msrp + margin

        st.markdown(
            f"""
            <div class="price-card">
                <div class="label">Estimated Manufacturer's Suggested Retail Price</div>
                <div class="amount">${predicted_msrp:,.2f}</div>
                <div class="subtext">
                    {year} {make} {model_name} • {engine_hp} HP ({int(engine_cylinders)}-Cyl) •
                    Expected Range: <b>${low_est:,.0f} – ${high_est:,.0f}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Compare against dataset average if reference dataset is loaded
        if ref_options["df"] is not None and "msrp" in ref_options["df"].columns:
            ref_df = ref_options["df"]
            overall_avg = ref_df["msrp"].mean()
            make_avg = ref_df.loc[ref_df["make"] == make, "msrp"].mean()

            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted MSRP", f"${predicted_msrp:,.0f}")
            m2.metric(
                f"{make} Average MSRP",
                f"${make_avg:,.0f}",
                delta=f"{predicted_msrp - make_avg:+,.0f} vs brand avg",
            )
            m3.metric(
                "Market Average MSRP",
                f"${overall_avg:,.0f}",
                delta=f"{predicted_msrp - overall_avg:+,.0f} vs market avg",
            )

# ------------------ TAB 2: MODEL LINEAGE & METRICS ------------------
with tab_metrics:
    st.header("Model Lineage & Multi-Criteria Benchmark")
    st.write(
        "Candidate regression models (**KNN, Decision Tree, SVR, Random Forest, Gradient Boosting**) "
        "were tuned with Optuna across scalers (`StandardScaler` vs `MinMaxScaler`) and evaluated on `log1p(msrp)`."
    )

    comp_csv = Path(__file__).parent / "reports" / "model_comparison.csv"
    if comp_csv.exists():
        comp_df = pd.read_csv(comp_csv)
        st.dataframe(comp_df, use_container_width=True)

        # Quick visual comparison if standard metric columns exist
        numeric_cols = comp_df.select_dtypes(include=[np.number]).columns.tolist()
        name_col = comp_df.columns[0]
        if len(numeric_cols) > 0:
            st.subheader("Visual Metric Comparison")
            selected_metric = st.selectbox("Select metric to chart:", numeric_cols)
            chart_df = comp_df[[name_col, selected_metric]].set_index(name_col)
            st.bar_chart(chart_df)
    elif selection:
        st.json(selection)
    else:
        st.info("Run `dvc repro` to generate `reports/model_comparison.csv` and `reports/model_selection.json`.")

# ------------------ TAB 3: DATA DRIFT MONITORING ------------------
with tab_monitoring:
    st.header("Production Data Drift & Quality Monitoring")
    st.write(
        "Comparing live production vehicle queries against the reference training distribution using the "
        "**Kolmogorov-Smirnov (KS) two-sample test**."
    )

    col_btn1, col_btn2 = st.columns([1, 4])
    with col_btn1:
        run_check = st.button("Run Drift Check", type="primary")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)
    if not log_df.empty:
        st.write(f"**Total production valuations logged:** `{len(log_df)}`")

        if run_check or len(log_df) >= 5:
            ref_path = REFERENCE_DATA_PATH if REFERENCE_DATA_PATH.exists() else RAW_DATA_PATH
            if ref_path.exists():
                ref_df = _clean_dataframe(pd.read_csv(ref_path))
                report = analyze_drift(ref_df, log_df)

                status_color = "red" if report["dataset_drift_detected"] else "green"
                status_msg = "⚠️ DRIFT DETECTED" if report["dataset_drift_detected"] else "✅ HEALTHY DISTRIBUTION"

                st.markdown(f"#### Status: :{status_color}[{status_msg}]")
                st.write(
                    f"Drifted features: **{report['drifted_features']} / {report['total_features']}** "
                    f"({report['drift_share_pct']}%)"
                )

                drift_rows = []
                for feat, d in report["features"].items():
                    drift_rows.append({
                        "Feature": feat,
                        "Status": "DRIFT ⚠️" if d["drift_detected"] else "HEALTHY ✅",
                        "p-value": round(d["p_value"], 4),
                        "KS Statistic": round(d["ks_statistic"], 4),
                        "Reference Mean": round(d["reference_mean"], 2) if d.get("reference_mean") is not None else None,
                        "Production Mean": round(d["current_mean"], 2) if d.get("current_mean") is not None else None,
                        "Mean Shift": round(d["mean_shift"], 2) if d.get("mean_shift") is not None else None,
                    })
                st.dataframe(pd.DataFrame(drift_rows), use_container_width=True)

        with st.expander("View Recent Production Logs (Last 10 Requests)"):
            st.dataframe(log_df.tail(10), use_container_width=True)
    else:
        st.info("No production valuations logged yet. Head over to the **Live MSRP Valuation** tab to run predictions.")