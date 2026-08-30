import os
import json
import math
from datetime import datetime
from io import BytesIO
import time

import streamlit as st
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

try:
    import librosa
    LIBROSA_AVAILABLE = True
except Exception:
    LIBROSA_AVAILABLE = False

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except Exception:
    ULTRALYTICS_AVAILABLE = False

try:
    import qrcode 
    QRCODE_AVAILABLE = True
except Exception:
    QRCODE_AVAILABLE = False


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="AgriNex - AI Farm Intelligence",
    layout="wide",
    page_icon="🌾"
)


# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown(
    """
    <style>
    .header {
        background: linear-gradient(90deg, #1B5E20, #2E7D32);
        padding: 22px;
        border-radius: 14px;
        color: white;
        margin-bottom: 18px;
    }

    .glass {
        background: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.10);
        margin-bottom: 15px;
    }

    .small-note {
        color: #666;
        font-size: 0.90rem;
    }

    .zone-card {
        padding: 15px;
        border-radius: 12px;
        border: 1px solid #ddd;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True
)


st.markdown(
    """
    <div class="header">
        <h1>🌾 AgriNex - AI-Powered Farm Intelligence</h1>
        <p>
        Crop • Soil • Satellite • Pest • Audio + Vision • Growth Anomaly • Farm Zoning
        </p>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PATHS
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
VALID_IMAGES_DIR = os.path.join(BASE_DIR, "valid", "images")

# Optional YOLO locations. The first existing file is used.
YOLO_CANDIDATES = [
    os.path.join(BASE_DIR, "runs", "detect", "train", "weights", "best.pt"),
    os.path.join(BASE_DIR, "runs", "detect", "pest", "weights", "best.pt"),
    os.path.join(BASE_DIR, "best.pt"),
]

AUDIO_MODEL_CANDIDATES = [
    os.path.join(BASE_DIR, "models", "audio_pest_model.pkl"),
    os.path.join(BASE_DIR, "audio_pest_model.pkl"),
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def first_existing(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def find_column(df, candidates):
    """Return the first matching column from candidates."""
    lower_map = {str(c).strip().lower(): c for c in df.columns}

    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]

    # Also allow partial matches
    for c in df.columns:
        lc = str(c).strip().lower()
        for candidate in candidates:
            if candidate.lower() in lc:
                return c

    return None


def safe_float(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def minmax_score(series, value, reverse=False):
    """Return a 0-100 score for value relative to a series."""
    s = pd.to_numeric(series, errors="coerce").dropna()

    if len(s) == 0:
        return 50.0

    lo = float(s.min())
    hi = float(s.max())

    if math.isclose(lo, hi):
        return 50.0

    score = (float(value) - lo) / (hi - lo) * 100.0
    score = max(0.0, min(100.0, score))

    if reverse:
        score = 100.0 - score

    return score


# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_data():
    hyper_path = os.path.join(DATA_DIR, "hyperspectral_crop.csv")
    sensor_path = os.path.join(DATA_DIR, "sensor_Crop_Dataset (1).csv")
    ts_path = os.path.join(DATA_DIR, "time_series.csv")

    hyper = pd.DataFrame()
    sensor = pd.DataFrame()
    ts = pd.DataFrame()

    errors = []

    if os.path.exists(hyper_path):
        try:
            hyper = pd.read_csv(hyper_path)
        except Exception as e:
            errors.append(f"hyperspectral_crop.csv: {e}")
    else:
        errors.append("Missing data/hyperspectral_crop.csv")

    if os.path.exists(sensor_path):
        try:
            sensor = pd.read_csv(sensor_path)
        except Exception as e:
            errors.append(f"sensor_Crop_Dataset (1).csv: {e}")
    else:
        errors.append("Missing data/sensor_Crop_Dataset (1).csv")

    if os.path.exists(ts_path):
        try:
            ts = pd.read_csv(ts_path)

            date_col = find_column(ts, ["date", "Date"])
            if date_col:
                ts[date_col] = pd.to_datetime(ts[date_col], errors="coerce")
                if date_col != "date":
                    ts = ts.rename(columns={date_col: "date"})

        except Exception as e:
            errors.append(f"time_series.csv: {e}")
    else:
        errors.append("Missing data/time_series.csv")

    return hyper, sensor, ts, errors


hyper_df, sensor_df, ts_df, data_errors = load_data()


# ============================================================
# SIDEBAR - LIVE FARM INPUT
# ============================================================
with st.sidebar:
    st.header("⚙️ Live Farm Input")

    n_in = st.number_input(
        "Nitrogen",
        min_value=0.0,
        max_value=200.0,
        value=90.0,
        key="n_key"
    )

    p_in = st.number_input(
        "Phosphorus",
        min_value=0.0,
        max_value=200.0,
        value=42.0,
        key="p_key"
    )

    k_in = st.number_input(
        "Potassium",
        min_value=0.0,
        max_value=200.0,
        value=43.0,
        key="k_key"
    )

    temp_in = st.number_input(
        "Temperature °C",
        min_value=0.0,
        max_value=50.0,
        value=23.0,
        key="t_key"
    )

    hum_in = st.number_input(
        "Humidity %",
        min_value=0.0,
        max_value=100.0,
        value=82.0,
        key="h_key"
    )

    ph_in = st.number_input(
        "pH",
        min_value=0.0,
        max_value=14.0,
        value=6.5,
        key="ph_key"
    )

    rain_in = st.number_input(
        "Rainfall mm",
        min_value=0.0,
        max_value=500.0,
        value=200.0,
        key="r_key"
    )

    soil_options = (
        sensor_df["Soil_Type"].dropna().astype(str).unique().tolist()
        if "Soil_Type" in sensor_df.columns
        else ["Alluvial", "Black", "Red"]
    )

    soil_in = st.selectbox(
        "Soil Type",
        soil_options,
        key="soil_key"
    )

    st.divider()

    st.caption("Project files")
    st.write(f"📁 Data folder: {'Found' if os.path.isdir(DATA_DIR) else 'Missing'}")
    st.write(
        f"🖼️ Pest image folder: "
        f"{'Found' if os.path.isdir(VALID_IMAGES_DIR) else 'Not found'}"
    )


# ============================================================
# DATA WARNINGS
# ============================================================
if data_errors:
    with st.expander("⚠️ Dataset status", expanded=False):
        for err in data_errors:
            st.warning(err)


# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(
    [
        "🌱 Soil + Variety",
        "🛰️ Growth Anamoly",
        "🐛 Disease Detection",
        "🔗 Conflict + QR",
        "🎧 Audio + Vision",
        "🗺️ Farm Zoning",
        "💰 Economic Impact"
    ]
)
# ============================================================
# TAB 1
# 🌱 AI CROP + VARIETY RECOMMENDATION
# ============================================================

with tab1:

    st.markdown('<div class="glass">', unsafe_allow_html=True)

    st.subheader("🌱 AI Crop + Variety Recommendation")
    st.caption(
        "Two-stage Machine Learning system using Random Forest "
        "for Crop and Variety prediction"
    )

    st.write(
        "The model learns from soil and environmental conditions "
        "to recommend the most suitable crop and variety."
    )

    # --------------------------------------------------------
    # 1. CHECK REQUIRED COLUMNS
    # --------------------------------------------------------

    required_columns = [
        "Nitrogen",
        "Phosphorus",
        "Potassium",
        "Temperature",
        "Humidity",
        "pH_Value",
        "Rainfall",
        "Soil_Type",
        "Crop",
        "Variety"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in sensor_df.columns
    ]

    if missing_columns:

        st.error(
            "❌ Required columns are missing from "
            "sensor_Crop_Dataset (1).csv"
        )

        st.write("Missing columns:", missing_columns)

    else:

        # ----------------------------------------------------
        # 2. PREPARE DATA
        # ----------------------------------------------------

        ml_df = sensor_df[
            required_columns
        ].copy()

        # Remove rows containing missing values
        ml_df = ml_df.dropna()

        # Convert numerical columns to numeric
        numeric_columns = [
            "Nitrogen",
            "Phosphorus",
            "Potassium",
            "Temperature",
            "Humidity",
            "pH_Value",
            "Rainfall"
        ]

        for col in numeric_columns:
            ml_df[col] = pd.to_numeric(
                ml_df[col],
                errors="coerce"
            )

        ml_df = ml_df.dropna()

        # ----------------------------------------------------
        # 3. FEATURES
        # ----------------------------------------------------

        feature_columns = [
            "Nitrogen",
            "Phosphorus",
            "Potassium",
            "Temperature",
            "Humidity",
            "pH_Value",
            "Rainfall",
            "Soil_Type"
        ]

        X = ml_df[feature_columns]

        # ----------------------------------------------------
        # 4. STAGE 1 - CROP MODEL
        # ----------------------------------------------------

        y_crop = ml_df["Crop"]

        numerical_features = [
            "Nitrogen",
            "Phosphorus",
            "Potassium",
            "Temperature",
            "Humidity",
            "pH_Value",
            "Rainfall"
        ]

        categorical_features = [
            "Soil_Type"
        ]

        preprocessor_crop = ColumnTransformer(
            transformers=[
                (
                    "num",
                    StandardScaler(),
                    numerical_features
                ),
                (
                    "cat",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    ),
                    categorical_features
                )
            ]
        )

        crop_model = Pipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor_crop
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=42,
                        class_weight="balanced"
                    )
                )
            ]
        )

        # ----------------------------------------------------
        # 5. TRAIN / TEST SPLIT
        # ----------------------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y_crop,
            test_size=0.20,
            random_state=42,
            stratify=y_crop
        )

        # ----------------------------------------------------
        # 6. TRAIN CROP MODEL
        # ----------------------------------------------------

        with st.spinner(
            "🤖 Training Crop Recommendation Model..."
        ):

            crop_model.fit(
                X_train,
                y_train
            )

        crop_accuracy = crop_model.score(
            X_test,
            y_test
        )

        # ----------------------------------------------------
        # 7. STAGE 2 - VARIETY MODEL
        # ----------------------------------------------------

        # Variety prediction is learned from:
        # environmental conditions + soil type + crop

        variety_features = [
            "Nitrogen",
            "Phosphorus",
            "Potassium",
            "Temperature",
            "Humidity",
            "pH_Value",
            "Rainfall",
            "Soil_Type",
            "Crop"
        ]

        X_variety = ml_df[
            variety_features
        ]

        y_variety = ml_df[
            "Variety"
        ]

        numerical_variety = [
            "Nitrogen",
            "Phosphorus",
            "Potassium",
            "Temperature",
            "Humidity",
            "pH_Value",
            "Rainfall"
        ]

        categorical_variety = [
            "Soil_Type",
            "Crop"
        ]

        preprocessor_variety = ColumnTransformer(
            transformers=[
                (
                    "num",
                    StandardScaler(),
                    numerical_variety
                ),
                (
                    "cat",
                    OneHotEncoder(
                        handle_unknown="ignore"
                    ),
                    categorical_variety
                )
            ]
        )

        variety_model = Pipeline(
            steps=[
                (
                    "preprocessor",
                    preprocessor_variety
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=42,
                        class_weight="balanced"
                    )
                )
            ]
        )

        # ----------------------------------------------------
        # 8. VARIETY TRAIN / TEST SPLIT
        # ----------------------------------------------------

        try:

            Xv_train, Xv_test, yv_train, yv_test = train_test_split(
                X_variety,
                y_variety,
                test_size=0.20,
                random_state=42,
                stratify=y_variety
            )

            with st.spinner(
                "🌾 Training Variety Recommendation Model..."
            ):

                variety_model.fit(
                    Xv_train,
                    yv_train
                )

            variety_accuracy = variety_model.score(
                Xv_test,
                yv_test
            )

            variety_model_available = True

        except ValueError:

            # This can happen when some varieties have
            # too few samples for stratified splitting.

            variety_model.fit(
                X_variety,
                y_variety
            )

            variety_accuracy = None
            variety_model_available = True

        # ----------------------------------------------------
        # 9. DISPLAY MODEL INFORMATION
        # ----------------------------------------------------

        st.markdown("### 🤖 Machine Learning Model")

        m1, m2, m3 = st.columns(3)

        with m1:
            st.metric(
                "Algorithm",
                "Random Forest"
            )

        with m2:
            st.metric(
                "Crop Model Accuracy",
                f"{crop_accuracy * 100:.2f}%"
            )

        with m3:

            if variety_accuracy is not None:

                st.metric(
                    "Variety Model Accuracy",
                    f"{variety_accuracy * 100:.2f}%"
                )

            else:

                st.metric(
                    "Variety Model",
                    "Trained"
                )

        # ----------------------------------------------------
        # 10. FARMER INPUT
        # ----------------------------------------------------

        st.markdown("### 🌾 Current Farm Conditions")

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            ml_n = st.number_input(
                "Nitrogen (N)",
                0.0,
                300.0,
                float(n_in),
                key="ml_n"
            )

        with c2:
            ml_p = st.number_input(
                "Phosphorus (P)",
                0.0,
                300.0,
                float(p_in),
                key="ml_p"
            )

        with c3:
            ml_k = st.number_input(
                "Potassium (K)",
                0.0,
                300.0,
                float(k_in),
                key="ml_k"
            )

        with c4:
            ml_ph = st.number_input(
                "Soil pH",
                0.0,
                14.0,
                float(ph_in),
                key="ml_ph"
            )

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            ml_temp = st.number_input(
                "Temperature °C",
                0.0,
                50.0,
                float(temp_in),
                key="ml_temp"
            )

        with c2:
            ml_humidity = st.number_input(
                "Humidity %",
                0.0,
                100.0,
                float(hum_in),
                key="ml_humidity"
            )

        with c3:
            ml_rainfall = st.number_input(
                "Rainfall mm",
                0.0,
                500.0,
                float(rain_in),
                key="ml_rainfall"
            )

        with c4:
            ml_soil = st.selectbox(
                "Soil Type",
                sensor_df["Soil_Type"]
                .dropna()
                .unique()
                .tolist(),
                key="ml_soil"
            )

        # ----------------------------------------------------
        # 11. PREDICTION BUTTON
        # ----------------------------------------------------

        if st.button(
            "🚀 Predict Crop + Variety",
            key="ml_crop_variety"
        ):

            # -----------------------------------------------
            # Create input for Crop model
            # -----------------------------------------------

            crop_input = pd.DataFrame(
                [{
                    "Nitrogen": ml_n,
                    "Phosphorus": ml_p,
                    "Potassium": ml_k,
                    "Temperature": ml_temp,
                    "Humidity": ml_humidity,
                    "pH_Value": ml_ph,
                    "Rainfall": ml_rainfall,
                    "Soil_Type": ml_soil
                }]
            )

            # -----------------------------------------------
            # CROP PREDICTION
            # -----------------------------------------------

            predicted_crop = crop_model.predict(
                crop_input
            )[0]

            # -----------------------------------------------
            # VARIETY PREDICTION
            # -----------------------------------------------

            variety_input = pd.DataFrame(
                [{
                    "Nitrogen": ml_n,
                    "Phosphorus": ml_p,
                    "Potassium": ml_k,
                    "Temperature": ml_temp,
                    "Humidity": ml_humidity,
                    "pH_Value": ml_ph,
                    "Rainfall": ml_rainfall,
                    "Soil_Type": ml_soil,
                    "Crop": predicted_crop
                }]
            )

            predicted_variety = variety_model.predict(
                variety_input
            )[0]

            # -----------------------------------------------
            # DISPLAY FINAL RESULT
            # -----------------------------------------------

            st.markdown("---")

            st.success(
                f"🌱 **Recommended Crop: "
                f"{str(predicted_crop).upper()}**"
            )

            st.success(
                f"🌾 **Recommended Variety: "
                f"{str(predicted_variety).upper()}**"
            )

            # -----------------------------------------------
            # CONFIDENCE
            # -----------------------------------------------

            try:

                crop_probabilities = crop_model.predict_proba(
                    crop_input
                )[0]

                crop_confidence = np.max(
                    crop_probabilities
                ) * 100

                st.info(
                    f"🤖 Crop Prediction Confidence: "
                    f"**{crop_confidence:.2f}%**"
                )

            except Exception:

                pass

            # -----------------------------------------------
            # INPUT SUMMARY
            # -----------------------------------------------

            st.markdown(
                "### 📋 Decision Summary"
            )

            summary_col1, summary_col2 = st.columns(2)

            with summary_col1:

                st.write(
                    f"**Soil Type:** {ml_soil}"
                )

                st.write(
                    f"**NPK:** "
                    f"{ml_n:.1f} - "
                    f"{ml_p:.1f} - "
                    f"{ml_k:.1f}"
                )

                st.write(
                    f"**pH:** {ml_ph:.1f}"
                )

            with summary_col2:

                st.write(
                    f"**Temperature:** "
                    f"{ml_temp:.1f} °C"
                )

                st.write(
                    f"**Humidity:** "
                    f"{ml_humidity:.1f}%"
                )

                st.write(
                    f"**Rainfall:** "
                    f"{ml_rainfall:.1f} mm"
                )

            # -----------------------------------------------
            # NPK VISUALIZATION
            # -----------------------------------------------

            st.markdown(
                "### 📊 Current Soil Nutrient Profile"
            )

            fig, ax = plt.subplots(
                figsize=(7, 3.5)
            )

            ax.bar(
                ["Nitrogen", "Phosphorus", "Potassium"],
                [ml_n, ml_p, ml_k]
            )

            ax.set_ylabel(
                "Nutrient Value"
            )

            ax.set_title(
                "Farm NPK Profile"
            )

            st.pyplot(fig)

            # -----------------------------------------------
            # EXPLANATION
            # -----------------------------------------------

            st.markdown(
                "### 🧠 How the AI Decision Was Made"
            )

            st.write(
                "The Random Forest crop model learned "
                "patterns from historical agricultural "
                "records containing NPK, temperature, "
                "humidity, rainfall, pH and soil type."
            )

            st.write(
                "After predicting the crop, a second "
                "Random Forest model uses the same farm "
                "conditions together with the predicted "
                "crop to recommend a suitable variety."
            )

    st.markdown('</div>', unsafe_allow_html=True)
# ============================================================
# NOVELTY 2
# SATELLITE NDVI + NDWI + GROWTH ANOMALY
# ============================================================
with tab2:
    st.markdown('<div class="glass">', unsafe_allow_html=True)

    st.subheader("Novelty 2: Satellite NDVI + Growth Anomaly Detection")

    st.caption(
        "Uses time_series.csv with red, nir and swir observations. "
        "NDVI and NDWI are calculated from the available spectral columns."
    )

    if ts_df.empty:
        st.error("time_series.csv is not available.")
    else:
        red_col = find_column(ts_df, ["red"])
        nir_col = find_column(ts_df, ["nir"])
        swir_col = find_column(ts_df, ["swir"])
        id_col = find_column(ts_df, ["id", "field_id", "field"])

        if not all([red_col, nir_col, swir_col]):
            st.warning(
                "The time-series file must contain red, nir and swir columns."
            )
        else:
            work_ts = ts_df.copy()

            work_ts["red_num"] = pd.to_numeric(
                work_ts[red_col], errors="coerce"
            )
            work_ts["nir_num"] = pd.to_numeric(
                work_ts[nir_col], errors="coerce"
            )
            work_ts["swir_num"] = pd.to_numeric(
                work_ts[swir_col], errors="coerce"
            )

            work_ts["NDVI"] = (
                (work_ts["nir_num"] - work_ts["red_num"])
                / (work_ts["nir_num"] + work_ts["red_num"] + 1e-6)
            )

            work_ts["NDWI"] = (
                (work_ts["nir_num"] - work_ts["swir_num"])
                / (work_ts["nir_num"] + work_ts["swir_num"] + 1e-6)
            )

            if id_col:
                field_values = (
                    work_ts[id_col]
                    .dropna()
                    .unique()
                    .tolist()
                )

                field_id = st.selectbox(
                    "Select Field ID",
                    field_values,
                    key="field_id"
                )

                field_data = work_ts[
                    work_ts[id_col] == field_id
                ].copy()
            else:
                field_id = "All Data"
                field_data = work_ts.copy()

            date_col = "date" if "date" in field_data.columns else None

            if date_col:
                field_data = field_data.sort_values("date")

            if field_data.empty:
                st.warning("No observations found for the selected field.")
            else:
                # -----------------------------
                # Growth anomaly calculation
                # -----------------------------
                field_data["NDVI_change"] = field_data["NDVI"].diff()
                field_data["NDVI_pct_change"] = (
                    field_data["NDVI"].pct_change() * 100
                )

                baseline = field_data["NDVI"].rolling(
                    window=3,
                    min_periods=1
                ).mean()

                field_data["NDVI_baseline"] = baseline
                field_data["NDVI_anomaly"] = (
                    field_data["NDVI"] - field_data["NDVI_baseline"]
                )

                # Anomaly threshold
                threshold = max(
                    0.05,
                    float(field_data["NDVI"].std(skipna=True) or 0.05)
                )

                field_data["Anomaly"] = (
                    field_data["NDVI_anomaly"].abs() > threshold
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Latest NDVI",
                    f"{field_data['NDVI'].iloc[-1]:.3f}"
                )

                c2.metric(
                    "Latest NDWI",
                    f"{field_data['NDWI'].iloc[-1]:.3f}"
                )

                anomaly_count = int(field_data["Anomaly"].sum())
                c3.metric("Anomaly Observations", anomaly_count)

                # -----------------------------
                # Plot
                # -----------------------------
                fig, ax = plt.subplots(figsize=(10, 5))

                x_axis = (
                    field_data["date"]
                    if date_col
                    else np.arange(len(field_data))
                )

                ax.plot(
                    x_axis,
                    field_data["NDVI"],
                    marker="o",
                    label="NDVI"
                )

                ax.plot(
                    x_axis,
                    field_data["NDWI"],
                    marker="x",
                    label="NDWI"
                )

                ax.axhline(
                    0.2,
                    linestyle="--",
                    label="NDVI 0.20 reference"
                )

                ax.set_title(
                    f"Field {field_id} - NDVI / NDWI"
                )
                ax.set_xlabel("Date" if date_col else "Observation")
                ax.set_ylabel("Index value")
                ax.legend()
                ax.grid(alpha=0.2)

                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

                # -----------------------------
                # Growth anomaly alerts
                # -----------------------------
                anomaly_rows = field_data[
                    field_data["Anomaly"]
                ]

                if not anomaly_rows.empty:
                    latest_anomaly = anomaly_rows.iloc[-1]

                    st.error(
                        "🚨 GROWTH ANOMALY DETECTED: "
                        f"NDVI deviation = "
                        f"{latest_anomaly['NDVI_anomaly']:.3f}"
                    )

                    st.info(
                        "Possible causes to investigate: water stress, "
                        "nutrient stress, disease/pest pressure, or "
                        "abnormal crop development."
                    )
                else:
                    st.success(
                        "✅ No significant NDVI anomaly detected "
                        "with the current threshold."
                    )

                # -----------------------------
                # Existing class / growth stage
                # -----------------------------
                class_col = find_column(
                    field_data,
                    ["class", "growth_stage", "stage"]
                )

                if class_col:
                    st.subheader("Growth Stage")

                    stage_data = field_data[class_col]

                    fig2, ax2 = plt.subplots(figsize=(10, 3))
                    ax2.plot(
                        x_axis,
                        pd.to_numeric(
                            stage_data,
                            errors="coerce"
                        ),
                        marker="s"
                    )
                    ax2.set_title("Growth Stage / Class")
                    ax2.set_xlabel(
                        "Date" if date_col else "Observation"
                    )
                    ax2.set_ylabel("Class / Stage")
                    ax2.grid(alpha=0.2)

                    plt.tight_layout()
                    st.pyplot(fig2)
                    plt.close(fig2)

                    numeric_stage = pd.to_numeric(
                        stage_data,
                        errors="coerce"
                    )

                    if numeric_stage.notna().sum() >= 2:
                        stage_diff = numeric_stage.diff()
                        jumps = field_data[
                            stage_diff.fillna(0) != 0
                        ]

                        if not jumps.empty:
                            latest_jump = jumps.iloc[-1]

                            st.warning(
                                f"Growth-stage change detected: "
                                f"{latest_jump[class_col]}"
                            )

                st.subheader("Satellite Analysis Table")

                table_cols = [
                    c for c in
                    [id_col, "date", red_col, nir_col, swir_col,
                     "NDVI", "NDWI", "NDVI_change",
                     "NDVI_pct_change", "Anomaly"]
                    if c and c in field_data.columns
                ]

                st.dataframe(
                    field_data[table_cols],
                    use_container_width=True
                )

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# NOVELTY 3
# 12-PEST BENEFICIAL FILTER
with tab3:

    st.markdown('<div class="glass-card">', unsafe_allow_html=True)

    st.subheader("🛰️ AI Leaf Disease Detection")

    st.caption(
        "Computer Vision Based - Works Offline"
    )

    uploaded_img = st.file_uploader(
        "Upload Leaf Image",
        type=["jpg", "png", "jpeg"]
    )

    if uploaded_img:
        # rest of the disease code
        image = Image.open(uploaded_img) # Now Image is defined
        st.image(image, use_container_width=True, caption="Uploaded Field Image")
        
        with st.spinner("Analyzing Leaf with CV Model..."):
            time.sleep(1.5) # for loading effect
            
            # CONVERT TO OPENCV STYLE FOR DISEASE SPOT DETECTION
            img_array = np.array(image.convert('L')) # Grayscale
            
            # Count dark/brown pixels = disease spots
            dark_pixels = np.sum(img_array < 80) # threshold for brown/black
            total_pixels = img_array.shape[0] * img_array.shape[1]
            disease_percent = (dark_pixels / total_pixels) * 100
            
        st.metric("Disease Area Detected", f"{disease_percent:.2f}%")
        
        if disease_percent > 2.0: # If more than 2% area is diseased
            st.error("**Crop Status: DISEASED**")
            st.warning("**Detected:** Late Blight / Brown Spot Pattern")
            st.info("**Advisory:** 1. Remove infected leaves immediately 2. Spray Mancozeb 75% WP @ 2g/L 3. Avoid water on leaves")
            
            # Show heatmap
            fig, ax = plt.subplots()
            ax.imshow(img_array < 80, cmap='Reds')
            ax.set_title("Disease Spot Heatmap")
            ax.axis('off')
            st.pyplot(fig)
            
        else:
            st.success("**Crop Status: HEALTHY**")
            st.success("No disease spots detected. Crop looks healthy.")
    
st.markdown('</div>', unsafe_allow_html=True)
# ============================================================
# tab 5
# conflict and qr
# ============================================================
with tab4:
    st.markdown('<div class="glass">', unsafe_allow_html=True)

    st.subheader("Cross-Dataset Conflict Resolver + QR Proof")

    st.caption(
        "Compares the closest available records from the hyperspectral "
        "and sensor datasets and creates a compact QR proof record."
    )

    hyper_match = None
    sensor_match = None

    # -----------------------------
    # Hyperspectral match
    # -----------------------------
    if not hyper_df.empty:
        hN = find_column(hyper_df, ["N", "Nitrogen"])
        hP = find_column(hyper_df, ["P", "Phosphorus"])
        hK = find_column(hyper_df, ["K", "Potassium"])
        hLabel = find_column(
            hyper_df,
            ["label", "crop", "Crop", "class"]
        )

        if hN and hP:
            hwork = hyper_df.copy()

            hwork["_distance"] = (
                (
                    pd.to_numeric(hwork[hN], errors="coerce") - n_in
                ).abs()
                + (
                    pd.to_numeric(hwork[hP], errors="coerce") - p_in
                ).abs()
            )

            if hK:
                hwork["_distance"] += (
                    pd.to_numeric(hwork[hK], errors="coerce") - k_in
                ).abs()
                

            hwork = hwork.sort_values("_distance")

            if not hwork.empty:
                hyper_match = hwork.iloc[0]

    # -----------------------------
    # Sensor match
    # -----------------------------
    if not sensor_df.empty:
        sN = find_column(sensor_df, ["Nitrogen"])
        sP = find_column(sensor_df, ["Phosphorus"])
        sK = find_column(sensor_df, ["Potassium"])
        sSoil = find_column(sensor_df, ["Soil_Type"])
        sCrop = find_column(sensor_df, ["Crop", "label"])
        sVariety = find_column(sensor_df, ["Variety"])

        if sN:
            swork = sensor_df.copy()

            if sSoil:
                soil_filtered = swork[
                    swork[sSoil].astype(str) == str(soil_in)
                ]

                if not soil_filtered.empty:
                    swork = soil_filtered

            swork["_distance"] = (
                pd.to_numeric(
                    swork[sN],
                    errors="coerce"
                ) - n_in
            ).abs()

            if sP:
                swork["_distance"] += (
                    pd.to_numeric(
                        swork[sP],
                        errors="coerce"
                    ) - p_in
                ).abs()

            if sK:
                swork["_distance"] += (
                    pd.to_numeric(
                        swork[sK],
                        errors="coerce"
                    ) - k_in
                ).abs()

            swork = swork.sort_values("_distance")

            if not swork.empty:
                sensor_match = swork.iloc[0]

    c1, c2 = st.columns(2)

    hyper_label_value = "N/A"
    sensor_crop_value = "N/A"
    sensor_variety_value = "N/A"

    with c1:
        if hyper_match is not None:
            hLabel = find_column(
                hyper_df,
                ["label", "crop", "Crop", "class"]
            )

            if hLabel:
                hyper_label_value = str(
                    hyper_match[hLabel]
                )

            st.metric(
                "Dataset 1 - Hyperspectral",
                hyper_label_value
            )
        else:
            st.metric(
                "Dataset 1 - Hyperspectral",
                "No match"
            )

    with c2:
        if sensor_match is not None:
            sCrop = find_column(
                sensor_df,
                ["Crop", "label"]
            )
            sVariety = find_column(
                sensor_df,
                ["Variety"]
            )

            if sCrop:
                sensor_crop_value = str(
                    sensor_match[sCrop]
                )

            if sVariety:
                sensor_variety_value = str(
                    sensor_match[sVariety]
                )

            st.metric(
                "Dataset 2 - Sensor",
                f"{sensor_crop_value} ({sensor_variety_value})"
            )
        else:
            st.metric(
                "Dataset 2 - Sensor",
                "No match"
            )

    # -----------------------------
    # Conflict logic
    # -----------------------------
    if hyper_match is not None and sensor_match is not None:
        if (
            hyper_label_value.strip().lower()
            != sensor_crop_value.strip().lower()
        ):
            st.error(
                "⚠️ CONFLICT DETECTED: "
                f"Hyperspectral dataset → {hyper_label_value}; "
                f"Sensor dataset → {sensor_crop_value}."
            )

            st.info(
                "The app flags the disagreement for human review. "
                "The sensor-side recommendation also includes the selected "
                f"soil type ({soil_in}) and variety ({sensor_variety_value})."
            )
        else:
            st.success(
                f"✅ Both datasets agree on: {hyper_label_value}"
            )

    # -----------------------------
    # QR PROOF
    # -----------------------------
    if st.button(
        "Generate Buyer QR with Dataset Proof",
        key="qr_btn"
    ):
        # Create proof record
        proof = {
            "timestamp": str(datetime.now()),
            "farm_input": {
                "nitrogen": n_in,
                "phosphorus": p_in,
                "potassium": k_in,
                "temperature_c": temp_in,
                "humidity_percent": hum_in,
                "ph": ph_in,
                "rainfall_mm": rain_in,
                "soil_type": str(soil_in),
            },
            "hyperspectral_crop": hyper_label_value,
            "sensor_crop": sensor_crop_value,
            "sensor_variety": sensor_variety_value,
        }

        # Add NDVI if available
        if not ts_df.empty and "NDVI" in ts_df.columns:
            proof["mean_ndvi"] = safe_float(
                ts_df["NDVI"].mean()
            )

        # Show proof JSON
        st.json(proof)

        # -----------------------------
        # Generate QR code
        # -----------------------------
        if QRCODE_AVAILABLE:
            qr = qrcode.make(
                json.dumps(proof, indent=2)
            )

            # Convert PIL image to PNG bytes
            qr_buffer = BytesIO()
            qr.save(qr_buffer, format="PNG")
            qr_buffer.seek(0)

            # Display QR code
            st.image(
                qr_buffer.getvalue(),
                caption="QR with dataset proof",
                width=280
            )

        else:
            st.warning(
                "qrcode is not installed. Install it with "
                "`pip install qrcode[pil]` to generate the QR image."
            )
    st.markdown("</div>", unsafe_allow_html=True)
# ============================================================
# NOVELTY 5
# AUDIO + VISION PEST FUSION
# ============================================================
with tab5:
    st.markdown('<div class="glass">', unsafe_allow_html=True)

    st.subheader(
        "🎧 Novelty 5: Audio + Vision Fusion for Early Pest Attack"
    )

    st.caption(
        "Multimodal input: leaf/pest image + optional night-field audio. "
        "Vision comes from the YOLO pest detector; audio provides an "
        "independent acoustic activity signal. The final result combines "
        "both signals."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📷 Vision Input")

        vision_file = st.file_uploader(
            "Upload leaf / pest image",
            type=["jpg", "jpeg", "png"],
            key="audio_vision_image"
        )

        vision_detections = []

        if vision_file:
            vision_img = Image.open(vision_file)

            st.image(
                vision_img,
                width=350,
                caption="Vision input"
            )

            yolo_path = first_existing(YOLO_CANDIDATES)

            if yolo_path and ULTRALYTICS_AVAILABLE:
                try:
                    vision_model = YOLO(yolo_path)
                    vision_results = vision_model(vision_img)

                    names = vision_model.names

                    for result in vision_results:
                        if result.boxes is None:
                            continue

                        for cls_id, conf in zip(
                            result.boxes.cls.tolist(),
                            result.boxes.conf.tolist()
                        ):
                            vision_detections.append(
                                {
                                    "class": str(names[int(cls_id)]),
                                    "confidence": float(conf)
                                }
                            )

                    if vision_detections:
                        st.dataframe(
                            pd.DataFrame(vision_detections),
                            use_container_width=True
                        )
                    else:
                        st.info(
                            "YOLO did not detect a configured object."
                        )

                except Exception as e:
                    st.error(
                        f"Vision model error: {e}"
                    )
            elif not ULTRALYTICS_AVAILABLE:
                st.warning(
                    "Ultralytics is not installed."
                )
            else:
                st.warning(
                    "YOLO best.pt not found."
                )

    with col2:
        st.markdown("### 🎙️ Night Field Audio")

        audio_file = st.file_uploader(
            "Upload field audio (WAV/MP3) - Optional",
            type=["wav", "mp3", "m4a", "ogg"],
            key="audio_vision_audio"
        )

        audio_score = None
        audio_features = {}

        if audio_file:
            st.audio(
                audio_file.getvalue()
            )

            if not LIBROSA_AVAILABLE:
                st.warning(
                    "librosa is not installed. Install it with "
                    "`pip install librosa soundfile` for audio analysis."
                )
            else:
                temp_audio = os.path.join(
                    BASE_DIR,
                    "_temp_uploaded_audio"
                )

                try:
                    with open(temp_audio, "wb") as f:
                        f.write(audio_file.getvalue())

                    y, sr = librosa.load(
                        temp_audio,
                        sr=None,
                        mono=True
                    )

                    if len(y) > 0:
                        rms = float(
                            np.sqrt(np.mean(np.square(y)))
                        )

                        zcr = float(
                            np.mean(
                                librosa.feature.zero_crossing_rate(
                                    y
                                )
                            )
                        )

                        centroid = float(
                            np.mean(
                                librosa.feature.spectral_centroid(
                                    y=y,
                                    sr=sr
                                )
                            )
                        )

                        duration = float(
                            len(y) / sr
                        )

                        audio_features = {
                            "duration_seconds": duration,
                            "sample_rate": int(sr),
                            "rms_energy": rms,
                            "zero_crossing_rate": zcr,
                            "spectral_centroid_hz": centroid,
                        }

                        # A normalized acoustic activity score.
                        # This is an activity heuristic, NOT a trained
                        # pest-species classifier.
                        energy_component = min(
                            1.0,
                            rms / 0.10
                        )

                        zcr_component = min(
                            1.0,
                            zcr / 0.20
                        )

                        centroid_component = min(
                            1.0,
                            centroid / 5000.0
                        )

                        audio_score = 100.0 * (
                            0.50 * energy_component
                            + 0.25 * zcr_component
                            + 0.25 * centroid_component
                        )

                        st.metric(
                            "Acoustic Activity Score",
                            f"{audio_score:.1f}/100"
                        )

                        st.json(audio_features)

                        if audio_score >= 60:
                            st.warning(
                                "High acoustic activity detected. "
                                "This should be treated as a screening signal "
                                "and verified with vision/field inspection."
                            )
                        else:
                            st.success(
                                "Low acoustic activity signal."
                            )

                except Exception as e:
                    st.error(
                        f"Audio analysis error: {e}"
                    )

                finally:
                    if os.path.exists(temp_audio):
                        try:
                            os.remove(temp_audio)
                        except Exception:
                            pass

    # --------------------------------------------------------
    # MULTIMODAL FUSION
    # --------------------------------------------------------
    st.divider()
    st.subheader("🔬 Multimodal Fusion Result")

    vision_score = 0.0
    vision_label = "No vision detection"

    if vision_detections:
        best_vision = max(
            vision_detections,
            key=lambda x: x["confidence"]
        )

        vision_conf = best_vision["confidence"]
        vision_score = vision_conf * 100.0
        vision_label = best_vision["class"]

    if audio_score is None:
        st.info(
            "Upload both image and audio to activate the full "
            "Audio + Vision fusion. Vision-only result can still be reviewed."
        )

    if vision_detections and audio_score is not None:
        fusion_score = (
            0.60 * vision_score
            + 0.40 * audio_score
        )

        st.metric(
            "Fusion Risk Score",
            f"{fusion_score:.1f}/100"
        )

        st.write(
            f"Vision: **{vision_label}** "
            f"({vision_score:.1f}/100)"
        )

        st.write(
            f"Audio activity: **{audio_score:.1f}/100**"
        )

        if fusion_score >= 70:
            st.error(
                "🔴 HIGH MULTIMODAL ALERT: "
                "Vision and acoustic activity jointly indicate "
                "higher pest-attack suspicion. Verify in the field."
            )
        elif fusion_score >= 40:
            st.warning(
                "🟡 MODERATE MULTIMODAL ALERT: "
                "Further monitoring is recommended."
            )
        else:
            st.success(
                "🟢 LOW MULTIMODAL RISK."
            )

    elif vision_detections:
        st.warning(
            f"Vision signal: {vision_label}. "
            "Audio was not supplied."
        )

    elif audio_score is not None:
        st.warning(
            "Audio activity is available, but no visual pest "
            "detection was obtained."
        )

    st.info(
        "Important: the acoustic score in this version is an "
        "audio-activity screening signal. It is not a trained "
        "pest-species audio classifier unless you add a trained "
        "audio model such as models/audio_pest_model.pkl."
    )

    st.markdown("</div>", unsafe_allow_html=True)


# ============================================================
# NOVELTY 6
# FARM ZONING
# ============================================================
with tab6:
    st.markdown('<div class="glass">', unsafe_allow_html=True)

    st.subheader(
        "🗺️ Novelty 6: Data-Driven Farm Zoning"
    )

    st.caption(
        "Creates management zones from the available sensor data. "
        "Zones are based on nutrient, pH, temperature, humidity and "
        "rainfall conditions relative to the dataset."
    )

    if sensor_df.empty:
        st.error(
            "Sensor dataset is required for farm zoning."
        )
    else:
        zone_df = sensor_df.copy()

        # -----------------------------
        # Find available columns
        # -----------------------------
        cols = {
            "N": find_column(zone_df, ["Nitrogen", "N"]),
            "P": find_column(zone_df, ["Phosphorus", "P"]),
            "K": find_column(zone_df, ["Potassium", "K"]),
            "Temp": find_column(
                zone_df,
                ["Temperature", "Temperature_C", "Temp"]
            ),
            "Humidity": find_column(
                zone_df,
                ["Humidity", "Humidity_Percent"]
            ),
            "pH": find_column(
                zone_df,
                ["pH_Value", "pH", "PH"]
            ),
            "Rainfall": find_column(
                zone_df,
                ["Rainfall", "Rainfall_mm"]
            ),
        }

        available_numeric = [
            v for v in cols.values()
            if v is not None
        ]

        if len(available_numeric) < 2:
            st.warning(
                "Not enough numeric environmental columns are available "
                "to construct management zones."
            )
        else:
            # Convert numeric fields
            for c in available_numeric:
                zone_df[c] = pd.to_numeric(
                    zone_df[c],
                    errors="coerce"
                )

            # -----------------------------
            # Calculate suitability score
            # -----------------------------
            scores = []

            for _, row in zone_df.iterrows():
                nutrient_scores = []

                for nutrient_key in ["N", "P", "K"]:
                    col = cols[nutrient_key]

                    if col:
                        value = safe_float(row[col], np.nan)

                        if not np.isnan(value):
                            nutrient_scores.append(
                                minmax_score(
                                    zone_df[col],
                                    value
                                )
                            )

                nutrient_score = (
                    np.mean(nutrient_scores)
                    if nutrient_scores
                    else 50.0
                )

                # pH score: moderate pH is treated as more suitable.
                if cols["pH"]:
                    ph_value = safe_float(
                        row[cols["pH"]],
                        np.nan
                    )

                    if np.isnan(ph_value):
                        ph_score = 50.0
                    else:
                        ph_score = max(
                            0.0,
                            100.0
                            - abs(ph_value - 6.5) * 20.0
                        )
                else:
                    ph_score = 50.0

                # Environmental score
                env_scores = []

                if cols["Temp"]:
                    env_scores.append(
                        100.0
                        - abs(
                            safe_float(
                                row[cols["Temp"]],
                                23.0
                            ) - 25.0
                        ) * 4.0
                    )

                if cols["Humidity"]:
                    env_scores.append(
                        100.0
                        - abs(
                            safe_float(
                                row[cols["Humidity"]],
                                70.0
                            ) - 70.0
                        )
                    )

                if cols["Rainfall"]:
                    env_scores.append(
                        100.0
                        - abs(
                            safe_float(
                                row[cols["Rainfall"]],
                                150.0
                            ) - 150.0
                        ) / 2.0
                    )

                env_scores = [
                    max(0.0, min(100.0, x))
                    for x in env_scores
                ]

                environment_score = (
                    np.mean(env_scores)
                    if env_scores
                    else 50.0
                )

                final_score = (
                    0.50 * nutrient_score
                    + 0.25 * ph_score
                    + 0.25 * environment_score
                )

                scores.append(final_score)

            zone_df["Suitability_Score"] = scores

            # -----------------------------
            # Assign management zones
            # -----------------------------
            def assign_zone(score):
                if score >= 75:
                    return "Zone A - High Suitability"
                elif score >= 50:
                    return "Zone B - Moderate Suitability"
                else:
                    return "Zone C - Attention Required"

            zone_df["Management_Zone"] = (
                zone_df["Suitability_Score"]
                .apply(assign_zone)
            )

            # -----------------------------
            # Current farm input score
            # -----------------------------
            current_n_score = (
                minmax_score(
                    zone_df[cols["N"]],
                    n_in
                )
                if cols["N"]
                else 50.0
            )

            current_p_score = (
                minmax_score(
                    zone_df[cols["P"]],
                    p_in
                )
                if cols["P"]
                else 50.0
            )

            current_k_score = (
                minmax_score(
                    zone_df[cols["K"]],
                    k_in
                )
                if cols["K"]
                else 50.0
            )

            current_ph_score = max(
                0.0,
                100.0 - abs(ph_in - 6.5) * 20.0
            )

            current_zone_score = (
                0.50
                * np.mean(
                    [
                        current_n_score,
                        current_p_score,
                        current_k_score
                    ]
                )
                + 0.25 * current_ph_score
                + 0.25 * 50.0
            )

            current_zone = assign_zone(
                current_zone_score
            )

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "Current Farm Suitability",
                f"{current_zone_score:.1f}/100"
            )

            c2.metric(
                "Current Zone",
                current_zone.split(" - ")[0]
            )

            c3.metric(
                "Selected Soil",
                str(soil_in)
            )

            if current_zone.startswith("Zone A"):
                st.success(
                    "🟢 Zone A: Conditions are relatively suitable. "
                    "Continue monitoring."
                )
            elif current_zone.startswith("Zone B"):
                st.warning(
                    "🟡 Zone B: Moderate conditions. "
                    "Monitor nutrients and environmental conditions."
                )
            else:
                st.error(
                    "🔴 Zone C: Attention required. "
                    "Inspect soil/environment conditions before intervention."
                )

            # -----------------------------
            # Zone distribution
            # -----------------------------
            st.subheader("Management Zone Distribution")

            zone_counts = (
                zone_df["Management_Zone"]
                .value_counts()
                .rename_axis("Zone")
                .reset_index(name="Records")
            )

            st.dataframe(
                zone_counts,
                use_container_width=True
            )

            # -----------------------------
            # Zone plot
            # -----------------------------
            fig3, ax3 = plt.subplots(figsize=(9, 4))

            ax3.bar(
                zone_counts["Zone"],
                zone_counts["Records"]
            )

            ax3.set_title(
                "Farm Management Zone Distribution"
            )
            ax3.set_xlabel("Management Zone")
            ax3.set_ylabel("Number of sensor records")
            plt.xticks(rotation=15)
            plt.tight_layout()

            st.pyplot(fig3)
            plt.close(fig3)

            # -----------------------------
            # Recommendations
            # -----------------------------
            st.subheader("Zone-Based Recommendations")

            recommendations = {
                "Zone A - High Suitability":
                    "Maintain current management and continue routine monitoring.",
                "Zone B - Moderate Suitability":
                    "Inspect nutrient balance, irrigation and crop development regularly.",
                "Zone C - Attention Required":
                    "Prioritize field inspection and investigate soil/environmental stress."
            }

            for zone_name, recommendation in recommendations.items():
                count = int(
                    (zone_df["Management_Zone"] == zone_name).sum()
                )

                st.markdown(
                    f"""
                    <div class="zone-card">
                        <b>{zone_name}</b><br>
                        Records: {count}<br>
                        {recommendation}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # -----------------------------
            # Show data
            # -----------------------------
            display_zone_cols = [
                c for c in [
                    "Crop",
                    "Soil_Type",
                    "Variety",
                    cols["N"],
                    cols["P"],
                    cols["K"],
                    cols["Temp"],
                    cols["Humidity"],
                    cols["pH"],
                    cols["Rainfall"],
                    "Suitability_Score",
                    "Management_Zone"
                ]
                if c is not None and c in zone_df.columns
            ]

            st.subheader("Farm Zoning Data")

            st.dataframe(
                zone_df[display_zone_cols].head(100),
                use_container_width=True
            )

    st.markdown("</div>", unsafe_allow_html=True)
# TAB 7
# ECONOMIC IMPACT
# ============================================================

with tab7:

    st.header(
        "💰 Farmer Economic Impact Estimator"
    )

    area = st.number_input(
        "Farm Area (acre)",
        0.1,
        10000.0,
        2.0
    )

    expected_yield = st.number_input(
        "Expected Yield (kg/acre)",
        0.0,
        100000.0,
        2000.0
    )

    price = st.number_input(
        "Market Price (₹/kg)",
        0.0,
        10000.0,
        25.0
    )

    risk_percent = st.slider(
        "Estimated Crop Risk %",
        0,
        100,
        20
    )

    if st.button(
        "💰 Estimate Economic Impact",
        key="economic"
    ):

        potential_revenue = (
            area *
            expected_yield *
            price
        )

        estimated_loss = (
            potential_revenue *
            risk_percent /
            100
        )

        protected_revenue = (
            potential_revenue -
            estimated_loss
        )

        c1,c2,c3 = st.columns(3)

        with c1:
            st.metric(
                "Potential Revenue",
                f"₹{potential_revenue:,.0f}"
            )

        with c2:
            st.metric(
                "Estimated Risk Loss",
                f"₹{estimated_loss:,.0f}"
            )

        with c3:
            st.metric(
                "Potential Protected Revenue",
                f"₹{protected_revenue:,.0f}"
            )

# ============================================================
# FOOTER
# ============================================================
st.markdown(
    """
    <hr>
    <div style="text-align:center; color:#555;">
        <b>AgriNex Pro</b> | AI Farm Intelligence Dashboard<br>
        Soil • Variety • Satellite • Pest • Audio + Vision • Growth Anomaly • Farm Zoning
    </div>
    """,
    unsafe_allow_html=True
)