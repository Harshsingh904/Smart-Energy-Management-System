
import streamlit as st
import numpy as np
import pickle
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import tensorflow as tf
from tensorflow.keras.models import load_model


# PAGE CONFIG
st.set_page_config(
    page_title="Smart Energy Management System",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)


# CUSTOM CSS
st.markdown("""
<style>
html, body, [data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #e2e8f0;
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

[data-testid="stSidebar"] {
    background: rgba(15, 12, 41, 0.9);
}

.header-card {
    background: linear-gradient(135deg, #4f46e5, #7c3aed, #06b6d4);
    border-radius: 20px;
    padding: 2.5rem;
    margin-bottom: 2rem;
    text-align: center;
}

.header-card h1 {
    color: white;
    font-size: 2.4rem;
    font-weight: 800;
}

.header-card p {
    color: rgba(255,255,255,0.85);
}

.section-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #a78bfa;
    text-transform: uppercase;
    margin: 1.5rem 0;
    border-left: 3px solid #7c3aed;
    padding-left: 0.6rem;
}

label {
    color: #cbd5e1 !important;
}

div.stButton > button {
    background: linear-gradient(90deg, #4f46e5, #7c3aed);
    color: white;
    font-weight: 700;
    border: none;
    border-radius: 12px;
    padding: 0.85rem;
    width: 100%;
}

.result-card {
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    margin-top: 1rem;
}

.result-on {
    background: linear-gradient(135deg, #064e3b, #065f46);
    border: 1px solid #10b981;
}

.result-off {
    background: linear-gradient(135deg, #450a0a, #7f1d1d);
    border: 1px solid #ef4444;
}

.info-box, .rec-card {
    background: rgba(139, 92, 246, 0.1);
    border: 1px solid rgba(139, 92, 246, 0.3);
    border-radius: 12px;
    padding: 1rem;
    margin-top: 1rem;
}

.metric-chip {
    display: inline-block;
    background: rgba(139, 92, 246, 0.15);
    border: 1px solid rgba(139, 92, 246, 0.4);
    border-radius: 999px;
    padding: 0.25rem 0.85rem;
    margin: 0.2rem;
    color: #c4b5fd;
}

.rec-item {
    margin: 0.6rem 0;
    color: #cbd5e1;
}
</style>
""", unsafe_allow_html=True)


# LOAD MODEL AND SCALER
@st.cache_resource
def load_artifacts():
    model = load_model("model.h5", compile=False)

    with open("scaler.pkl", "rb") as file:
        scaler = pickle.load(file)

    return model, scaler


def check_files():
    required_files = ["model.h5", "scaler.pkl"]
    return [
        file for file in required_files
        if not os.path.exists(file)
    ]


# HEADER
st.markdown("""
<div class="header-card">
    <h1>⚡ Smart Energy Management System</h1>
    <p>Artificial Neural Network · Real-time Household Power Status Prediction</p>
</div>
""", unsafe_allow_html=True)


# SIDEBAR
with st.sidebar:
    st.markdown("## 🔮 Model Info")

    st.markdown("""
    <div class="info-box">
        <b>Architecture:</b><br>
        Input → Dense(16, ReLU) → BN → Dense(8, ReLU)
        → Dense(1, Sigmoid)<br><br>

        <b>Optimizer:</b> Adam<br>
        <b>Loss:</b> Binary Crossentropy<br>
        <b>Dataset:</b> UCI Household Power Consumption<br><br>

        <b>Target:</b> Power_Status<br>
        🟢 ON → Above median power<br>
        🔴 OFF → Below median power
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("## 📊 Features Used")

    features_info = {
        "🌡 Temperature": "Ambient temperature (°C)",
        "💧 Humidity": "Relative humidity (%)",
        "🕐 Hour": "Hour of day (0–23)",
        "⚡ Voltage": "Supply voltage (V)",
        "🔌 Global Intensity": "Current intensity (A)",
        "📟 Sub Metering Total": "Combined sub-metering (Wh)",
        "☀ Light Availability": "Daylight present"
    }

    for feature, description in features_info.items():
        st.markdown(f"**{feature}** — {description}")


# CHECK REQUIRED FILES
missing = check_files()

if missing:
    st.error(
        f"Missing files: {', '.join(missing)}. "
        "Please upload the trained model and scaler."
    )
    st.stop()


# LOAD ARTIFACTS
try:
    model, scaler = load_artifacts()
except Exception as error:
    st.error(f"Could not load model or scaler: {error}")
    st.stop()


# INPUT FORM
st.markdown(
    '<div class="section-title">'
    '🎛 Enter Environmental & Electrical Parameters'
    '</div>',
    unsafe_allow_html=True
)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("### 🌡 Environmental")

    temperature = st.slider(
        "Temperature (°C)",
        -10.0, 45.0, 22.0, 0.5
    )

    humidity = st.slider(
        "Humidity (%)",
        10.0, 100.0, 60.0, 1.0
    )

    hour = st.slider(
        "Hour of Day",
        0, 23, 14
    )

with col2:
    st.markdown("### ⚡ Electrical")

    voltage = st.number_input(
        "Voltage (V)",
        200.0, 260.0, 235.0, 0.5
    )

    global_intensity = st.number_input(
        "Global Intensity (A)",
        0.0, 20.0, 4.5, 0.1
    )

    sub_total = st.number_input(
        "Sub Metering Total (Wh)",
        0.0, 100.0, 12.0, 0.5
    )

with col3:
    st.markdown("### ☀ Lighting")

    light_option = st.selectbox(
        "Light Availability",
        ["Yes (Daytime)", "No (Night)"]
    )

    light_val = 1 if light_option.startswith("Yes") else 0

    st.markdown("""
    <div class="info-box">
        Adjust the parameters to match household conditions,
        then click Predict.
    </div>
    """, unsafe_allow_html=True)


# PREDICT BUTTON
st.markdown("<br>", unsafe_allow_html=True)

predict_btn = st.button(
    "🔍 Predict Power Status",
    use_container_width=True
)


# PREDICTION
if predict_btn:

    input_arr = np.array([[
        temperature,
        humidity,
        hour,
        voltage,
        global_intensity,
        sub_total,
        light_val
    ]], dtype=np.float32)

    try:
        input_scaled = scaler.transform(input_arr)

        prob = float(
            model.predict(input_scaled, verbose=0)[0][0]
        )

        label = int(prob >= 0.5)

        confidence = prob if label == 1 else 1 - prob
        conf_pct = confidence * 100

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    st.markdown("---")

    st.markdown(
        '<div class="section-title">📈 Prediction Result</div>',
        unsafe_allow_html=True
    )

    res_col, rec_col = st.columns([1, 1.2])

    with res_col:

        if label == 1:
            st.markdown(f"""
            <div class="result-card result-on">
                <div style="font-size:4rem;">🟢</div>
                <h2 style="color:#34d399;">
                    POWER ON — HIGH USAGE
                </h2>
                <p>Global active power is above median threshold.</p>
                <h3>Confidence: {conf_pct:.1f}%</h3>
                <span class="metric-chip">
                    Raw Probability: {prob:.4f}
                </span>
                <span class="metric-chip">
                    Threshold: 0.5000
                </span>
            </div>
            """, unsafe_allow_html=True)

        else:
            st.markdown(f"""
            <div class="result-card result-off">
                <div style="font-size:4rem;">🔴</div>
                <h2 style="color:#f87171;">
                    POWER OFF — LOW USAGE
                </h2>
                <p>Global active power is below median threshold.</p>
                <h3>Confidence: {conf_pct:.1f}%</h3>
                <span class="metric-chip">
                    Raw Probability: {prob:.4f}
                </span>
                <span class="metric-chip">
                    Threshold: 0.5000
                </span>
            </div>
            """, unsafe_allow_html=True)

    with rec_col:

        if label == 1:
            title = "⚠️ High Consumption — Energy Saving Tips"

            recommendations = [
                "Switch to energy-efficient LED lighting.",
                "Schedule heavy appliances during off-peak hours.",
                "Set thermostat 2–3°C lower to reduce HVAC consumption.",
                "Unplug idle chargers and standby electronics.",
                "Consider solar panels or battery storage.",
                "Use smart power strips to reduce standby loads."
            ]

        else:
            title = "✅ Low Consumption — Keep It Up!"

            recommendations = [
                "Current consumption is within the efficient range.",
                "Maintain off-peak scheduling for major appliances.",
                "Continue using natural daylight.",
                "Verify that heaters and ACs are set to auto-off.",
                "Monitor sub-metering trends weekly.",
                "Consider time-of-use tariffs."
            ]

        st.markdown(
            f'<div class="rec-card"><h3>{title}</h3>',
            unsafe_allow_html=True
        )

        for recommendation in recommendations:
            st.markdown(
                f'<div class="rec-item">🟢 {recommendation}</div>',
                unsafe_allow_html=True
            )

        st.markdown("</div>", unsafe_allow_html=True)


    # SUMMARY METRICS
    st.markdown("---")
    st.markdown("### 📊 Input Summary")

    m1, m2, m3, m4 = st.columns(4)

    m1.metric("Temperature", f"{temperature} °C")
    m2.metric("Humidity", f"{humidity} %")
    m3.metric("Voltage", f"{voltage} V")
    m4.metric("Global Intensity", f"{global_intensity} A")

    m5, m6, m7, m8 = st.columns(4)

    m5.metric("Sub Metering", f"{sub_total} Wh")
    m6.metric("Hour", f"{hour}:00")
    m7.metric("Light Available", "Yes" if light_val else "No")
    m8.metric("Confidence", f"{conf_pct:.1f}%")


# FOOTER
st.markdown("---")

st.markdown("""
<div style="text-align:center; color:#94a3b8; padding:1rem;">
    Smart Energy Management System · ANN Model<br>
    UCI Household Power Consumption Dataset<br>
    Built with TensorFlow / Keras and Streamlit
</div>
""", unsafe_allow_html=True)
