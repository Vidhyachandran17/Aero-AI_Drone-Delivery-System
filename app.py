import streamlit as st
import pickle
import numpy as np
import os
from PIL import Image
from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(
    page_title="Aero AI - Drone Delivery Dashboard",
    page_icon="🚁",
    layout="wide",
)

# -----------------------------
# Paths
# -----------------------------
eta_model_path = r"D:\Users\Vidhya R\Desktop\AeroAI\models\eta_model.pkl"
yolo_model_path = "yolov8n.pt"
sample_data_path = r"D:\Users\Vidhya R\Desktop\AeroAI\data\sample_delivery_data.csv"

# -----------------------------
# Load ETA Model
# -----------------------------
@st.cache_resource
def load_eta_model():
    if not os.path.exists(eta_model_path):
        st.error(f"ETA model not found at: {eta_model_path}")
        return None
    try:
        with open(eta_model_path, "rb") as f:
            model = pickle.load(f)
        return model
    except Exception as e:
        st.error(f"Error loading ETA model: {e}")
        return None

eta_model = load_eta_model()

# -----------------------------
# Load YOLO Model
# -----------------------------
@st.cache_resource
def load_yolo_model():
    try:
        model = YOLO(yolo_model_path)
        return model
    except Exception as e:
        st.error(f"Error loading YOLO model: {e}")
        return None

yolo_model = load_yolo_model()

# -----------------------------
# Load Sample Data
# -----------------------------
def load_sample_data():
    if os.path.exists(sample_data_path):
        df = pd.read_csv(sample_data_path)
        df.columns = df.columns.str.strip()  # remove extra spaces
        return df
    else:
        st.warning("Sample data not found. Analysis & Insights will not work.")
        return None

df = load_sample_data()

# -----------------------------
# Check required columns
# -----------------------------
required_columns = ["Distance_km", "Payload_kg", "Wind_speed_kmh", "ETA_minutes"]
if df is not None:
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        st.error(f"Missing required columns in CSV: {missing_cols}")
        df = None

# -----------------------------
# HEADER
# -----------------------------
st.markdown(
    """
    <h1 style='text-align: center; color:#2E86C1;'>
        🚁 Aero AI - Drone Delivery Intelligence Dashboard
    </h1>
    <h3 style='text-align: center;'>
        ETA Prediction • Object Detection • Insights
    </h3>
    <hr>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Go to",
    [
        "Home",
        "ETA Prediction",
        "Object Detection",
        "Analysis Dashboard",
        "Insights",
    ]
)

# -----------------------------
# HOME PAGE
# -----------------------------
if menu == "Home":
    st.subheader("Welcome to Aero AI 🚁")
    st.write(
        """
        This dashboard helps you:

        - Predict drone delivery ETA  
        - Upload images for object detection  
        - Analyze prediction performance  
        - View auto-generated insights  
        """
    )

# -----------------------------
# ETA PREDICTION PAGE
# -----------------------------
elif menu == "ETA Prediction":
    st.subheader("🚁 Drone Delivery ETA Prediction")

    if eta_model is None:
        st.error("ETA model not loaded. Cannot make predictions.")
    else:
        distance = st.number_input("Distance (km)", min_value=1.0, step=0.5)
        payload = st.number_input("Payload (kg)", min_value=0.5, step=0.5)
        wind_speed = st.number_input("Wind Speed (km/h)", min_value=0.0, step=0.5)

        if st.button("Predict ETA"):
            try:
                features = np.array([[distance, payload, wind_speed]])
                eta_prediction = float(eta_model.predict(features)[0])
                st.success(f"Estimated Delivery Time: 📦 {eta_prediction:.2f} minutes")
            except Exception as e:
                st.error(f"Prediction Error: {e}")

# -----------------------------
# OBJECT DETECTION PAGE
# -----------------------------
elif menu == "Object Detection":
    st.subheader("🛰 Object Detection (YOLOv8)")

    st.info("Upload an image to detect objects using pre-trained YOLOv8 model.")

    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        if yolo_model is None:
            st.error("YOLO model not loaded. Cannot perform detection.")
        else:
            image = Image.open(uploaded_file).convert("RGB")
            temp_path = "temp_uploaded_image.jpg"
            image.save(temp_path)

            results = yolo_model.predict(temp_path, conf=0.5)
            annotated_image = results[0].plot()
            st.image(annotated_image, caption="Detected Objects with Bounding Boxes", width=700)

            if len(results[0].boxes) > 0:
                st.write("Detected objects:")
                for box, cls, conf in zip(results[0].boxes.xyxy, results[0].boxes.cls, results[0].boxes.conf):
                    st.write(f"- Class: {yolo_model.names[int(cls)]}, Confidence: {conf:.2f}")
            else:
                st.write("No objects detected with confidence >= 0.5")

# -----------------------------
# ANALYSIS DASHBOARD PAGE
# -----------------------------
elif menu == "Analysis Dashboard":
    st.subheader("📊 Analysis Dashboard")

    if df is not None:
        st.dataframe(df.head())

        st.markdown("### Delivery Time vs Distance")
        fig, ax = plt.subplots()
        sns.scatterplot(data=df, x="Distance_km", y="ETA_minutes", hue="Payload_kg", palette="viridis", ax=ax)
        st.pyplot(fig)

        st.markdown("### Payload Distribution")
        fig2, ax2 = plt.subplots()
        sns.histplot(df["Payload_kg"], bins=10, kde=True, color="skyblue", ax=ax2)
        st.pyplot(fig2)

        st.markdown("### Wind Speed vs ETA")
        fig3, ax3 = plt.subplots()
        sns.boxplot(data=df, x="Wind_speed_kmh", y="ETA_minutes", ax=ax3)
        st.pyplot(fig3)

        st.markdown("### Key Metrics")
        col1, col2, col3 = st.columns(3)
        col1.metric("Average ETA (min)", f"{df['ETA_minutes'].mean():.2f}")
        col2.metric("Max Distance (km)", f"{df['Distance_km'].max():.2f}")
        col3.metric("Total Deliveries", f"{len(df)}")
    else:
        st.warning("No data available for Analysis Dashboard. Please check the CSV path or columns.")

# -----------------------------
# INSIGHTS PAGE
# -----------------------------
elif menu == "Insights":
    st.subheader("💡 Auto-Generated Insights")

    if df is not None:
        insights = []

        avg_eta = df['ETA_minutes'].mean()
        max_distance = df['Distance_km'].max()
        payloads = df['Payload_kg']

        insights.append(f"📦 Average delivery time is approximately {avg_eta:.2f} minutes.")
        insights.append(f"🛣️ Maximum delivery distance recorded is {max_distance:.2f} km.")
        insights.append(f"⚖️ Payload range: {payloads.min()} kg - {payloads.max()} kg.")

        if "Wind_speed_kmh" in df.columns:
            high_wind_eta = df[df['Wind_speed_kmh'] > 20]['ETA_minutes'].mean()
            if not np.isnan(high_wind_eta):
                insights.append(f"🌬️ Deliveries in high wind (>20 km/h) take on average {high_wind_eta:.2f} minutes.")

        st.markdown("### Key Insights")
        for i, insight in enumerate(insights, 1):
            st.write(f"{i}. {insight}")

        st.info("These insights are generated based on your delivery data and can help improve ETA predictions and planning.")
    else:
        st.warning("No data available for insights. Please check the CSV path or columns.")
