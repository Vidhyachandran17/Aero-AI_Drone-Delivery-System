import cv2
import json
import joblib
import os
from ultralytics import YOLO
import numpy as np
import datetime

# -----------------------------
# Directory Setup
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

class AeroPipeline:
    def __init__(self):
        # -------------------------
        # Load ETA Prediction Model
        # -------------------------
        eta_model_path = os.path.join(MODEL_DIR, "eta_model.pkl")
        if not os.path.exists(eta_model_path):
            raise FileNotFoundError(f"ETA model not found at: {eta_model_path}")
        self.eta_model = joblib.load(eta_model_path)

        # -------------------------
        # Load YOLO Drone Model
        # -------------------------
        # Pretrained YOLOv8 nano model (downloads automatically if not present)
        self.drone_model = YOLO("yolov8n.pt")

    # -----------------------------
    # ETA Prediction
    # -----------------------------
    def predict_eta(self, distance_km, payload_kg, wind_speed):
        features = np.array([[distance_km, payload_kg, wind_speed]])
        prediction = self.eta_model.predict(features)[0]
        return round(prediction, 2)

    # -----------------------------
    # Drone Detection
    # -----------------------------
    def detect_drone(self, image_path):
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")

        print(f"\nDetecting objects in image: {image_path} ...")
        results = self.drone_model(image_path)

        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                confidence = float(box.conf)
                label = self.drone_model.names[cls_id]

                detections.append({
                    "label": label,
                    "confidence": round(confidence, 3)
                })

        return detections

    # -----------------------------
    # Full Pipeline Execution
    # -----------------------------
    def run_pipeline(self, order_details, image_path):
        eta_value = self.predict_eta(
            order_details["distance_km"],
            order_details["payload_kg"],
            order_details["wind_speed"]
        )

        drone_results = self.detect_drone(image_path)

        output = {
            "ETA_prediction_minutes": eta_value,
            "drone_detection": drone_results
        }

        return output

# -----------------------------
# Interactive CMD Input
# -----------------------------
if __name__ == "__main__":
    pipeline = AeroPipeline()

    print("------ Aero AI Drone Pipeline ------\n")

    try:
        # Get user inputs
        distance_km = float(input("Enter distance in km: "))
        payload_kg = float(input("Enter payload in kg: "))
        wind_speed = float(input("Enter wind speed (km/h): "))
        image_path = input("Enter image path (or leave blank to skip detection): ").strip()

        order = {
            "distance_km": distance_km,
            "payload_kg": payload_kg,
            "wind_speed": wind_speed
        }

        if image_path == "":
            # Skip drone detection
            result = {
                "ETA_prediction_minutes": pipeline.predict_eta(distance_km, payload_kg, wind_speed),
                "drone_detection": "Skipped (no image provided)"
            }
        else:
            result = pipeline.run_pipeline(order, image_path)

        # Print result in CMD
        print("\n------ Pipeline Result ------")
        print(json.dumps(result, indent=4))

        # ----------------------------
        # Save result to JSON file
        # ----------------------------
        if not os.path.exists(RESULTS_DIR):
            os.makedirs(RESULTS_DIR)

        timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"result_{timestamp}.json"
        filepath = os.path.join(RESULTS_DIR, filename)

        with open(filepath, "w") as f:
            json.dump({"inputs": order, "image_path": image_path, "output": result}, f, indent=4)

        print(f"\nResults saved to: {filepath}")

    except Exception as e:
        print("Error:", e)
