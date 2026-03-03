import cv2
from ultralytics import YOLO
import time
import csv
from datetime import datetime

# CSV log file
log_file = "drone_flight_log.csv"

# Write CSV header (UTF-8)
with open(log_file, mode='w', newline='', encoding='utf-8') as f:
    writer = csv.writer(f)
    writer.writerow(["Timestamp", "Object", "Action", "Confidence"])

# Simulated drone movement based on detections
def simulate_drone_action(detections, frame_width):
    action = "No Action"
    for det in detections:
        label = det['name']
        conf = det['confidence']
        x1, y1, x2, y2 = det['bbox']
        bbox_center_x = (x1 + x2) / 2

        # Follow person
        if label == "person" and conf > 0.5:
            if bbox_center_x < frame_width / 3:
                action = "⬅️ Move LEFT"
            elif bbox_center_x > frame_width * 2 / 3:
                action = "➡️ Move RIGHT"
            else:
                action = "⬆️ Aligned (center)"

            # Distance control (based on bbox width)
            bbox_width = x2 - x1
            if bbox_width > frame_width / 2:
                distance_action = "⛔ STOP (too close)"
            else:
                distance_action = "🟢 Maintain distance"
            
            return action, distance_action, label, conf

        # Obstacle avoidance
        elif label in ["chair", "car", "bicycle"] and conf > 0.5:
            action = "↩️ Avoid obstacle"
            return action, "", label, conf

    # If no person or obstacles detected
    action = "🔍 Searching for person... Rotating drone..."
    return action, "", "", 0


def main():
    model = YOLO("yolov8n.pt")  # Change if you have custom model
    cap = cv2.VideoCapture(0)   # 0 = webcam, or replace with video path

    if not cap.isOpened():
        print("❌ Cannot open camera/video")
        return

    # Video writer setup
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    video_file = f"drone_sim_{timestamp}.avi"
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(video_file, fourcc, 20.0, (frame_width, frame_height))

    print("✔ AI Drone Simulation Started...")
    print("Press ANY key in the video window to STOP.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(frame, conf=0.5)

        detections = []
        for result in results:
            for box, conf, cls in zip(result.boxes.xyxy,
                                      result.boxes.conf,
                                      result.boxes.cls):
                detections.append({
                    'bbox': box.tolist(),
                    'confidence': float(conf),
                    'name': model.names[int(cls)]
                })

        # Get simulated drone action
        action, distance_action, obj_label, conf = simulate_drone_action(detections, frame_width)
        print(f"{action} {distance_action}")

        # Log to CSV (UTF-8)
        if obj_label != "":
            with open(log_file, mode='a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([datetime.now().strftime("%H:%M:%S"), obj_label, action + " " + distance_action, round(conf, 2)])

        # Annotate frame
        annotated_frame = results[0].plot()
        cv2.putText(annotated_frame, action, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
        if distance_action:
            cv2.putText(annotated_frame, distance_action, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # Write frame to video
        out.write(annotated_frame)

        # Show frame
        cv2.imshow("AI Drone Simulation", annotated_frame)

        key = cv2.waitKey(1)
        if key != -1:  # Any key stops
            print("🔚 Stopping simulation...")
            break

        time.sleep(0.01)

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("✔ Simulation Ended.")
    print(f"Flight log saved as {log_file}")
    print(f"Simulation video saved as {video_file}")


if __name__ == "__main__":
    main()
