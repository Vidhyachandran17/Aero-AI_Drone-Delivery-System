import cv2
from ultralytics import YOLO
import time

def main():
    # Load YOLO model (use your model path or yolov8n.pt)
    print("Loading YOLO model...")
    model = YOLO("yolov8n.pt")   # change if you trained custom model
    
    # Open webcam (0 = laptop camera, change to 1 for USB camera)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ ERROR: Unable to access the camera")
        return

    print("✔ Camera connected. Starting real-time detection...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Camera frame not received")
            break

        # Run YOLO on the frame
        results = model.predict(frame, conf=0.5)

        # Plot results on image
        annotated_frame = results[0].plot()

        # Display output
        cv2.imshow("AeroAI - Live YOLO Detection", annotated_frame)

        # Press 'q' to quit the window
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

        time.sleep(0.01)  # smooth display

    cap.release()
    cv2.destroyAllWindows()
    print("🔚 Live detection stopped.")

if __name__ == "__main__":
    main()
