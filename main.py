from ultralytics import YOLO
import cv2
import numpy as np

# Load YOLO model
model = YOLO("yolov8n.pt")

# Detect humans + vehicles
def detect_objects(image_path):
    results = model(image_path)
    output = []

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if cls == 0:
                label = "person"
            elif cls in [2, 3, 5, 7]:
                label = "vehicle"
            else:
                continue

            output.append({
                "object": label,
                "confidence": round(conf, 2)
            })

    return output

# Smoke % calculation
def smoke_percentage(image_path):
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

    smoke = np.sum(thresh == 255)
    total = img.shape[0] * img.shape[1]

    return round((smoke / total) * 100, 2)

# Final analysis
def analyze(image_path):
    return {
        "detections": detect_objects(image_path),
        "smoke_percentage": smoke_percentage(image_path)
    }

# Run
if __name__ == "__main__":
    result = analyze("test.jpg")   # 👉 put your image here
    print(result)