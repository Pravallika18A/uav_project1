from flask import Flask, request, jsonify, render_template
from ultralytics import YOLO
import cv2
import numpy as np
import os

app = Flask(__name__)

model = YOLO("yolov8n.pt")


# ---------------- DETECTION ----------------
def detect_objects(image_path):
    try:
        results = model(image_path)

        img = cv2.imread(image_path)
        if img is None:
            return [], 0, 0, 0, 0, ""

        detections = []
        human_count = 0
        vehicle_count = 0
        animal_count = 0
        total_conf = 0.0
        count = 0

        for r in results:
            if r.boxes is None:
                continue

            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                label = None
                color = (0, 255, 0)

                if cls == 0:
                    label = "person"
                    human_count += 1
                    color = (0, 255, 0)

                elif cls in [2, 3, 5, 7]:
                    label = "vehicle"
                    vehicle_count += 1
                    color = (255, 0, 0)

                elif cls in [15, 16, 17, 18, 19]:
                    label = "animal"
                    animal_count += 1
                    color = (0, 0, 255)

                else:
                    continue

                total_conf += float(conf)
                count += 1

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                cv2.putText(img, f"{label} {conf:.2f}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            color,
                            2)

                detections.append({
                    "object": str(label),
                    "confidence": float(round(conf, 2))
                })

        os.makedirs("static", exist_ok=True)
        output_path = "static/output.jpg"
        cv2.imwrite(output_path, img)

        avg_conf = float(round(total_conf / count, 2)) if count > 0 else 0.0

        return detections, human_count, vehicle_count, animal_count, avg_conf, output_path

    except Exception as e:
        print("DETECTION ERROR:", e)
        return [], 0, 0, 0, 0.0, ""


# ---------------- SMOKE ----------------
def smoke_percentage(image_path):
    try:
        img = cv2.imread(image_path)
        if img is None:
            return 0.0

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 180, 255, cv2.THRESH_BINARY)

        smoke = float(np.sum(thresh == 255))
        total = float(img.shape[0] * img.shape[1])

        return float(round((smoke / total) * 100, 2))

    except Exception as e:
        print("SMOKE ERROR:", e)
        return 0.0


# ---------------- ROUTES ----------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    try:
        if "image" not in request.files:
            return jsonify({"status": "error", "message": "No file uploaded"})

        file = request.files["image"]

        if file.filename == "":
            return jsonify({"status": "error", "message": "No file selected"})

        path = "temp.jpg"
        file.save(path)

        detections, humans, vehicles, animals, conf, img_path = detect_objects(path)
        smoke = smoke_percentage(path)

        return jsonify({
            "status": "success",
            "detections": detections,
            "humans": int(humans),
            "vehicles": int(vehicles),
            "animals": int(animals),
            "smoke_percentage": float(smoke),
            "fire_detected": bool(smoke > 15),   # 🔥 FIXED
            "confidence_score": float(conf),     # 🔥 FIXED
            "image_url": str(img_path)
        })

    except Exception as e:
        print("ANALYZE ERROR:", e)
        return jsonify({"status": "error", "message": str(e)})


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)