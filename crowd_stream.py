from flask import Flask, jsonify
import cv2
from ultralytics import YOLO
import threading
import time
import requests

app = Flask(__name__)

model = YOLO("yolov8n.pt")

TARGET_API = "https://smart-canteen-ordering-system-backend.onrender.com/crowd/update"

latest_data = {
    "people": 0,
    "level": "LOW",
    "status": "initializing"
}

lock = threading.Lock()


def get_crowd_level(count: int) -> str:
    if count <= 3:
        return "LOW"
    elif count <= 7:
        return "MEDIUM"
    return "HIGH"


def detect_people(frame) -> int:
    results = model(frame, verbose=False)
    count = 0

    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                count += 1

    return count


def crowd_worker():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera not accessible")
        return

    interval = 10
    next_run = time.time()

    last_sent_people = -1

    while True:
        ret, frame = cap.read()

        if ret:
            frame = cv2.resize(frame, (640, 480))  # performance optimization

            people_count = detect_people(frame)
            crowd_level = get_crowd_level(people_count)

            data = {
                "people": people_count,
                "level": crowd_level,
                "status": "running"
            }

            with lock:
                latest_data.update(data)

            # send only if changed
            if people_count != last_sent_people:
                try:
                    requests.post(TARGET_API, json=data, timeout=3)
                    print("Sent to API:", data)
                    last_sent_people = people_count
                except Exception as e:
                    print("API Error:", e)
            else:
                print("No change, skipped API call")

        else:
            print("Frame read failed")

        next_run += interval
        sleep_time = next_run - time.time()

        if sleep_time > 0:
            time.sleep(sleep_time)
        else:
            print("⚠️ Processing slower than 5 sec")
            next_run = time.time()


@app.route("/")
def home():
    return "Crowd Detection Server Running"


@app.route("/crowd", methods=["GET"])
def crowd():
    with lock:
        return jsonify(latest_data)


if __name__ == "__main__":
    t = threading.Thread(target=crowd_worker, daemon=True)
    t.start()

    app.run(host="0.0.0.0", port=5000, debug=False)
