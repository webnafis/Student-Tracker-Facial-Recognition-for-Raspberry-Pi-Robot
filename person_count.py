import cv2
import time
from ultralytics import YOLO

# Loads the nano YOLOv8 model. First run auto-downloads the weights (~6MB),
# so you need internet the very first time you run this script.
model = YOLO("yolov8n.pt")

prev_time = 0

# 0 = default webcam. If this opens the wrong camera, try 1, 2, etc.
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam. Try changing the index in cv2.VideoCapture(0).")
    exit()

print("Running. Press 'q' in the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to read frame from webcam.")
        break

    # classes=[0] restricts detection to the "person" class in the COCO dataset
    results = model(frame, classes=[0], verbose=False)

    person_count = 0
    for r in results:
        boxes = r.boxes
        person_count = len(boxes)
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    cv2.putText(frame, f"People count: {person_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # FPS = 1 / (time taken to process this one frame)
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time else 0
    prev_time = current_time
    cv2.putText(frame, f"FPS: {fps:.1f}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Person Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
