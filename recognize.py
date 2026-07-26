import cv2
import pickle
import numpy as np
import time
from insightface.app import FaceAnalysis

# Must match the model used in build_database.py, or embeddings won't compare correctly
app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

with open("face_database.pkl", "rb") as f:
    database = pickle.load(f)

known_ids = list(database.keys())
known_embeddings = np.array([database[i] for i in known_ids])
# Normalize once so we can use a fast dot product as cosine similarity
known_embeddings_norm = known_embeddings / np.linalg.norm(known_embeddings, axis=1, keepdims=True)

THRESHOLD = 0.45        # similarity cutoff to accept a match - tune based on testing (see notes below)
PRESENCE_WINDOW = 3.0   # seconds - someone counts as "currently present" if seen within this window

last_seen = {}  # person_id -> timestamp of most recent confident match

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Could not open webcam.")
    exit()

print("Running. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        embedding = face.embedding / np.linalg.norm(face.embedding)
        similarities = known_embeddings_norm @ embedding
        best_idx = np.argmax(similarities)
        best_score = similarities[best_idx]

        x1, y1, x2, y2 = map(int, face.bbox)

        if best_score >= THRESHOLD:
            person_id = known_ids[best_idx]
            last_seen[person_id] = time.time()
            label = f"{person_id} ({best_score:.2f})"
            color = (0, 255, 0)
        else:
            label = "Unknown"
            color = (0, 0, 255)

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    now = time.time()
    present_ids = [pid for pid, t in last_seen.items() if now - t <= PRESENCE_WINDOW]

    cv2.putText(frame, f"Present: {len(present_ids)} / {len(known_ids)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
