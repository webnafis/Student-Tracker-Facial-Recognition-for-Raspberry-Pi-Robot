import os
import cv2
import pickle
from insightface.app import FaceAnalysis

# buffalo_s = the "small" InsightFace model pack. Good balance of speed/accuracy on CPU,
# and small enough to also run later on the Raspberry Pi. Keep this consistent everywhere -
# switching model packs later means re-enrolling everyone, since embeddings won't match across models.
app = FaceAnalysis(name="buffalo_s", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

DATASET_DIR = "known_faces"     # one photo per person, filename = their ID
OUTPUT_FILE = "face_database.pkl"

database = {}  # person_id -> embedding vector

for filename in os.listdir(DATASET_DIR):
    path = os.path.join(DATASET_DIR, filename)
    img = cv2.imread(path)
    if img is None:
        print(f"Could not read {filename}, skipping.")
        continue

    faces = app.get(img)
    if len(faces) == 0:
        print(f"No face found in {filename}, skipping.")
        continue
    if len(faces) > 1:
        print(f"Multiple faces found in {filename}, using the largest one.")

    # If a photo accidentally has extra people in the background, use the biggest face
    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    person_id = os.path.splitext(filename)[0]
    database[person_id] = face.embedding
    print(f"Enrolled: {person_id}")

with open(OUTPUT_FILE, "wb") as f:
    pickle.dump(database, f)

print(f"\nDone. Enrolled {len(database)} people into {OUTPUT_FILE}")
