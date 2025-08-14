from fastapi import APIRouter, WebSocket
import cv2
import base64
import numpy as np
from datetime import datetime
import pickle
from app.config import EMBEDDINGS_PATH, SIMILARITY_THRESHOLD, ATTENDANCE_CSV
from app.utils.attendance import log_attendance
from insightface.app import FaceAnalysis

router = APIRouter()

# Load embeddings once (dict of {name: normalized embedding})
with open(EMBEDDINGS_PATH, "rb") as f:
    known_faces = pickle.load(f)

# Normalize embeddings
for name in known_faces:
    vec = np.array(known_faces[name], dtype=np.float32)
    norm = np.linalg.norm(vec)
    if norm > 0:
        known_faces[name] = vec / norm

# Initialize InsightFace model once
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

# Track logged names for deduplication in this session
logged_names = set()

@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    while True:
        try:
            # Receive base64 frame from client
            data = await websocket.receive_text()
            image_data = base64.b64decode(data.split(",")[1])
            np_arr = np.frombuffer(image_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            # Detect faces with InsightFace
            faces = app.get(frame)
            if faces:
                for face in faces:
                    box = face.bbox.astype(int)  # [x1, y1, x2, y2]
                    x1, y1, x2, y2 = box
                    w, h = x2 - x1, y2 - y1

                    emb = face.normed_embedding  # L2 normalized embedding

                    # Match with known faces
                    best_match_name = "Unknown"
                    best_score = -1
                    for name, ref_emb in known_faces.items():
                        sim = np.dot(emb, ref_emb)
                        if sim > best_score:
                            best_score = sim
                            best_match_name = name

                    # Check similarity threshold
                    if best_score < SIMILARITY_THRESHOLD:
                        best_match_name = "Unknown"

                    # Log attendance (uses your log_attendance with dedupe)
                    if best_match_name != "Unknown":
                        if best_match_name not in logged_names:
                            log_attendance(best_match_name)
                            logged_names.add(best_match_name)

                    # Draw bounding box and label with timestamp
                    color = (0, 255, 0) if best_match_name != "Unknown" else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    label = best_match_name
                    # Add time info next to name
                    time_str = datetime.now().strftime("%H:%M:%S")
                    label += f" {time_str}"

                    cv2.putText(frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Encode annotated frame to base64
            _, buffer = cv2.imencode(".jpg", frame)
            frame_base64 = base64.b64encode(buffer).decode("utf-8")

            # Send back to client
            await websocket.send_text(f"data:image/jpeg;base64,{frame_base64}")

        except Exception as e:
            print("[ERROR] WebSocket:", e)
            break
