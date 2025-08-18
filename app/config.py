# app/config.py
import os

# Base directory of your project
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Paths for datasets
TRAIN_DIR = os.path.join(BASE_DIR, "app", "data", "images", "train")
TEST_DIR = os.path.join(BASE_DIR, "app", "data", "images", "test")

# Path to store embeddings
EMBEDDINGS_PATH = os.path.join(BASE_DIR, "app", "data", "embeddings.pkl")

# Path for attendance CSV
ATTENDANCE_CSV = os.path.join(BASE_DIR, "app", "data", "attendance.csv")

# Similarity threshold for recognition
SIMILARITY_THRESHOLD = 0.3  # Adjust as needed

# Detection size for InsightFace
DETECTION_SIZE = (640, 640)

# Context ID: -1 for CPU, 0 for GPU
CTX_ID = -1

# LOG_DEDUPE_SECONDS = 5 * 60       # don't log same person more than once within this many seconds

