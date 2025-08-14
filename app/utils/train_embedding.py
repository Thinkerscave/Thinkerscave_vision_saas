import os
import cv2
import pickle
import numpy as np
from tqdm import tqdm
from insightface.app import FaceAnalysis
from app.config import EMBEDDINGS_PATH, TRAIN_DIR
import logging

logging.basicConfig(level=logging.INFO, format="%(message)s")

def generate_embeddings():
    logging.info("\n🚀 Generating embeddings...")
    embedding_dict = {}

    # Load InsightFace model
    app = FaceAnalysis(name="buffalo_l")
    app.prepare(ctx_id=0, det_size=(640, 640))

    # Loop over all persons in train directory
    for person in tqdm(os.listdir(TRAIN_DIR)):
        person_dir = os.path.join(TRAIN_DIR, person)
        if not os.path.isdir(person_dir):
            continue

        embeddings = []
        logging.info(f"\n🔍 Processing: {person}")

        # Process each image
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)

            if img is None:
                logging.warning(f"⚠️ Could not read image: {img_path}")
                continue

            faces = app.get(img)

            if faces:
                main_face = max(faces, key=lambda f: f.bbox[2] - f.bbox[0])
                embeddings.append(main_face.embedding)
            else:
                logging.warning(f"🚫 No face found in: {img_path}")

        # Save mean embedding
        if embeddings:
            avg_emb = np.mean(np.array(embeddings), axis=0)
            norm_emb = avg_emb / np.linalg.norm(avg_emb)
            embedding_dict[person] = norm_emb.astype(np.float32)
            logging.info(f"✅ Saved embedding for: {person} ({len(embeddings)} images)")
        else:
            logging.warning(f"🚫 No embeddings generated for: {person}")

    # Save all embeddings to pickle
    with open(EMBEDDINGS_PATH, 'wb') as f:
        pickle.dump(embedding_dict, f)

    logging.info(f"\n📦 Saved embeddings for {len(embedding_dict)} people → {EMBEDDINGS_PATH}")


if __name__ == "__main__":
    generate_embeddings()
