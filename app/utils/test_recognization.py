import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, precision_score, recall_score, f1_score
from insightface.app import FaceAnalysis

def run_face_recognition_test(
    app: FaceAnalysis,
    known_faces: dict,
    test_dir: str,
    similarity_threshold: float,
    log_attendance_func=None,  # optional attendance logging function
    plot_confusion: bool = True,
):
    """
    Run face recognition test on all images in test_dir using known_faces embeddings.
    
    Args:
        app (FaceAnalysis): Initialized InsightFace face analysis model.
        known_faces (dict): Dictionary {name: normalized_embedding}.
        test_dir (str): Path to folder with test images.
        similarity_threshold (float): Cosine similarity threshold for recognition.
        log_attendance_func (callable, optional): Function to log attendance. Should accept one string argument (name).
        plot_confusion (bool): Whether to plot confusion matrix at end.
    
    Returns:
        dict: Summary metrics including accuracy, precision, recall, f1, and detailed results list.
    """

    correct = 0
    total = 0
    detailed_results = []

    print(f"\n📸 Testing all images from: {test_dir}")

    for img_name in os.listdir(test_dir):
        if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        img_path = os.path.join(test_dir, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        faces = app.get(img)
        if not faces:
            print(f"🚫 No face detected in {img_name}")
            continue

        # Most confident face only
        face = max(faces, key=lambda f: f.det_score)
        emb = face.normed_embedding

        best_match_name = "Unknown"
        best_score = -1

        for name, ref_emb in known_faces.items():
            sim = np.dot(emb, ref_emb)
            if sim > best_score:
                best_score = sim
                best_match_name = name

        total += 1
        is_correct = best_score >= similarity_threshold

        if is_correct:
            correct += 1
            if log_attendance_func:
                log_attendance_func(best_match_name)
        else:
            if log_attendance_func:
                log_attendance_func("Unknown")

        detailed_results.append({
            'image': img_name,
            'predicted': best_match_name if is_correct else "Unknown",
            'score': round(best_score, 4),
            'correct': is_correct
        })

        print(f"\n🧪 Test Image: {img_name}")
        print(f"✅ Predicted: {best_match_name if is_correct else 'Unknown'}")
        print(f"🔗 Similarity Score: {best_score:.4f}")
        print(f"🎯 Match: {'✅ Correct' if is_correct else '❌ Incorrect'}")

    accuracy = (correct / total) * 100 if total > 0 else 0
    print(f"\n📊 Accuracy: {accuracy:.2f}% ({correct}/{total})")

    # Confusion Matrix calculation
    TP = FP = FN = TN = 0
    for row in detailed_results:
        actual_name = row['image'].split('_')[0].strip().lower()
        predicted_name = row['predicted'].strip().lower()
        score = row['score']

        if predicted_name == actual_name and score >= similarity_threshold:
            TP += 1
        elif predicted_name != actual_name and score >= similarity_threshold:
            FP += 1
        elif predicted_name != actual_name and score < similarity_threshold:
            FN += 1
        else:
            TN += 1

    conf_matrix = np.array([[TP, FP],
                            [FN, TN]])

    if plot_confusion:
        labels = np.array([["True Positive", "False Positive"],
                           ["False Negative", "True Negative"]])

        plt.figure(figsize=(6, 6))
        sns.heatmap(conf_matrix, annot=labels + "\n" + conf_matrix.astype(str), fmt='', cmap='Blues',
                    xticklabels=["Actual Positive", "Actual Negative"],
                    yticklabels=["Predicted Positive", "Predicted Negative"])
        plt.title("2x2 Confusion Matrix (TP / FP / FN / TN)", fontsize=14)
        plt.xlabel("True Class")
        plt.ylabel("Predicted Class")
        plt.tight_layout()
        plt.show()

    # sklearn metrics
    y_true = []
    y_pred = []

    for result in detailed_results:
        actual_label = result['image'].split('_')[0]
        predicted_label = result['predicted']
        y_true.append(actual_label)
        y_pred.append(predicted_label)

    labels = sorted(set(y_true) | set(y_pred))

    print("Classification Report:")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    print(f"\n📊 Macro-averaged Precision: {precision:.2f}")
    print(f"📊 Macro-averaged Recall:    {recall:.2f}")
    print(f"📊 Macro-averaged F1 Score:  {f1:.2f}")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "detailed_results": detailed_results,
        "confusion_matrix": conf_matrix
    }
