import cv2
import numpy as np
import joblib

from .roi import crop_roi
from .glcm import extract_glcm_features
from .heatmap import generate_heatmap

model, scaler = joblib.load("models/model.pkl")

PATCH_SIZE = 64
GRAY_LEVELS = 16

def predict_image_with_heatmap(image_path):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Invalid image")
    roi = crop_roi(image)
    features, coords = extract_glcm_features(
        roi,
        patch_size=PATCH_SIZE,
        levels=GRAY_LEVELS
    )

    features = scaler.transform(features)
    probs = model.predict_proba(features)[:, 1]
    predictions = (probs > 0.5).astype(int)

    avg_prob = np.mean(probs)

    if avg_prob > 0.5:
        result = "Tumor Detected"
    else:
        result = "No Tumor"

    heatmap = generate_heatmap(roi, coords, probs, PATCH_SIZE)

    return result, float(avg_prob), heatmap