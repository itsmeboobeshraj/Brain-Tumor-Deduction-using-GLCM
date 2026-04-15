import os
import cv2
import numpy as np
import joblib

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

from backend.src.roi import crop_roi
from backend.src.glcm import extract_glcm_features

X = []
y = []

BASE_DIR = os.path.dirname(__file__)
DATASET_PATH = os.path.join(BASE_DIR, "dataset")
PATCH_SIZE = 64
GRAY_LEVELS = 16

for label, folder in enumerate(["no_tumor", "tumor"]):
    path = os.path.join(DATASET_PATH, folder)

    for file in os.listdir(path):
        img_path = os.path.join(path, file)
        image = cv2.imread(img_path)

        if image is None:
            continue

        roi = crop_roi(image)
        features, _ = extract_glcm_features(roi, patch_size=PATCH_SIZE, levels=GRAY_LEVELS)

        for f in features:
            X.append(f)
            y.append(label)

X = np.array(X)
y = np.array(y)
print(f"Processed {len(X)} patch samples from {sum([len(os.listdir(os.path.join(DATASET_PATH, f))) for f in ['no_tumor','tumor']])} images")

scaler = StandardScaler()
X = scaler.fit_transform(X)

model = SVC(probability=True)
model.fit(X, y)

import os
model_path = "models/model.pkl"
if os.path.exists(model_path):
    os.remove(model_path)

joblib.dump((model, scaler), model_path)

print("Model trained & saved")