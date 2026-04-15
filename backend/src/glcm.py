import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def extract_glcm_features(image, patch_size=32, levels=16):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Quantize the image to reduce GLCM matrix size and speed up extraction.
    bin_size = 256 // levels
    gray = np.minimum(gray // bin_size, levels - 1).astype(np.uint8)
    h, w = gray.shape

    features = []
    coords = []

    for i in range(0, h - patch_size, patch_size):
        for j in range(0, w - patch_size, patch_size):
            patch = gray[i:i+patch_size, j:j+patch_size]

            glcm = graycomatrix(patch, [1], [0], levels, symmetric=True, normed=True)

            contrast = graycoprops(glcm, 'contrast')[0, 0]
            energy = graycoprops(glcm, 'energy')[0, 0]
            homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
            correlation = graycoprops(glcm, 'correlation')[0, 0]

            features.append([contrast, energy, homogeneity, correlation])
            coords.append((i, j))

    return np.array(features), coords