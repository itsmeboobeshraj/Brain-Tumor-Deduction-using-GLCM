import numpy as np
import cv2

def generate_heatmap(image, coords, predictions, patch_size=32):
    heatmap = np.zeros(image.shape[:2])

    idx = 0
    for (i, j) in coords:
        heatmap[i:i+patch_size, j:j+patch_size] = predictions[idx]
        idx += 1

    heatmap = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX)
    heatmap = heatmap.astype(np.uint8)

    heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 0.6, heatmap_color, 0.4, 0)

    return overlay