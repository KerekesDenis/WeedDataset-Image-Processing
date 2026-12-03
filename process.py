import os
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "WeedCrop.v1i.yolov5pytorch", "test")
IMG_DIR = os.path.join(DATA, "images")
LBL_DIR = os.path.join(DATA, "labels")
N_IMAGES = 4
COLORS = {0: (0, 255, 0), 1: (255, 0, 0)}  # crop = green, weed = red (RGB)


def draw_labels(img, label_path):
    """Draw the YOLO boxes (class cx cy w h, normalized) on a copy of the image."""
    img = img.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    h, w = img.shape[:2]
    if os.path.exists(label_path):
        for line in open(label_path):
            parts = line.split()
            c = int(parts[0])
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(img, (x1, y1), (x2, y2), COLORS[c], 2)
    return img


files = sorted(os.listdir(IMG_DIR))[:N_IMAGES]
titles = ["Original", "1. Grayscale", "2. Histogram equalization", "3. Otsu threshold"]

fig, axes = plt.subplots(N_IMAGES, 4, figsize=(16, 4 * N_IMAGES))

for row, name in enumerate(files):
    img = cv2.cvtColor(cv2.imread(os.path.join(IMG_DIR, name)), cv2.COLOR_BGR2RGB)
    lbl = os.path.join(LBL_DIR, os.path.splitext(name)[0] + ".txt")

    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)                 # technique 1
    equalized = cv2.equalizeHist(gray)                           # technique 2
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)  # technique 3

    results = [img, gray, equalized, binary]
    print(name[:12], "| std (contrast):",
          " ".join(f"{t.split('.')[-1].strip()}={r.std():.1f}" for t, r in zip(titles[1:], results[1:])),
          "| mean brightness:", " ".join(f"{r.mean():.0f}" for r in results[1:]))

    for col, (t, r) in enumerate(zip(titles, results)):
        axes[row, col].imshow(draw_labels(r, lbl))
        axes[row, col].axis("off")
        if row == 0:
            axes[row, col].set_title(t, fontsize=14)

plt.suptitle("Green = crop, Red = weed", fontsize=12)
plt.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "comparison.png")
plt.savefig(out, dpi=80)
print("saved", out)
