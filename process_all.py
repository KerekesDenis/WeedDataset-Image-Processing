import os
import cv2
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "WeedCrop.v1i.yolov5pytorch")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
TECHNIQUES = ["grayscale", "equalized", "otsu"]

for t in TECHNIQUES:
    os.makedirs(os.path.join(OUT, t), exist_ok=True)

stats = {t: {"contrast": [], "brightness": [], "white": []} for t in TECHNIQUES}

for split in ["train", "valid", "test"]:
    img_dir = os.path.join(ROOT, split, "images")
    for name in os.listdir(img_dir):
        img = cv2.imread(os.path.join(img_dir, name))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        equalized = cv2.equalizeHist(gray)
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        for t, r in zip(TECHNIQUES, [gray, equalized, otsu]):
            cv2.imwrite(os.path.join(OUT, t, split + "_" + name), r)
            stats[t]["contrast"].append(r.std())
            stats[t]["brightness"].append(r.mean())
            stats[t]["white"].append((r == 255).mean() * 100)
    print(split, "done")

n = len(stats["grayscale"]["contrast"])
print(f"\nImages processed: {n}\n")
print(f"{'Technique':<12}{'Contrast(std)':>15}{'Brightness':>12}{'% white px':>12}")
for t in TECHNIQUES:
    s = stats[t]
    print(f"{t:<12}{np.mean(s['contrast']):>15.1f}{np.mean(s['brightness']):>12.1f}{np.mean(s['white']):>12.1f}")

# ---- charts (data only) ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

metrics = [("contrast", "Contrast (std of pixel values)"),
           ("brightness", "Mean brightness (0-255)"),
           ("white", "White pixels (%)")]
colors = ["#7f7f7f", "#1f77b4", "#ff7f0e"]

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, (key, title) in zip(axes, metrics):
    vals = [np.mean(stats[t][key]) for t in TECHNIQUES]
    bars = ax.bar(TECHNIQUES, vals, color=colors)
    ax.bar_label(bars, fmt="%.1f")
    ax.set_title(title)
plt.suptitle(f"Average over {n} images", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(OUT), "chart_averages.png"), dpi=100)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
for ax, (key, title) in zip(axes, metrics):
    ax.boxplot([stats[t][key] for t in TECHNIQUES], labels=TECHNIQUES)
    ax.set_title(title)
plt.suptitle(f"Distribution per image ({n} images)", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(os.path.dirname(OUT), "chart_distribution.png"), dpi=100)
