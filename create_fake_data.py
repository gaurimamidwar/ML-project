"""
create_fake_data.py
-------------------
Generates synthetic data (fake images + labels.txt) for testing the
multilabel classification pipeline without the real dataset.
"""

import os
import random
from PIL import Image
import torch

# ── Config ────────────────────────────────────────────────────────────────────
NUM_IMAGES  = 50        # small number for quick demo
IMG_WIDTH   = 224
IMG_HEIGHT  = 224
NA_PROB     = 0.1
POS_PROBS   = [0.5, 0.4, 0.3, 0.2]
OUTPUT_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), "images")
LABELS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "labels.txt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Generating {NUM_IMAGES} fake images...")
for i in range(NUM_IMAGES):
    img = Image.new('RGB', (IMG_WIDTH, IMG_HEIGHT), 
                    color=(random.randint(0,255), random.randint(0,255), random.randint(0,255)))
    img.save(os.path.join(OUTPUT_DIR, f"image_{i}.jpg"))

print("Generating labels.txt...")
lines = ["Image Name\tAttr1\tAttr2\tAttr3\tAttr4"]
for i in range(NUM_IMAGES):
    row = [f"image_{i}.jpg"]
    for p in POS_PROBS:
        if random.random() < NA_PROB:
            row.append("NA")
        else:
            row.append("1" if random.random() < p else "0")
    lines.append("\t".join(row))

with open(LABELS_FILE, "w") as f:
    f.write("\n".join(lines) + "\n")

print("✅ Fake data created.")
