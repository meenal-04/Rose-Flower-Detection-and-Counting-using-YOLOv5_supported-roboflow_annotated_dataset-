import os
import torch
import pandas as pd
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# Load model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='best.pt')

# Directory with test images
test_dir = "test_images"  # Folder of images to test
ground_truth = {
    "image1.jpg": ["red", "yellow"],
    "image2.jpg": ["red"],
    "image3.jpg": [],  # no rose
}

y_true = []
y_pred = []

for filename in os.listdir(test_dir):
    if filename.endswith((".jpg", ".jpeg", ".png")):
        img_path = os.path.join(test_dir, filename)
        results = model(img_path)
        detected_classes = results.pandas().xyxy[0]["name"].unique().tolist()

        # True values
        actual = ground_truth.get(filename, [])
        for class_label in set(actual + detected_classes):
            y_true.append(1 if class_label in actual else 0)
            y_pred.append(1 if class_label in detected_classes else 0)

# Compute metrics
print("Accuracy:", accuracy_score(y_true, y_pred))
print("Precision:", precision_score(y_true, y_pred))
print("Recall:", recall_score(y_true, y_pred))
print("F1 Score:", f1_score(y_true, y_pred))
