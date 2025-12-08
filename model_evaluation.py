import os
import glob
import yaml
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report

# === Paths ===
GT_LABELS = "test/labels"
PRED_LABELS = "runs/detect/predict/labels"
DATA_YAML = "data.yaml"  # or full path like "your_project/data.yaml"

# === Load class names from data.yaml ===
with open(DATA_YAML, 'r') as f:
    data_yaml = yaml.safe_load(f)
    class_names = data_yaml.get('names', [])

# === Parse YOLO labels ===
def parse_labels(folder):
    label_dict = {}
    for file in glob.glob(os.path.join(folder, "*.txt")):
        image_id = os.path.basename(file).replace(".txt", "")
        with open(file, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
            if not lines:
                continue
            try:
                class_ids = [int(line.split()[0]) for line in lines]
                label_dict[image_id] = class_ids
            except:
                continue
    return label_dict


gt = parse_labels(GT_LABELS)
pred = parse_labels(PRED_LABELS)

image_ids = sorted(set(gt.keys()) | set(pred.keys()))
y_true, y_pred = [], []

for img_id in image_ids:
    gt_ids = gt.get(img_id, [-1])
    pr_ids = pred.get(img_id, [-1])
    y_true.append(gt_ids[0])
    y_pred.append(pr_ids[0])

print("Sample y_true:", y_true[:10])
print("Sample y_pred:", y_pred[:10])
print("Unique in y_true:", set(y_true))
print("Unique in y_pred:", set(y_pred))
print("Number of class_names:", len(class_names))

print("✅ Ground Truth label files found:")
print(glob.glob(os.path.join(GT_LABELS, "*.txt"))[:5])

print("✅ Predicted label files found:")
print(glob.glob(os.path.join(PRED_LABELS, "*.txt"))[:5])



# === Evaluate ===

print(classification_report(
    y_true, y_pred,
    labels=list(range(len(class_names))),
    target_names=class_names
))

print("\n🟣 Confusion Matrix:\n")
cm = confusion_matrix(y_true, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='plasma', xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()
