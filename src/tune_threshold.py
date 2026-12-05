import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "..")
)

DATASET_DIR = PROJECT_DIR
IMAGE_DIR = os.path.join(DATASET_DIR, "train_images", "train_images")
CSV_PATH = os.path.join(DATASET_DIR, "labels_train.csv")
CHECKPOINT = os.path.join(
    DATASET_DIR, "DA2_resnet18_results", "resnet18_best.pth"
)
OUTPUT_DIR = SCRIPT_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 16
CLASS_NAMES = ["Normal", "Bacterial", "Viral"]

# The threshold applies to the Viral softmax probability.
# If Viral probability reaches the threshold, predict Viral.
# Otherwise choose the higher-probability non-Viral class.
THRESHOLDS = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
              0.40, 0.45, 0.50, 0.55, 0.60, 0.65]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Device:", DEVICE)
print("Checkpoint:", CHECKPOINT)
print("Output folder:", OUTPUT_DIR)

if not os.path.isfile(CHECKPOINT):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT}"
    )
if not os.path.isfile(CSV_PATH):
    raise FileNotFoundError(f"Dataset CSV not found: {CSV_PATH}")
if not os.path.isdir(IMAGE_DIR):
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

# --------------------------------------------------
# 2. Re-create the exact validation split
# --------------------------------------------------
df = pd.read_csv(CSV_PATH)

_, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["class_id"],
)

print("Validation images:", len(val_df))

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class ChestXrayDataset(Dataset):
    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        path = os.path.join(IMAGE_DIR, row["file_name"])

        with Image.open(path) as image:
            image = image.convert("RGB")
            image = val_transform(image)

        return image, int(row["class_id"]), str(row["file_name"])


val_loader = DataLoader(
    ChestXrayDataset(val_df),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

# --------------------------------------------------
# 3. Load the saved ResNet18 checkpoint
# --------------------------------------------------
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 3)

state_dict = torch.load(CHECKPOINT, map_location="cpu")
model.load_state_dict(state_dict)
model = model.to(DEVICE)
model.eval()

print("Saved ResNet18 checkpoint loaded successfully.")

# --------------------------------------------------
# 4. Collect probabilities once
# --------------------------------------------------
all_labels = []
all_files = []
all_probs = []

with torch.no_grad():
    for images, labels, filenames in val_loader:
        images = images.to(DEVICE)
        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()

        all_probs.extend(probs)
        all_labels.extend(labels.numpy().tolist())
        all_files.extend(list(filenames))

y_true = np.asarray(all_labels, dtype=int)
probabilities = np.asarray(all_probs)

# --------------------------------------------------
# 5. Evaluate each Viral threshold
# --------------------------------------------------
metric_rows = []
prediction_rows = []
confusion_text = []

for threshold in THRESHOLDS:
    # Start with the best non-Viral class.
    nonviral_probs = probabilities[:, :2]
    predictions = nonviral_probs.argmax(axis=1)

    # Override with Viral whenever its probability meets
    # the chosen threshold.
    viral_mask = probabilities[:, 2] >= threshold
    predictions[viral_mask] = 2

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            predictions,
            labels=[0, 1, 2],
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_true, predictions, labels=[0, 1, 2])

    metric_rows.append({
        "viral_threshold": threshold,
        "accuracy_percent": accuracy_score(y_true, predictions) * 100,
        "macro_f1_percent": np.mean(f1) * 100,
        "normal_precision_percent": precision[0] * 100,
        "normal_recall_percent": recall[0] * 100,
        "bacterial_precision_percent": precision[1] * 100,
        "bacterial_recall_percent": recall[1] * 100,
        "viral_precision_percent": precision[2] * 100,
        "viral_recall_percent": recall[2] * 100,
        "normal_f1_percent": f1[0] * 100,
        "bacterial_f1_percent": f1[1] * 100,
        "viral_f1_percent": f1[2] * 100,
        "normal_support": int(support[0]),
        "bacterial_support": int(support[1]),
        "viral_support": int(support[2]),
        "viral_predicted_count": int((predictions == 2).sum()),
    })

    confusion_text.append(
        f"\nViral threshold: {threshold:.2f}\n"
        "Rows = actual [Normal, Bacterial, Viral]; "
        "columns = predicted [Normal, Bacterial, Viral]\n"
        + np.array2string(cm)
    )

    for i, filename in enumerate(all_files):
        prediction_rows.append({
            "file_name": filename,
            "actual_class": CLASS_NAMES[y_true[i]],
            "viral_threshold": threshold,
            "prob_normal": float(probabilities[i, 0]),
            "prob_bacterial": float(probabilities[i, 1]),
            "prob_viral": float(probabilities[i, 2]),
            "predicted_class": CLASS_NAMES[predictions[i]],
            "correct": bool(predictions[i] == y_true[i]),
        })

metrics_path = os.path.join(OUTPUT_DIR, "threshold_metrics.csv")
predictions_path = os.path.join(OUTPUT_DIR, "threshold_predictions.csv")
confusion_path = os.path.join(OUTPUT_DIR, "confusion_matrices.txt")

pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
pd.DataFrame(prediction_rows).to_csv(predictions_path, index=False)

with open(confusion_path, "w") as f:
    f.write("ResNet18 Viral threshold experiment\n")
    f.write("Same saved checkpoint and validation split for all thresholds.\n")
    f.write("Exploratory analysis, not an independent final evaluation.\n")
    f.write("\n".join(confusion_text))

print("\nTHRESHOLD RESULTS")
print(
    pd.DataFrame(metric_rows)[[
        "viral_threshold",
        "accuracy_percent",
        "bacterial_recall_percent",
        "viral_precision_percent",
        "viral_recall_percent",
        "viral_f1_percent",
    ]].round(2).to_string(index=False)
)

print("\nSaved:")
print(metrics_path)
print(predictions_path)
print(confusion_path)
print("\nThreshold experiment complete. Original checkpoint unchanged.")
