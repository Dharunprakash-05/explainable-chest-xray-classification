
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

# -----------------------------
# 1. Paths and configuration
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "chest_xray_images")
if not os.path.exists(DATASET_DIR):
    DATASET_DIR = BASE_DIR

IMAGE_DIR = os.path.join(
    DATASET_DIR, "train_images", "train_images"
)
CSV_PATH = os.path.join(DATASET_DIR, "labels_train.csv")
CHECKPOINT_PATH = os.path.join(
    DATASET_DIR, "DA2_results", "baseline_cnn_best.pth"
)

SEED = 42
BATCH_SIZE = 32
CLASS_NAMES = ["Normal", "Bacterial", "Viral"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

print("Using device:", DEVICE)

# -----------------------------
# 2. Load the same data split
# -----------------------------
df = pd.read_csv(CSV_PATH)

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["class_id"],
)

print("Validation images:", len(val_df))

# -----------------------------
# 3. Image preprocessing
# -----------------------------
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


class ChestXrayDataset(Dataset):
    def __init__(self, dataframe):
        self.dataframe = dataframe.reset_index(drop=True)

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        image_path = os.path.join(IMAGE_DIR, row["file_name"])

        image = Image.open(image_path).convert("RGB")
        image = transform(image)
        label = int(row["class_id"])

        return image, label


val_dataset = ChestXrayDataset(val_df)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

# -----------------------------
# 4. Re-create the original CNN
# -----------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# -----------------------------
# 5. Load the saved best model
# -----------------------------
if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(
        f"Checkpoint not found: {CHECKPOINT_PATH}"
    )

model = SimpleCNN().to(DEVICE)
state_dict = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True,
)
model.load_state_dict(state_dict)
model.eval()

print("Saved best checkpoint loaded successfully.")

# -----------------------------
# 6. Evaluate the model
# -----------------------------
all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

accuracy = accuracy_score(all_labels, all_predictions)

precision, recall, f1, support = (
    precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        zero_division=0,
    )
)

print("\n========== BEST CHECKPOINT RESULTS ==========")
print(f"Accuracy: {accuracy * 100:.2f}%")
print("\nPer-class results:")

for i, name in enumerate(CLASS_NAMES):
    print(
        f"{name:10s} | "
        f"Precision: {precision[i] * 100:6.2f}% | "
        f"Recall: {recall[i] * 100:6.2f}% | "
        f"F1: {f1[i] * 100:6.2f}% | "
        f"Images: {support[i]}"
    )

print("\nConfusion matrix:")
print("Rows = actual class; columns = predicted class")
print(confusion_matrix(all_labels, all_predictions, labels=[0, 1, 2]))

print("\nDetailed classification report:")
print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0,
    )
)
