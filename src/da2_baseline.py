import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ============================================================
# 1. SETTINGS
# ============================================================

DATASET_DIR = os.path.expanduser(
    "~/Desktop/chest_xray_aiml/chest_xray_images"
)

IMAGE_DIR = os.path.join(
    DATASET_DIR,
    "train_images",
    "train_images"
)

CSV_FILE = os.path.join(
    DATASET_DIR,
    "labels_train.csv"
)

RESULTS_DIR = os.path.join(DATASET_DIR, "DA2_results")
os.makedirs(RESULTS_DIR, exist_ok=True)

IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 8
LEARNING_RATE = 0.001

SEED = 42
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


# ============================================================
# 2. LOAD LABELS
# ============================================================

df = pd.read_csv(CSV_FILE)

print("\nCSV columns:")
print(df.columns.tolist())

print("\nFirst few rows:")
print(df.head())

# Dataset uses file_name and class_id
df["file_path"] = df["file_name"].apply(
    lambda x: os.path.join(IMAGE_DIR, str(x))
)

# Keep only images that actually exist
df = df[df["file_path"].apply(os.path.exists)].reset_index(drop=True)

print("\nTotal usable images:", len(df))

print("\nClass distribution:")
print(df["class_id"].value_counts().sort_index())


# ============================================================
# 3. TRAIN / VALIDATION SPLIT
# ============================================================

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["class_id"]
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print("\nTraining images:", len(train_df))
print("Validation images:", len(val_df))


# ============================================================
# 4. DATASET CLASS
# ============================================================

class ChestXrayDataset(Dataset):

    def __init__(self, dataframe):
        self.dataframe = dataframe

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):

        row = self.dataframe.iloc[index]

        image = Image.open(row["file_path"]).convert("L")

        image = image.resize((IMAGE_SIZE, IMAGE_SIZE))

        image = np.array(image, dtype=np.float32) / 255.0

        # Add channel dimension
        image = torch.tensor(image).unsqueeze(0)

        label = torch.tensor(
            int(row["class_id"]),
            dtype=torch.long
        )

        return image, label


train_dataset = ChestXrayDataset(train_df)
val_dataset = ChestXrayDataset(val_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# 5. SIMPLE CNN BASELINE
# ============================================================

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
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(

            nn.Flatten(),

            nn.Linear(128 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(128, 3)
        )

    def forward(self, x):

        x = self.features(x)

        x = self.classifier(x)

        return x


model = SimpleCNN().to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 6. TRAINING
# ============================================================

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

best_val_accuracy = 0.0

print("\nStarting training...\n")


for epoch in range(EPOCHS):

    # -------------------------
    # Training
    # -------------------------

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_loss = running_loss / len(train_loader)
    train_accuracy = correct / total


    # -------------------------
    # Validation
    # -------------------------

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    val_loss = running_loss / len(val_loader)
    val_accuracy = correct / total


    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)


    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.4f}"
    )


    # Save best model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            os.path.join(
                RESULTS_DIR,
                "baseline_cnn_best.pth"
            )
        )


# ============================================================
# 7. FINAL VALIDATION METRICS
# ============================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

precision = precision_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

recall = recall_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

f1 = f1_score(
    all_labels,
    all_predictions,
    average="weighted",
    zero_division=0
)

print("\n==============================")
print("PRELIMINARY VALIDATION RESULTS")
print("==============================")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")


# Save metrics
metrics = pd.DataFrame({
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ],
    "Value": [
        accuracy,
        precision,
        recall,
        f1
    ]
})

metrics.to_csv(
    os.path.join(
        RESULTS_DIR,
        "baseline_metrics.csv"
    ),
    index=False
)


# ============================================================
# 8. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Normal",
        "Bacterial",
        "Viral"
    ]
)

disp.plot()

plt.title("Baseline CNN Confusion Matrix")
plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "confusion_matrix.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 9. TRAINING CURVES
# ============================================================

epochs = range(1, EPOCHS + 1)

plt.figure()

plt.plot(
    epochs,
    train_accuracies,
    label="Training Accuracy"
)

plt.plot(
    epochs,
    val_accuracies,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training and Validation Accuracy")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "accuracy_curve.png"
    ),
    dpi=300
)

plt.close()


plt.figure()

plt.plot(
    epochs,
    train_losses,
    label="Training Loss"
)

plt.plot(
    epochs,
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()

plt.tight_layout()

plt.savefig(
    os.path.join(
        RESULTS_DIR,
        "loss_curve.png"
    ),
    dpi=300
)

plt.close()


# ============================================================
# 10. SAVE SUMMARY
# ============================================================

summary = f"""
DA-2 BASELINE CNN RESULTS

Dataset:
Chest X-ray images with three classes:
0 = Normal
1 = Bacterial Pneumonia
2 = Viral Pneumonia

Total usable images: {len(df)}
Training images: {len(train_df)}
Validation images: {len(val_df)}

Model:
Simple Convolutional Neural Network

Image size:
{IMAGE_SIZE} x {IMAGE_SIZE}

Epochs:
{EPOCHS}

Batch size:
{BATCH_SIZE}

Learning rate:
{LEARNING_RATE}

Validation Results:
Accuracy  = {accuracy:.4f}
Precision = {precision:.4f}
Recall    = {recall:.4f}
F1 Score  = {f1:.4f}

Best validation accuracy:
{best_val_accuracy:.4f}
"""

with open(
    os.path.join(
        RESULTS_DIR,
        "DA2_summary.txt"
    ),
    "w"
) as f:

    f.write(summary)


print("\n==============================")
print("DONE!")
print("==============================")

print(
    "\nResults saved in:\n",
    RESULTS_DIR
)