
import os
import random
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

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

# ==========================================
# 1. Configuration
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "chest_xray_aiml")
if not os.path.exists(os.path.join(DATASET_DIR, "labels_train.csv")):
    DATASET_DIR = BASE_DIR

IMAGE_DIR = os.path.join(DATASET_DIR, "train_images", "train_images")
CSV_PATH = os.path.join(DATASET_DIR, "labels_train.csv")

OUTPUT_DIR = os.path.join(DATASET_DIR, "DA2_improved_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 32
EPOCHS = 12
LEARNING_RATE = 0.0005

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

print("Device:", DEVICE)
print("Output folder:", OUTPUT_DIR)

# ==========================================
# 2. Load the same stratified data split
# ==========================================
df = pd.read_csv(CSV_PATH)

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["class_id"],
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))

# ==========================================
# 3. Data transformations
# ==========================================
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.RandomRotation(degrees=5),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.03, 0.03),
    ),
    transforms.ToTensor(),
])

val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])


class ChestXrayDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, index):
        row = self.dataframe.iloc[index]
        path = os.path.join(IMAGE_DIR, row["file_name"])

        with Image.open(path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, int(row["class_id"])


train_dataset = ChestXrayDataset(train_df, train_transform)
val_dataset = ChestXrayDataset(val_df, val_transform)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator,
    num_workers=0,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

# ==========================================
# 4. CNN architecture
# ==========================================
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
        return self.classifier(self.features(x))


model = SimpleCNN().to(DEVICE)

# ==========================================
# 5. Class-weighted loss
# ==========================================
class_counts = (
    train_df["class_id"]
    .value_counts()
    .reindex([0, 1, 2], fill_value=0)
    .to_numpy()
)

if np.any(class_counts == 0):
    raise ValueError("At least one class is missing from the training data.")

class_weights = len(train_df) / (3.0 * class_counts)
class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE,
)

print("Training class counts:", class_counts.tolist())
print("Class weights:", class_weights.cpu().numpy().round(3).tolist())

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

# ==========================================
# 6. Training and validation
# ==========================================
best_val_accuracy = 0.0
best_epoch = 0
best_state = None

history = {
    "train_loss": [],
    "val_loss": [],
    "train_accuracy": [],
    "val_accuracy": [],
}

for epoch in range(EPOCHS):
    model.train()
    train_loss_sum = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * labels.size(0)
        train_correct += (outputs.argmax(1) == labels).sum().item()
        train_total += labels.size(0)

    train_loss = train_loss_sum / train_total
    train_accuracy = train_correct / train_total

    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss_sum += loss.item() * labels.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss_sum / val_total
    val_accuracy = val_correct / val_total

    history["train_loss"].append(train_loss)
    history["val_loss"].append(val_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_accuracy"].append(val_accuracy)

    print(
        f"Epoch {epoch + 1:02d}/{EPOCHS} | "
        f"Train loss: {train_loss:.4f} | "
        f"Train acc: {train_accuracy * 100:.2f}% | "
        f"Val loss: {val_loss:.4f} | "
        f"Val acc: {val_accuracy * 100:.2f}%"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1
        best_state = copy.deepcopy(model.state_dict())

        torch.save(
            best_state,
            os.path.join(OUTPUT_DIR, "improved_cnn_best.pth"),
        )

# ==========================================
# 7. Restore and evaluate best checkpoint
# ==========================================
if best_state is None:
    raise RuntimeError("Training did not produce a checkpoint.")

model.load_state_dict(best_state)
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        outputs = model(images.to(DEVICE))
        all_predictions.extend(outputs.argmax(1).cpu().numpy())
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

print("\n========== IMPROVED MODEL RESULTS ==========")
print("Best epoch:", best_epoch)
print(f"Best validation accuracy: {accuracy * 100:.2f}%")

for i, name in enumerate(CLASS_NAMES):
    print(
        f"{name:10s} | "
        f"Precision: {precision[i] * 100:6.2f}% | "
        f"Recall: {recall[i] * 100:6.2f}% | "
        f"F1: {f1[i] * 100:6.2f}% | "
        f"Images: {support[i]}"
    )

cm = confusion_matrix(all_labels, all_predictions, labels=[0, 1, 2])
print("\nConfusion matrix (actual rows, predicted columns):")
print(cm)

print("\nDetailed report:")
print(classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    zero_division=0,
))

# ==========================================
# 8. Save metrics and plots
# ==========================================
metrics_df = pd.DataFrame({
    "Class": CLASS_NAMES,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Support": support,
})

metrics_df.to_csv(
    os.path.join(OUTPUT_DIR, "improved_metrics.csv"),
    index=False,
)

with open(os.path.join(OUTPUT_DIR, "summary.txt"), "w") as file:
    file.write("Improved CNN evaluation\n")
    file.write(f"Best epoch: {best_epoch}\n")
    file.write(f"Validation accuracy: {accuracy:.6f}\n\n")
    file.write(metrics_df.to_string(index=False))
    file.write("\n\nConfusion matrix:\n")
    file.write(np.array2string(cm))

plt.figure()
plt.plot(history["train_accuracy"], label="Train accuracy")
plt.plot(history["val_accuracy"], label="Validation accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Improved CNN Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"), dpi=150)
plt.close()

plt.figure()
plt.plot(history["train_loss"], label="Train loss")
plt.plot(history["val_loss"], label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Improved CNN Loss")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=150)
plt.close()

plt.figure()
plt.imshow(cm)
plt.title("Improved CNN Confusion Matrix")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.xticks(range(3), CLASS_NAMES, rotation=20)
plt.yticks(range(3), CLASS_NAMES)
for row in range(3):
    for col in range(3):
        plt.text(col, row, str(cm[row, col]), ha="center", va="center")
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

print("\nSaved model, metrics, and plots to:", OUTPUT_DIR)
print("Training complete.")
