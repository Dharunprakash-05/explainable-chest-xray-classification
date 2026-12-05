

import os
import random
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from torchvision.models import ResNet18_Weights
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)

# =========================================
# 1. Configuration
# =========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", "..")
)

DATASET_DIR = PROJECT_DIR
IMAGE_DIR = os.path.join(DATASET_DIR, "train_images", "train_images")
CSV_PATH = os.path.join(DATASET_DIR, "labels_train.csv")

OUTPUT_DIR = SCRIPT_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 16
HEAD_EPOCHS = 5
FINETUNE_EPOCHS = 8
VIRAL_WEIGHT_MULTIPLIER = 1.5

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
print("Viral weight multiplier:", VIRAL_WEIGHT_MULTIPLIER)

# =========================================
# 2. Load split
# =========================================
df = pd.read_csv(CSV_PATH)

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["class_id"],
)

print("Training images:", len(train_df))
print("Validation images:", len(val_df))

# =========================================
# 3. Image preprocessing
# =========================================
train_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.RandomRotation(degrees=5),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.03, 0.03),
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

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

generator = torch.Generator().manual_seed(SEED)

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

# =========================================
# 4. Load pretrained ResNet18
# =========================================
print("\nLoading pretrained ResNet18 weights...")

try:
    model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
except Exception as exc:
    raise RuntimeError(
        "Could not load pretrained weights. Check internet access "
        "and try again. No random-weight fallback was used."
    ) from exc

for parameter in model.parameters():
    parameter.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 3)
model = model.to(DEVICE)

# =========================================
# 5. Class weights
# =========================================
class_counts = (
    train_df["class_id"]
    .value_counts()
    .reindex([0, 1, 2], fill_value=0)
    .to_numpy()
)

class_weights = np.sqrt(
    len(train_df) / (3.0 * class_counts)
)

# Increase only the Viral class weight.
class_weights[2] *= VIRAL_WEIGHT_MULTIPLIER

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE,
)

print("Class counts:", class_counts.tolist())
print("Experiment class weights:",
      class_weights.detach().cpu().numpy().round(3).tolist())

criterion = nn.CrossEntropyLoss(weight=class_weights)

# =========================================
# 6. Evaluation helper
# =========================================
def evaluate(model):
    model.eval()
    all_predictions = []
    all_labels = []
    loss_sum = 0.0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss_sum += loss.item() * labels.size(0)
            total += labels.size(0)

            all_predictions.extend(
                outputs.argmax(1).cpu().numpy()
            )
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_predictions)

    _, _, class_f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        zero_division=0,
    )

    return loss_sum / total, accuracy, float(np.mean(class_f1))


# =========================================
# 7. Training loop and checkpoint selection
# =========================================
best_macro_f1 = -1.0
best_epoch = 0
best_state = None
history = []
epoch_number = 0


def train_phase(phase, epochs, optimizer):
    global best_macro_f1, best_epoch, best_state, epoch_number

    for _ in range(epochs):
        epoch_number += 1
        model.train()

        if phase == "classifier":
            model.eval()
            model.fc.train()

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

            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total
        val_loss, val_accuracy, val_macro_f1 = evaluate(model)

        history.append({
            "epoch": epoch_number,
            "phase": phase,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_macro_f1,
        })

        print(
            f"Phase: {phase} | Epoch {epoch_number} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Val Macro F1: {val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch_number
            best_state = copy.deepcopy(model.state_dict())

            torch.save(
                best_state,
                os.path.join(OUTPUT_DIR, "viral_weighted_best.pth"),
            )
            print("  Best experiment checkpoint saved.")


print("\nPhase 1: Training classifier only")
optimizer_head = torch.optim.Adam(model.fc.parameters(), lr=0.001)
train_phase("classifier", HEAD_EPOCHS, optimizer_head)

print("\nPhase 2: Fine-tuning layer4 and classifier")
for parameter in model.parameters():
    parameter.requires_grad = False
for parameter in model.layer4.parameters():
    parameter.requires_grad = True
for parameter in model.fc.parameters():
    parameter.requires_grad = True

optimizer_finetune = torch.optim.Adam([
    {"params": model.layer4.parameters(), "lr": 0.0001},
    {"params": model.fc.parameters(), "lr": 0.0005},
])
train_phase("finetune", FINETUNE_EPOCHS, optimizer_finetune)

# =========================================
# 8. Evaluate selected checkpoint
# =========================================
if best_state is None:
    raise RuntimeError("No valid checkpoint was saved.")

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

precision, recall, f1, support = precision_recall_fscore_support(
    all_labels,
    all_predictions,
    labels=[0, 1, 2],
    zero_division=0,
)

cm = confusion_matrix(all_labels, all_predictions, labels=[0, 1, 2])

print("\nBest epoch:", best_epoch)
print(f"Validation accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1: {np.mean(f1) * 100:.2f}%")
print(classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    zero_division=0,
))
print("Confusion matrix:\n", cm)

pd.DataFrame({
    "Class": CLASS_NAMES,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Support": support,
}).to_csv(os.path.join(OUTPUT_DIR, "metrics.csv"), index=False)

pd.DataFrame(history).to_csv(
    os.path.join(OUTPUT_DIR, "training_history.csv"), index=False
)

with open(os.path.join(OUTPUT_DIR, "summary.txt"), "w") as file:
    file.write("Viral-weighted ResNet18 experiment\n")
    file.write(f"Viral weight multiplier: {VIRAL_WEIGHT_MULTIPLIER}\n")
    file.write(f"Best epoch by validation macro F1: {best_epoch}\n")
    file.write(f"Validation accuracy: {accuracy:.6f}\n")
    file.write(f"Macro F1: {np.mean(f1):.6f}\n\n")
    file.write(classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0,
    ))
    file.write("\nConfusion matrix:\n")
    file.write(np.array2string(cm))

with open(os.path.join(OUTPUT_DIR, "confusion_matrix.txt"), "w") as file:
    file.write("Rows = actual; columns = predicted\n")
    file.write("Class order: Normal, Bacterial, Viral\n")
    file.write(np.array2string(cm))

print("\nExperiment saved in:", OUTPUT_DIR)
print("Viral-weighted training complete.")

