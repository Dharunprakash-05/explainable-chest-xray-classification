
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
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "chest_xray_aiml")
if not os.path.exists(os.path.join(DATASET_DIR, "labels_train.csv")):
    DATASET_DIR = BASE_DIR

IMAGE_DIR = os.path.join(DATASET_DIR, "train_images", "train_images")
CSV_PATH = os.path.join(DATASET_DIR, "labels_train.csv")

OUTPUT_DIR = os.path.join(DATASET_DIR, "DA2_resnet18_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 16
HEAD_EPOCHS = 5
FINETUNE_EPOCHS = 8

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
print("Results folder:", OUTPUT_DIR)

# =========================================
# 2. Load train/validation split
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
print("The first run may download the weights.")

try:
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
except Exception as exc:
    raise RuntimeError(
        "Could not load pretrained ResNet18 weights. "
        "Check your internet connection and run this script again. "
        "No random-weight fallback was used."
    ) from exc

# Freeze the pretrained backbone
for parameter in model.parameters():
    parameter.requires_grad = False

# Replace original 1000-class classifier with 3 classes
model.fc = nn.Linear(model.fc.in_features, 3)
model = model.to(DEVICE)

print("ResNet18 loaded successfully.")

# =========================================
# 5. Moderate class weighting
# =========================================
class_counts = (
    train_df["class_id"]
    .value_counts()
    .reindex([0, 1, 2], fill_value=0)
    .to_numpy()
)

# Square-root weighting is less aggressive than
# full inverse-frequency weighting.
class_weights = np.sqrt(
    len(train_df) / (3.0 * class_counts)
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE,
)

print("Class counts:", class_counts.tolist())
print(
    "Class weights:",
    class_weights.cpu().numpy().round(3).tolist(),
)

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

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    _, _, class_f1, _ = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        zero_division=0,
    )

    macro_f1 = float(np.mean(class_f1))

    return loss_sum / total, accuracy, macro_f1


# =========================================
# 7. Training helper
# =========================================
best_macro_f1 = -1.0
best_epoch = 0
best_state = None
history = []
epoch_number = 0


def train_phase(phase, epochs, optimizer):
    global best_macro_f1, best_epoch
    global best_state, epoch_number

    for local_epoch in range(epochs):
        epoch_number += 1
        model.train()

        # During classifier-only training, keep the
        # backbone in evaluation mode.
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

            with torch.set_grad_enabled(True):
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * labels.size(0)
            correct += (
                outputs.argmax(1) == labels
            ).sum().item()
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
            f"Phase: {phase} | "
            f"Epoch {epoch_number} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"Val Macro F1: {val_macro_f1:.4f}"
        )

        # Save the best model based on validation macro F1.
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_epoch = epoch_number
            best_state = copy.deepcopy(model.state_dict())

            torch.save(
                best_state,
                os.path.join(
                    OUTPUT_DIR, "resnet18_best.pth"
                ),
            )

            print("  Best checkpoint saved.")


# =========================================
# 8. Phase 1: Train classifier only
# =========================================
print("\nPhase 1: Training classifier only")

optimizer_head = torch.optim.Adam(
    model.fc.parameters(),
    lr=0.001,
)

train_phase(
    phase="classifier",
    epochs=HEAD_EPOCHS,
    optimizer=optimizer_head,
)

# =========================================
# 9. Phase 2: Fine-tune layer4 and classifier
# =========================================
print("\nPhase 2: Fine-tuning layer4 and classifier")

for parameter in model.parameters():
    parameter.requires_grad = False

for parameter in model.layer4.parameters():
    parameter.requires_grad = True

for parameter in model.fc.parameters():
    parameter.requires_grad = True

optimizer_finetune = torch.optim.Adam(
    [
        {"params": model.layer4.parameters(), "lr": 0.0001},
        {"params": model.fc.parameters(), "lr": 0.0005},
    ]
)

train_phase(
    phase="finetune",
    epochs=FINETUNE_EPOCHS,
    optimizer=optimizer_finetune,
)

# =========================================
# 10. Restore and evaluate best checkpoint
# =========================================
if best_state is None:
    raise RuntimeError("No valid model checkpoint was saved.")

model.load_state_dict(best_state)
model.eval()

all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in val_loader:
        images = images.to(DEVICE)
        outputs = model(images)

        all_predictions.extend(
            outputs.argmax(1).cpu().numpy()
        )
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

cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1, 2],
)

print("\nBest epoch:", best_epoch)
print(f"Validation accuracy: {accuracy * 100:.2f}%")
print(f"Macro F1: {np.mean(f1) * 100:.2f}%")

print("\nClassification report:")
print(classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1, 2],
    target_names=CLASS_NAMES,
    zero_division=0,
))

print("Confusion matrix:")
print(cm)

# =========================================
# 11. Save metrics and training history
# =========================================
pd.DataFrame({
    "Class": CLASS_NAMES,
    "Precision": precision,
    "Recall": recall,
    "F1": f1,
    "Support": support,
}).to_csv(
    os.path.join(OUTPUT_DIR, "resnet18_metrics.csv"),
    index=False,
)

pd.DataFrame(history).to_csv(
    os.path.join(OUTPUT_DIR, "training_history.csv"),
    index=False,
)

with open(
    os.path.join(OUTPUT_DIR, "summary.txt"), "w"
) as file:
    file.write("ResNet18 transfer learning results\n")
    file.write(
        f"Best epoch by validation macro F1: {best_epoch}\n"
    )
    file.write(
        f"Validation accuracy: {accuracy:.6f}\n"
    )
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

history_df = pd.DataFrame(history)

# =========================================
# 12. Accuracy curve
# =========================================
plt.figure()
plt.plot(
    history_df["epoch"],
    history_df["train_accuracy"],
    label="Train accuracy",
)
plt.plot(
    history_df["epoch"],
    history_df["val_accuracy"],
    label="Validation accuracy",
)
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("ResNet18 Accuracy")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_curve.png"),
    dpi=150,
)
plt.close()

# =========================================
# 13. Loss curve
# =========================================
plt.figure()
plt.plot(
    history_df["epoch"],
    history_df["train_loss"],
    label="Train loss",
)
plt.plot(
    history_df["epoch"],
    history_df["val_loss"],
    label="Validation loss",
)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("ResNet18 Loss")
plt.legend()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "loss_curve.png"),
    dpi=150,
)
plt.close()

# =========================================
# 14. Confusion matrix plot
# =========================================
plt.figure()
plt.imshow(cm)
plt.title("ResNet18 Confusion Matrix")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.xticks(range(3), CLASS_NAMES, rotation=20)
plt.yticks(range(3), CLASS_NAMES)

for row in range(3):
    for col in range(3):
        plt.text(
            col, row, str(cm[row, col]),
            ha="center", va="center",
        )

plt.colorbar()
plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "confusion_matrix.png"),
    dpi=150,
)
plt.close()

print("\nResults saved in:", OUTPUT_DIR)
print("ResNet18 training complete.")
