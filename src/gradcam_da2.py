import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split


# ============================================================
# 1. PATHS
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

RESULTS_DIR = os.path.join(
    DATASET_DIR,
    "DA2_results"
)

MODEL_FILE = os.path.join(
    RESULTS_DIR,
    "baseline_cnn_best.pth"
)

IMAGE_SIZE = 128

CLASS_NAMES = [
    "Normal",
    "Bacterial",
    "Viral"
]

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# ============================================================
# 2. LOAD MODEL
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


# Use CPU for Grad-CAM for maximum compatibility
DEVICE = torch.device("cpu")

model = SimpleCNN().to(DEVICE)

model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=DEVICE
    )
)

model.eval()

print("Trained CNN loaded successfully.")


# ============================================================
# 3. LOAD DATA AND RECREATE VALIDATION SPLIT
# ============================================================

df = pd.read_csv(CSV_FILE)

df["file_path"] = df["file_name"].apply(
    lambda x: os.path.join(
        IMAGE_DIR,
        str(x)
    )
)

df = df[
    df["file_path"].apply(os.path.exists)
].reset_index(drop=True)

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["class_id"]
)

val_df = val_df.reset_index(drop=True)

print(
    "Validation images available:",
    len(val_df)
)


# ============================================================
# 4. GRAD-CAM FUNCTION
# ============================================================

def generate_gradcam(model, image_tensor, target_class):

    activations = []
    gradients = []

    target_layer = model.features[8]

    def forward_hook(module, input, output):

        activations.append(output)
        output.retain_grad()

    hook = target_layer.register_forward_hook(
        forward_hook
    )

    model.zero_grad()

    output = model(image_tensor)

    score = output[0, target_class]

    score.backward()

    activation = activations[0].detach()
    gradient = activations[0].grad.detach()

    hook.remove()

    weights = gradient.mean(
        dim=(2, 3),
        keepdim=True
    )

    cam = (weights * activation).sum(
        dim=1,
        keepdim=True
    )

    cam = torch.relu(cam)

    cam = torch.nn.functional.interpolate(
        cam,
        size=(IMAGE_SIZE, IMAGE_SIZE),
        mode="bilinear",
        align_corners=False
    )

    cam = cam.squeeze().cpu().numpy()

    cam -= cam.min()

    if cam.max() > 0:
        cam /= cam.max()

    return cam, output


# ============================================================
# 5. FIND ONE CORRECTLY CLASSIFIED IMAGE PER CLASS
# ============================================================

selected = {}

for index in range(len(val_df)):

    row = val_df.iloc[index]

    image = Image.open(
        row["file_path"]
    ).convert("L")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    image_tensor = torch.tensor(
        image_array
    ).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():

        output = model(image_tensor)

        predicted_class = output.argmax(
            dim=1
        ).item()

    actual_class = int(row["class_id"])

    if (
        predicted_class == actual_class
        and actual_class not in selected
    ):

        selected[actual_class] = row

    if len(selected) == 3:
        break


# ============================================================
# 6. GENERATE GRAD-CAM IMAGES
# ============================================================

for class_id, row in selected.items():

    image = Image.open(
        row["file_path"]
    ).convert("L")

    image = image.resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )

    image_array = np.array(
        image,
        dtype=np.float32
    ) / 255.0

    image_tensor = torch.tensor(
        image_array
    ).unsqueeze(0).unsqueeze(0)

    # Get prediction
    with torch.no_grad():

        output = model(image_tensor)

        predicted_class = output.argmax(
            dim=1
        ).item()

        probabilities = torch.softmax(
            output,
            dim=1
        )

        confidence = probabilities[
            0,
            predicted_class
        ].item()

    # Generate heatmap
    heatmap, _ = generate_gradcam(
        model,
        image_tensor,
        predicted_class
    )

    # Plot
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)

    plt.imshow(
        image_array,
        cmap="gray"
    )

    plt.title(
        f"Original X-ray\n"
        f"Actual: {CLASS_NAMES[class_id]}"
    )

    plt.axis("off")

    plt.subplot(1, 2, 2)

    plt.imshow(
        image_array,
        cmap="gray"
    )

    plt.imshow(
        heatmap,
        cmap="jet",
        alpha=0.45
    )

    plt.title(
        f"Grad-CAM\n"
        f"Predicted: {CLASS_NAMES[predicted_class]}\n"
        f"Confidence: {confidence:.2%}"
    )

    plt.axis("off")

    plt.tight_layout()

    output_file = os.path.join(
        RESULTS_DIR,
        f"gradcam_{CLASS_NAMES[class_id].lower()}.png"
    )

    plt.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Saved: {output_file}"
    )


# ============================================================
# 7. FINISHED
# ============================================================

print("\n==============================")
print("GRAD-CAM COMPLETE")
print("==============================")

print(
    "Grad-CAM images saved in:"
)

print(RESULTS_DIR)