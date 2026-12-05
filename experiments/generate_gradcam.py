import os
import csv
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms
from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))

DATASET_DIR = PROJECT_DIR
IMAGE_DIR = os.path.join(DATASET_DIR, "train_images", "train_images")
CSV_PATH = os.path.join(DATASET_DIR, "labels_train.csv")

BASELINE_CKPT = os.path.join(
    DATASET_DIR, "DA2_resnet18_results", "resnet18_best.pth"
)
WEIGHTED_CKPT = os.path.join(
    DATASET_DIR, "experiments", "viral_weighted", "viral_weighted_best.pth"
)

OUTPUT_DIR = SCRIPT_DIR
CLASS_NAMES = ["Normal", "Bacterial", "Viral"]
SEED = 42
MAX_PER_GROUP = 5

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
print("Dataset:", DATASET_DIR)
print("Output:", OUTPUT_DIR)

for path in [CSV_PATH, IMAGE_DIR, BASELINE_CKPT, WEIGHTED_CKPT]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required path not found: {path}")

# Match validation preprocessing used during training.
val_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# --------------------------------------------------
# 2. Re-create the exact validation split
# --------------------------------------------------
df = pd.read_csv(CSV_PATH)

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=SEED,
    stratify=df["class_id"],
)

val_df = val_df.reset_index(drop=True)
print("Validation images:", len(val_df))

# --------------------------------------------------
# 3. Load saved ResNet18 checkpoint
# --------------------------------------------------
def load_model(checkpoint_path):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)

    # These are local project checkpoints created by our scripts.
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

    # Support a plain state_dict or a checkpoint dictionary.
    if isinstance(checkpoint, dict):
        for key in ["state_dict", "model_state_dict", "model_state", "best_state"]:
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break

    # Also support a checkpoint saved as {"model": state_dict}.
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        if isinstance(checkpoint["model"], dict):
            checkpoint = checkpoint["model"]

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unexpected checkpoint format: {checkpoint_path}")

    # Handle checkpoints saved from DataParallel, if applicable.
    if checkpoint and all(k.startswith("module.") for k in checkpoint):
        checkpoint = {k.replace("module.", "", 1): v
                      for k, v in checkpoint.items()}

    model.load_state_dict(checkpoint)
    model = model.to(DEVICE)
    model.eval()
    return model

# --------------------------------------------------
# 4. Grad-CAM for the final convolutional block
# --------------------------------------------------
class GradCAM:
    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handle = model.layer4[-1].register_forward_hook(
            self._forward_hook
        )

    def _forward_hook(self, module, inputs, output):
        self.activations = output
        # Grad-CAM hooks are needed only when gradients are enabled.
        if output.requires_grad:
            output.register_hook(self._save_gradient)

    def _save_gradient(self, gradient):
        self.gradients = gradient

    def generate(self, input_tensor, target_class):
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        logits = self.model(input_tensor)
        score = logits[0, target_class]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM activations or gradients missing.")

        activations = self.activations.detach()
        gradients = self.gradients.detach()

        # Average gradients over the spatial dimensions.
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = torch.nn.functional.interpolate(
            cam,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        cam = cam[0, 0].cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        else:
            cam = np.zeros_like(cam)

        probabilities = torch.softmax(logits.detach(), dim=1)[0]
        return cam, probabilities.cpu().numpy()

    def close(self):
        self.handle.remove()

# --------------------------------------------------
# 5. Predict validation images and record all results
# --------------------------------------------------
def unnormalize(tensor):
    mean = np.array([0.485, 0.456, 0.406]).reshape(1, 1, 3)
    std = np.array([0.229, 0.224, 0.225]).reshape(1, 1, 3)
    arr = tensor.detach().cpu().permute(1, 2, 0).numpy()
    arr = arr * std + mean
    return np.clip(arr, 0, 1)

def process_model(model_name, checkpoint_path):
    print(f"\nLoading {model_name}...")
    model = load_model(checkpoint_path)
    cam_generator = GradCAM(model)

    model_dir = os.path.join(OUTPUT_DIR, model_name)
    correct_dir = os.path.join(model_dir, "viral_correct")
    wrong_dir = os.path.join(model_dir, "viral_misclassified")
    os.makedirs(correct_dir, exist_ok=True)
    os.makedirs(wrong_dir, exist_ok=True)

    records = []
    viral_candidates = []

    for index, row in val_df.iterrows():
        filename = str(row["file_name"])
        true_label = int(row["class_id"])
        image_path = os.path.join(IMAGE_DIR, filename)

        with Image.open(image_path) as im:
            original = im.convert("RGB")
            display_image = original.resize((224, 224))
            input_tensor = val_transform(original).unsqueeze(0).to(DEVICE)

        # Predict without gradient tracking first.
        with torch.no_grad():
            logits = model(input_tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        predicted_label = int(np.argmax(probs))
        confidence = float(probs[predicted_label])

        records.append({
            "file_name": filename,
            "true_class": CLASS_NAMES[true_label],
            "predicted_class": CLASS_NAMES[predicted_label],
            "correct": predicted_label == true_label,
            "predicted_class_confidence": round(confidence, 6),
            "normal_probability": round(float(probs[0]), 6),
            "bacterial_probability": round(float(probs[1]), 6),
            "viral_probability": round(float(probs[2]), 6),
        })

        # Focus the visual comparison on actual Viral images.
        if true_label == 2:
            viral_candidates.append({
                "index": index,
                "filename": filename,
                "input_tensor": input_tensor.detach(),
                "display_image": np.asarray(display_image),
                "true_label": true_label,
                "predicted_label": predicted_label,
                "confidence": confidence,
                "probs": probs,
            })

        if (index + 1) % 100 == 0:
            print(f"  Processed {index + 1}/{len(val_df)} images")

    # Save full validation predictions for this model.
    metrics_path = os.path.join(model_dir, "validation_predictions.csv")
    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)

    # Select up to five correct and five misclassified actual Viral cases.
    correct_cases = [x for x in viral_candidates
                     if x["predicted_label"] == 2]
    wrong_cases = [x for x in viral_candidates
                   if x["predicted_label"] != 2]

    # Prioritize confident examples within each group.
    correct_cases.sort(key=lambda x: x["probs"][2], reverse=True)
    wrong_cases.sort(key=lambda x: x["probs"][x["predicted_label"]],
                     reverse=True)

    selected = [
        (x, correct_dir, "Correctly classified Viral")
        for x in correct_cases[:MAX_PER_GROUP]
    ] + [
        (x, wrong_dir, "Misclassified Viral")
        for x in wrong_cases[:MAX_PER_GROUP]
    ]

    if not selected:
        print("  No actual Viral cases found for visualization.")

    for case, save_dir, category in selected:
        # Explain the model's predicted class, including errors.
        cam, probs = cam_generator.generate(
            case["input_tensor"], case["predicted_label"]
        )

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        axes[0].imshow(case["display_image"], cmap="gray")
        axes[0].set_title("Original X-ray")

        axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title("Grad-CAM heatmap")

        axes[2].imshow(case["display_image"])
        axes[2].imshow(cam, cmap="jet", alpha=0.42, vmin=0, vmax=1)
        axes[2].set_title("Heatmap overlay")

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{model_name} | {category}\n"
            f"File: {case['filename']} | "
            f"True: Viral | Predicted: "
            f"{CLASS_NAMES[case['predicted_label']]} | "
            f"Confidence: {case['confidence']:.1%}",
            fontsize=10,
        )
        fig.tight_layout()
        safe_name = os.path.splitext(
            os.path.basename(case["filename"])
        )[0]
        out_path = os.path.join(
            save_dir, f"{safe_name}_gradcam.png"
        )
        fig.savefig(out_path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        print(f"  Saved: {out_path}")

    cam_generator.close()
    del model
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    elif DEVICE.type == "cuda":
        torch.cuda.empty_cache()

    correct_count = sum(
        r["correct"] for r in records if r["true_class"] == "Viral"
    )
    viral_total = sum(r["true_class"] == "Viral" for r in records)
    print(
        f"{model_name}: Viral recall = "
        f"{correct_count}/{viral_total} = "
        f"{correct_count / max(viral_total, 1):.2%}"
    )
    print(f"Predictions saved: {metrics_path}")

# --------------------------------------------------
# 6. Run both saved models
# --------------------------------------------------
process_model("original_resnet18", BASELINE_CKPT)
process_model("viral_weighted_resnet18", WEIGHTED_CKPT)

print("\nGRAD-CAM COMPARISON COMPLETE")
print("Results folder:", OUTPUT_DIR)
