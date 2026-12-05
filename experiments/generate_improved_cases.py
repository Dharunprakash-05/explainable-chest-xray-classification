import os
import pandas as pd
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import models, transforms
from sklearn.model_selection import train_test_split

ROOT = os.path.abspath("chest_xray_images")
OUT = os.path.join(ROOT, "experiments", "gradcam_comparison")
IMAGE_DIR = os.path.join(ROOT, "train_images", "train_images")
CSV_PATH = os.path.join(ROOT, "labels_train.csv")

CHECKPOINTS = {
    "original_resnet18": os.path.join(
        ROOT, "DA2_resnet18_results", "resnet18_best.pth"
    ),
    "viral_weighted_resnet18": os.path.join(
        ROOT, "experiments", "viral_weighted", "viral_weighted_best.pth"
    ),
}

if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")

CLASSES = ["Normal", "Bacterial", "Viral"]

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

def load_model(path):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 3)
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")

    for key in ["state_dict", "model_state_dict", "model_state", "best_state"]:
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break

    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]

    if state and all(k.startswith("module.") for k in state):
        state = {k.replace("module.", "", 1): v for k, v in state.items()}

    model.load_state_dict(state)
    return model.to(DEVICE).eval()

class GradCAM:
    def __init__(self, model):
        self.model = model
        self.activation = None
        self.gradient = None
        self.handle = model.layer4[-1].register_forward_hook(self.hook)

    def hook(self, module, inputs, output):
        self.activation = output
        if output.requires_grad:
            output.register_hook(self.save_gradient)

    def save_gradient(self, grad):
        self.gradient = grad

    def make(self, x, target):
        self.model.zero_grad(set_to_none=True)
        self.activation = None
        self.gradient = None

        with torch.enable_grad():
            logits = self.model(x)
            logits[0, target].backward()

        weights = self.gradient.detach().mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activation.detach()).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=(224, 224), mode="bilinear", align_corners=False
        )[0, 0].cpu().numpy()

        if cam.max() > cam.min():
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        return cam

    def close(self):
        self.handle.remove()

def main():
    for path in [CSV_PATH, IMAGE_DIR, *CHECKPOINTS.values()]:
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    df = pd.read_csv(CSV_PATH)
    _, val_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["class_id"]
    )
    val_df = val_df.reset_index(drop=True)

    # Use the existing prediction CSVs to identify cases that changed
    # from an incorrect original prediction to a correct Viral prediction.
    original_csv = os.path.join(
        OUT, "original_resnet18", "validation_predictions.csv"
    )
    weighted_csv = os.path.join(
        OUT, "viral_weighted_resnet18", "validation_predictions.csv"
    )
    original = pd.read_csv(original_csv)
    weighted = pd.read_csv(weighted_csv)

    joined = original.merge(
        weighted, on="file_name", suffixes=("_original", "_weighted")
    )
    improved = joined[
        (joined["true_class_original"] == "Viral")
        & (~joined["correct_original"].astype(bool))
        & (joined["correct_weighted"].astype(bool))
        & (joined["predicted_class_weighted"] == "Viral")
    ].copy()

    print("Corrected Viral cases:", len(improved))
    if len(improved) == 0:
        print("No corrected cases found. Nothing to generate.")
        return

    cases = improved["file_name"].tolist()
    indexed = val_df.set_index("file_name")
    output = os.path.join(OUT, "improved_viral_cases")
    os.makedirs(output, exist_ok=True)

    for model_name, checkpoint in CHECKPOINTS.items():
        print(f"\nProcessing {model_name}...")
        model = load_model(checkpoint)
        cam_generator = GradCAM(model)

        for i, filename in enumerate(cases, start=1):
            row = indexed.loc[filename]
            image_path = os.path.join(IMAGE_DIR, filename)

            with Image.open(image_path) as im:
                image = im.convert("RGB")
                original_img = image.resize((224, 224))
                x = transform(image).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                probabilities = torch.softmax(model(x), dim=1)[0].cpu().numpy()
            prediction = int(np.argmax(probabilities))

            # Explain the model's predicted class for each model.
            cam = cam_generator.make(x, prediction)

            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(original_img, cmap="gray")
            axes[0].set_title("Original X-ray")
            axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
            axes[1].set_title("Grad-CAM")
            axes[2].imshow(original_img)
            axes[2].imshow(cam, cmap="jet", alpha=0.42, vmin=0, vmax=1)
            axes[2].set_title("Overlay")
            for ax in axes:
                ax.axis("off")

            fig.suptitle(
                f"{model_name} | {filename}\n"
                f"True: Viral | Predicted: {CLASSES[prediction]} | "
                f"Confidence: {probabilities[prediction]:.1%}",
                fontsize=10,
            )
            fig.tight_layout()
            model_dir = os.path.join(output, model_name)
            os.makedirs(model_dir, exist_ok=True)
            fig.savefig(
                os.path.join(
                    model_dir,
                    os.path.splitext(filename)[0] + "_gradcam.png"
                ),
                dpi=150, bbox_inches="tight"
            )
            plt.close(fig)

            print(f"  {i}/{len(cases)} saved: {filename}")

        cam_generator.close()
        del model
        if DEVICE.type == "mps":
            torch.mps.empty_cache()
        elif DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    print("\nDONE! Both models' heatmaps are saved in:")
    print(output)

if __name__ == "__main__":
    main()
