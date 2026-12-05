
import torch
import torch.nn as nn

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
        return self.classifier(x)


checkpoint_path = "chest_xray_images/DA2_results/baseline_cnn_best.pth"

model = SimpleCNN()
state_dict = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state_dict)
model.eval()

dummy_image = torch.randn(1, 1, 128, 128)

with torch.no_grad():
    output = model(dummy_image)
    probabilities = torch.softmax(output, dim=1)

print("Checkpoint loaded into SimpleCNN successfully.")
print("Input shape:", tuple(dummy_image.shape))
print("Output shape:", tuple(output.shape))
print("Class probabilities:", probabilities.tolist())
print("Predicted class index:", output.argmax(dim=1).item())
print("CHECKPOINT VERIFICATION PASSED")
