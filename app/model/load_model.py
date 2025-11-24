import torch
import torch.nn as nn

# -------------------------
# 1. DEFINE YOUR MODEL CLASS
# -------------------------
# Replace this with YOUR model:
class BoneModel(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Replace with your trained architecture
        self.model = torch.hub.load("pytorch/vision:v0.10.0", "resnet18", pretrained=False)
        self.model.fc = nn.Linear(512, 2)   # 2 classes: Normal / Abnormal

    def forward(self, x):
        return self.model(x)

# -------------------------
# 2. LOAD MODEL WEIGHTS
# -------------------------
def load_model():
    model = BoneModel()

    state_dict = torch.load(
        "/Users/natesh/Desktop/Capstone/MuraVision/ml_service/models/model.pth",
        map_location=torch.device("cpu")
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model
