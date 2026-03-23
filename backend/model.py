import torch
import torch.nn as nn
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights

class FacialPalsyModel(nn.Module):
    def __init__(self):
        super(FacialPalsyModel, self).__init__()
        # Image stream
        self.efficientnet = efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1)
        self.efficientnet.classifier = nn.Identity()  # Outputs 1792 dimensions
        
        # Landmark stream
        self.landmark_mlp = nn.Sequential(
            nn.Linear(1404, 1024),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3)
        )
        
        # Classification head
        self.classification_head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.GELU(),
            nn.Dropout(p=0.4),
            nn.Linear(512, 7)
        )
        
    def forward(self, images, landmarks):
        # images: [B, 3, 380, 380]
        # landmarks: [B, 1404]
        img_features = self.efficientnet(images)
        lmk_features = self.landmark_mlp(landmarks)
        
        fused = torch.cat((img_features, lmk_features), dim=1)
        logits = self.classification_head(fused)
        
        return logits
