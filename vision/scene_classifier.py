"""
Places365 Scene Classifier (Production)
---------------------------------------
Classifies an image into one of 365 scene categories using
pretrained ResNet18 trained on Places365.

Output Example:
[
    {"label": "park", "score": 0.87},
    {"label": "market", "score": 0.10},
    {"label": "street", "score": 0.03}
]
"""

import torch
import torch.nn.functional as F
from torchvision import models, transforms
from typing import List, Dict
import numpy as np
from PIL import Image
import os

class SceneClassifier:
    def __init__(self, 
                 model_path: str = "resnet18_places365.pth.tar",
                 labels_file: str = "categories_places365.txt",
                 device: str = "cpu"):
        """
        Initialize SceneClassifier with Places365 weights and labels.

        Args:
            model_path: Path to Places365 pretrained ResNet18 weights
            labels_file: Path to Places365 labels file (categories_places365.txt)
            device: "cpu" or "cuda"
        """
        self.device = device

        # Initialize ResNet18 for 365 classes
        self.model = models.resnet18(num_classes=365)

        # Load official Places365 weights
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Please download the Places365 weights to {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        state_dict = {k.replace('module.', ''): v for k, v in checkpoint['state_dict'].items()}
        self.model.load_state_dict(state_dict)
        self.model.eval().to(device)

        # Transform pipeline
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Load 365 scene labels
        if not os.path.exists(labels_file):
            raise FileNotFoundError(f"Please download Places365 category file to {labels_file}")
        with open(labels_file) as f:
            self.labels = [line.strip().split(' ')[0][3:] for line in f.readlines()]  # clean labels

    def classify(self, image: np.ndarray, top_k: int = 3) -> List[Dict]:
        """
        Classify image into top_k scene labels.

        Args:
            image: Input image as numpy array
            top_k: Number of top labels to return

        Returns:
            List of dictionaries with 'label' and 'score'
        """
        img = Image.fromarray(image)
        x = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

        top_idx = probs.argsort()[-top_k:][::-1]

        output = []
        for idx in top_idx:
            label = self.labels[idx]
            score = round(float(probs[idx]), 2)
            output.append({"label": label, "score": score})

        return output
