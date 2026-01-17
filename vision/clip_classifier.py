"""
CLIP Scene Classifier (Production)
----------------------------------
Performs zero-shot scene classification using OpenCLIP.

Can detect contextual backgrounds like:
- park
- road
- market
- crowded area
- night/day

Output Example:
[
    {"label": "park", "score": 0.92},
    {"label": "road", "score": 0.05},
    {"label": "market", "score": 0.03}
]
"""

import torch
import numpy as np
from typing import List, Dict, Optional
from PIL import Image
import open_clip as clip


class CLIPSceneClassifier:
    def __init__(self,
                 device: str = "cpu",
                 model_name: str = "ViT-B-32",
                 pretrained_weights: str = "laion2b_s34b_b79k",
                 candidate_labels: Optional[List[str]] = None):
        """
        Initialize CLIP zero-shot scene classifier.

        Args:
            device: "cpu" or "cuda"
            model_name: CLIP model name (ViT-B-32, RN50, etc.)
            pretrained_weights: which pretrained weights to use from OpenCLIP
            candidate_labels: Optional list of labels for zero-shot classification
        """
        self.device = device
        # Correct way to load model + preprocess in open-clip-torch
        self.model, _, self.preprocess = clip.create_model_and_transforms(
            model_name, pretrained=pretrained_weights
        )
        self.model = self.model.to(device)
        self.model.eval()  # eval mode for inference

        # Default scene/background labels if none provided
        if candidate_labels is None:
            self.candidate_labels = ["park", "road", "market", "crowded area", "night", "day"]
        else:
            self.candidate_labels = candidate_labels

        # Tokenizer for text
        self.tokenizer = clip.get_tokenizer(model_name)

    def classify(self, image: np.ndarray,
                 candidate_labels: Optional[List[str]] = None,
                 top_k: int = 3) -> List[Dict]:
        """
        Zero-shot classification using candidate labels.

        Args:
            image: Input image as numpy array
            candidate_labels: Optional list of labels to score; if None, uses constructor list
            top_k: Number of top labels to return

        Returns:
            List of dicts with 'label' and 'score'
        """
        if candidate_labels is None:
            candidate_labels = self.candidate_labels

        img = Image.fromarray(image)
        image_tensor = self.preprocess(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            text_tokens = self.tokenizer(candidate_labels).to(self.device)
            image_features = self.model.encode_image(image_tensor)
            text_features = self.model.encode_text(text_tokens)

            # Normalize features for cosine similarity
            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)

            # Compute similarity between image and text
            similarity = (image_features @ text_features.T).squeeze(0).cpu().numpy()
            similarity = similarity / similarity.sum()  # normalize to sum=1

        # Select top-k labels
        top_idx = similarity.argsort()[-top_k:][::-1]

        output = []
        for idx in top_idx:
            label = candidate_labels[idx]
            score = round(float(similarity[idx]), 2)
            output.append({"label": label, "score": score})

        return output
