# placeholder
"""
DeepLabV3 Segmentation Module (Accurate)
----------------------------------------
Uses pretrained DeepLabV3+ for semantic segmentation.

Returns area percentages of selected background classes.

Output Example:
[
    {"label": "road", "percent": 30.5, "mask": <np.ndarray>},
    {"label": "grass", "percent": 40.2, "mask": <np.ndarray>},
    {"label": "sky", "percent": 20.0, "mask": <np.ndarray>},
    {"label": "trees", "percent": 9.3, "mask": <np.ndarray>}
]
"""

from typing import List, Dict
import torch
import numpy as np
from torchvision import models, transforms


class DeepLabV3Segmentation:
    def __init__(self, device: str = "cpu"):
        self.device = device
        # self.model = models.segmentation.deeplabv3_resnet101(pretrained=True).to(device)
        self.model = models.segmentation.deeplabv3_resnet50(pretrained=True).to(device)
        self.model.eval()

        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((520, 520)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Map selected class IDs to human-readable labels
        self.class_map = {
                0: "background",
                1: "aeroplane",
                2: "bicycle",
                3: "bird",
                4: "boat",
                5: "bottle",
                6: "bus",
                7: "car",
                8: "cat",
                9: "chair",
                10: "cow",
                11: "diningtable",
                12: "dog",
                13: "horse",
                14: "motorbike",
                15: "person",
                16: "pottedplant",
                17: "sheep",
                18: "sofa",
                19: "train",
                20: "tvmonitor"
            }

    def segment(self, image: np.ndarray) -> List[Dict]:
        """
        Perform accurate segmentation and return area percentages
        and individual masks per label.

        Args:
            image: Input image as numpy array

        Returns:
            List[Dict[label, percent, mask]]
        """
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)["out"][0]

        prediction = torch.argmax(output, dim=0).cpu().numpy()
        image_area = prediction.size

        output_list = []

        # Iterate over selected classes
        for class_id, label in self.class_map.items():
            if class_id == 0:
                continue  # skip background

            # Mask for this class
            mask_np = (prediction == class_id).astype(np.uint8)

            class_area = mask_np.sum()
            if class_area > 0:
                percent = round((class_area / image_area) * 100, 2)
                # Append each mask along with label and percent
                output_list.append({
                    "label": label,
                    "percent": percent,
                    "mask": mask_np
                })

        return output_list
