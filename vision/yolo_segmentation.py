"""
YOLOv8 Segmentation Module (Fast)
--------------------------------
Uses pretrained YOLOv8 segmentation model for fast scene background estimation.

Returns area percentages of different background labels
AND a combined segmentation mask.

Output Example:
{
    "areas": [
        {"label": "grass", "percent": 42.3},
        {"label": "road", "percent": 28.1}
    ],
    "mask": <np.ndarray>
}
"""

from ultralytics import YOLO
from typing import List, Dict
import numpy as np
import cv2


class YOLOv8Segmentation:
    def __init__(self, model_path: str, device: str = "cpu"):
        """
        Initialize YOLOv8 segmentation model.
        """
        self.model = YOLO(model_path)
        self.device = device

    def segment(self, image: np.ndarray) -> List[Dict]:
        """
        Perform segmentation and return area percentages of labels
        plus individual masks appended in the output list.

        Args:
            image: Input image as numpy array

        Returns:
            List[Dict[label, percent, mask]]
        """
        results = self.model(image, device=self.device, verbose=False)
        masks = results[0].masks
        names = results[0].names

        if masks is None:
            return []

        image_area = image.shape[0] * image.shape[1]
        area_map = {}
        mask_map = {}

        # Combined mask (binary) - still used internally
        combined_mask = np.zeros(image.shape[:2], dtype=np.uint8)

        # Example after some iterations:
        # {"grass": 5000, "road": 3000}
        
        for i, mask in enumerate(masks.data):
            cls_id = int(results[0].boxes.cls[i])
            label = names[cls_id]

            mask_np = mask.cpu().numpy()

            # 🔑 FIX: resize mask to original image size
            mask_np = cv2.resize(
                mask_np,
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

            mask_area = int(mask_np.sum())
            area_map[label] = area_map.get(label, 0) + mask_area

            # Store individual masks for each label
            if label in mask_map:
                mask_map[label] = np.logical_or(mask_map[label], mask_np)
            else:
                mask_map[label] = mask_np

            # Update combined mask internally (optional)
            combined_mask = np.logical_or(combined_mask, mask_np)

        # Build output list with label, percent, and individual mask
        output = []
        for label, area in area_map.items():
            percent = round((area / image_area) * 100, 2)
            output.append({
                "label": label,
                "percent": percent,
                "mask": mask_map[label].astype(np.uint8)  # 🔑 attach individual mask
            })

        # 🔹 RETURN ONLY THE LIST
        return output
