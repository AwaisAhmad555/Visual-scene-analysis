# placeholder
"""
YOLOv8 Object Detection Module
------------------------------
Detects objects in an image and returns structured results
compatible with the JSON contract.

Output Example:
[
    {
        "label": "person",
        "count": 3,
        "bboxes": [
            [120, 250, 200, 480],
            [300, 260, 380, 490],
            [450, 240, 520, 470]
        ],
        "avg_conf": 0.94
    },
    {
        "label": "dog",
        "count": 1,
        "bboxes": [
            [500, 400, 550, 460]
        ],
        "avg_conf": 0.88
    }
]
"""

from ultralytics import YOLO
from typing import List, Dict
import numpy as np


class YOLOv8ObjectDetector:
    def __init__(self, model_path: str, device: str = "cpu"):
        """
        Initialize YOLOv8 detector with pretrained weights.
        """
        self.model = YOLO(model_path)
        self.device = device

    def detect(self, image: np.ndarray, conf_threshold: float = 0.25) -> List[Dict]:
        """
        Perform object detection on an image.

        Args:
            image: Input image as numpy array (H x W x C)
            conf_threshold: Minimum confidence to consider detection

        Returns:
            List of objects formatted for JSON output.
        """
        results = self.model(
            image,
            conf=conf_threshold,
            device=self.device,
            verbose=False
        )

        detections = results[0]
        boxes = detections.boxes

        if boxes is None:
            return []

        objects_dict = {}

        for box in boxes:
            cls_id = int(box.cls[0])
            label = detections.names[cls_id]
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            if label not in objects_dict:
                objects_dict[label] = {
                    "label": label,
                    "count": 0,
                    "bboxes": [],
                    "confidences": []
                }

            objects_dict[label]["count"] += 1
            objects_dict[label]["bboxes"].append([x1, y1, x2, y2])
            objects_dict[label]["confidences"].append(confidence)

        # Convert to final JSON-compatible structure
        objects_output = []
        for obj in objects_dict.values():
            avg_conf = round(
                sum(obj["confidences"]) / len(obj["confidences"]), 2
            )

            objects_output.append({
                "label": obj["label"],
                "count": obj["count"],
                "bboxes": obj["bboxes"],
                "avg_conf": avg_conf
            })

        return objects_output
