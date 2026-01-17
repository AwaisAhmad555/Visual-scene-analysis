# vision/segmentation_handler.py

from vision.yolo_segmentation import YOLOv8Segmentation
from vision.deeplab_segmentation import DeepLabV3Segmentation
from typing import List, Dict
import numpy as np

class SegmentationHandler:
    def __init__(self, model_name="yolov8", device="cpu", yolo_model_path="yolov8n-seg.pt"):
        """
        model_name: "yolov8" or "deeplabv3"
        """
        if model_name.lower() == "yolov8":
            self.model = YOLOv8Segmentation(model_path=yolo_model_path, device=device)
        else:
            self.model = DeepLabV3Segmentation(device=device)

    def segment(self, image: np.ndarray) -> List[Dict]:
        return self.model.segment(image)
