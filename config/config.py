"""
Configuration file for SceneSense project.
Stores paths to models, labels, and other constants.
"""

import os

# ======== DEVICE ========
DEVICE = "cpu"  # or "cuda"

# ======== BASE PROJECT PATH ========
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # one level above config folder
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# ======== YOLOv8 DETECTION ========
YOLOV8_DETECT_MODEL = os.path.join(MODELS_DIR, "yolov8n.pt")  # path to YOLOv8 object detection model

# ======== YOLOv8 SEGMENTATION ========
YOLOV8_SEG_MODEL = os.path.join(MODELS_DIR, "yolov8n-seg.pt")  # path to YOLOv8 segmentation model

# ======== DeepLabV3 SEGMENTATION (optional) ========
DEEPLABV3_MODEL = "deeplabv3_resnet50"  # torchvision built-in pretrained model

# ======== PLACES365 SCENE CLASSIFIER ========
PLACES365_LABELS = os.path.join(MODELS_DIR, "categories_places365.txt")  # text file with 365 labels
PLACES365_WEIGHTS = os.path.join(MODELS_DIR, "resnet18_places365.pth.tar")  # pretrained weights

# ======== CLIP SCENE CLASSIFIER ========
CLIP_MODEL_NAME = "ViT-B-32"  # default CLIP model
CLIP_LABELS = ["park", "road", "market", "crowded area", "indoor", "night", "day"]

# ======== THRESHOLDS ========
CONF_THRESHOLD = 0.25  # YOLOv8 detection confidence threshold
CROWD_LOW_THRESHOLD = 5
CROWD_HIGH_THRESHOLD = 15

# ======== IMAGE PARAMETERS ========
IMAGE_SIZE = (640, 480)  # default resize for pipeline if needed

# ======== JOB / OUTPUT ========
OUTPUT_JSON_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)
