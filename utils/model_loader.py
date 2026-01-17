import logging
from config.config import (
    DEVICE, YOLOV8_DETECT_MODEL, YOLOV8_SEG_MODEL,
    PLACES365_LABELS, PLACES365_WEIGHTS,
    CLIP_MODEL_NAME, CLIP_LABELS,
    CROWD_LOW_THRESHOLD, CROWD_HIGH_THRESHOLD
)

# Import all vision modules
from vision.yolov8_detector import YOLOv8ObjectDetector
from vision.segmentation_handler import SegmentationHandler
from vision.scene_classifier import SceneClassifier
# from vision.clip_classifier import CLIPSceneClassifier
from vision.lighting_estimator import LightingEstimator
from vision.crowd_analyzer import CrowdAnalyzer
from vision.spatial_relations import SpatialRelations

logger = logging.getLogger("ModelLoader")
logging.basicConfig(level=logging.INFO)

class SceneSenseModels:
    """
    Holds all initialized models and handlers.
    """
    def __init__(self, seg_model: str = "yolov8"):
        logger.info(f"🚀 Initializing SceneSense Engine on {DEVICE}...")

        # --- Neural Network Models ---
        self.detector = YOLOv8ObjectDetector(model_path=YOLOV8_DETECT_MODEL, device=DEVICE)
        self.seg_handler = SegmentationHandler(
            model_name=seg_model, 
            device=DEVICE, 
            yolo_model_path=YOLOV8_SEG_MODEL
        )
        self.scene_clf = SceneClassifier(
            device=DEVICE, 
            labels_file=PLACES365_LABELS, 
            model_path=PLACES365_WEIGHTS
        )
        # self.clip_clf = CLIPSceneClassifier(
        #     device=DEVICE, 
        #     model_name=CLIP_MODEL_NAME, 
        #     candidate_labels=CLIP_LABELS
        # )

        # --- Manual & Logic Handlers ---
        self.lighting_estimator = LightingEstimator()
        self.crowd_analyzer = CrowdAnalyzer(
            low_threshold=CROWD_LOW_THRESHOLD, 
            high_threshold=CROWD_HIGH_THRESHOLD
        )
        self.spatial_relations = SpatialRelations()

        logger.info("✅ All modules initialized and pre-loaded.")

# --- Singleton Management ---
models = None

def get_models(seg_model: str = "yolov8"):
    """
    Getter function that ensures models are loaded only once.
    """
    global models
    if models is None:
        models = SceneSenseModels(seg_model=seg_model)
    return models