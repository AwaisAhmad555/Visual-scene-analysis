"""
SceneSense Main Pipeline
------------------------
Processes an image to produce structured JSON output including:
- Objects detected (YOLOv8)
- Scene classification (Places365 + CLIP)
- Segmentation (YOLOv8 Seg / DeepLabV3)
- Lighting estimation
- Crowd density analysis
- Spatial relations
"""

import os
import json
import cv2
import numpy as np
import base64
import copy
import logging
from config.config import (
    DEVICE, YOLOV8_DETECT_MODEL, YOLOV8_SEG_MODEL, DEEPLABV3_MODEL,
    PLACES365_LABELS, PLACES365_WEIGHTS,
    CLIP_MODEL_NAME, CLIP_LABELS,
    CONF_THRESHOLD, CROWD_LOW_THRESHOLD, CROWD_HIGH_THRESHOLD,
    OUTPUT_JSON_DIR
)

# Core Pipeline Imports
from utils.model_loader import get_models
from utils.visualizer import visualize_output
from llm_utils.gemini_llm import summarize_json

# JSON builder utilities
from pipeline.json_builder import (
    create_base_json, update_objects, update_scene, update_segmentation,
    update_lighting, update_crowd, update_spatial_relations
)

logger = logging.getLogger("Pipeline")

def run_pipeline(image_path: str, job_id: str = "001", seg_model: str = "yolov8", engine=None):
    """
    Run full SceneSense pipeline on an input image using a pre-initialized engine.
    """

    # ===== 1️⃣ Load Image =====
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    img_bgr = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ===== 2️⃣ Access Pre-initialized Modules =====
    if engine is None:
        logger.warning("No engine provided to pipeline. Initializing a new one (Lazy Load)...")
        engine = get_models(seg_model=seg_model)
    
    detector = engine.detector
    seg_handler = engine.seg_handler
    scene_clf = engine.scene_clf
    lighting_estimator = engine.lighting_estimator
    crowd_analyzer = engine.crowd_analyzer
    spatial_relations = engine.spatial_relations

    # ===== 3️⃣ Inference Steps =====
    logger.info(f"[{job_id}] Starting inference...")
    
    # Object Detection
    detected_objects = detector.detect(img_rgb, conf_threshold=CONF_THRESHOLD)

    # Segmentation
    segmentation_output = seg_handler.segment(img_rgb)

    # Scene Classification (Places365)
    scene_output = scene_clf.classify(img_rgb, top_k=3)

    # Lighting Estimation
    lighting_output = lighting_estimator.estimate(img_rgb)

    # Crowd Analysis
    crowd_output = crowd_analyzer.analyze(detected_objects)

    # Spatial Relations
    spatial_output = spatial_relations.get_spatial_json(detected_objects)

    # ===== 4️⃣ Build Structured JSON =====
    final_json = create_base_json(job_id=job_id, image_url=image_path)
    update_objects(final_json, detected_objects)
    update_scene(final_json, scene_output)
    update_segmentation(final_json, segmentation_output)
    update_lighting(final_json, lighting_output)
    update_crowd(final_json, crowd_output)
    update_spatial_relations(final_json, spatial_output)

    # Create a copy for the LLM that doesn't include heavy mask data
    llm_payload = copy.deepcopy(final_json)
    if "segmentation_area_percent" in llm_payload:
        for area in llm_payload["segmentation_area_percent"]:
            area.pop("mask", None)

    # ===== 5️⃣ Gemini Narrative Summary =====
    logger.info(f"[{job_id}] Requesting Gemini summary...")
    try:
        summary_result = summarize_json(llm_payload)
        final_json["summary"] = summary_result
    except Exception as e:
        logger.error(f"Gemini Summary Failed: {e}")
        final_json["summary"] = "Summary generation unavailable."

    # ===== 6️⃣ Visualization Output =====
    try:
        vis_img = visualize_output(
            image=img_rgb,
            detections=detected_objects,
            segmentation=segmentation_output,
            summary_text=final_json["summary"],
        )

        os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)
        vis_output_path = os.path.join(OUTPUT_JSON_DIR, f"{job_id}_scene_visual.png")
        
        # Save as BGR for OpenCV
        cv2.imwrite(vis_output_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
        logger.info(f"Visualization saved: {vis_output_path}")
    except Exception as e:
        logger.warning(f"Visualization skipped: {e}")

    # ===== 7️⃣ Final JSON Processing (Base64 Masks) =====
    if "segmentation_area_percent" in final_json:
        for area in final_json["segmentation_area_percent"]:
            mask = area.get("mask")
            if isinstance(mask, np.ndarray):
                _, buffer = cv2.imencode(".png", mask)
                area["mask"] = base64.b64encode(buffer).decode("utf-8")

    # Save JSON to disk
    output_file = os.path.join(OUTPUT_JSON_DIR, f"{job_id}_scene_output.json")
    with open(output_file, "w") as f:
        json.dump(final_json, f, indent=4)

    logger.info(f"[{job_id}] Pipeline Complete. Results saved to {output_file}")
    return final_json

if __name__ == "__main__":
    # Pre-initialize engine for local testing
    vision_engine = get_models(seg_model="yolov8")

    test_image_path = "6.jpg" 
    if os.path.exists(test_image_path):
        result = run_pipeline(
            test_image_path, 
            job_id="test_local", 
            seg_model="yolov8", 
            engine=vision_engine
        )
        print("\n--- NARRATIVE SUMMARY ---")
        print(result.get("summary"))