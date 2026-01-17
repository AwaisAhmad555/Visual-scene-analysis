# placeholder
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
from config.config import (
    DEVICE, YOLOV8_DETECT_MODEL, YOLOV8_SEG_MODEL, DEEPLABV3_MODEL,
    PLACES365_LABELS, PLACES365_WEIGHTS,
    CLIP_MODEL_NAME, CLIP_LABELS,
    CONF_THRESHOLD, CROWD_LOW_THRESHOLD, CROWD_HIGH_THRESHOLD,
    OUTPUT_JSON_DIR
)

# Import all vision modules
# --- 1️⃣ MODIFIED: Import the loader instead of local vision modules ---
from utils.model_loader import get_models

from utils.visualizer import visualize_output

#llm module
# from llm_utils.summarize_json import summarize_json
from llm_utils.gemini_llm import summarize_json

# JSON builder
from pipeline.json_builder import (
    create_base_json, update_objects, update_scene, update_segmentation,
    update_lighting, update_crowd, update_spatial_relations
)


def run_pipeline(image_path: str, job_id: str = "001", seg_model: str = "yolov8", engine=None):
    """
    Run full SceneSense pipeline on an input image.

    Args:
        image_path: path to input image
        job_id: unique identifier for this processing job
        seg_model: 'yolov8' or 'deeplabv3'
    Returns:
        final JSON dict
    """

    # ===== 1️⃣ Load Image =====
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    img = cv2.imread(image_path)[:, :, ::-1]  # BGR -> RGB

    # ===== 2️⃣ Initialize Modules =====
    # ===== 2️⃣ MODIFIED: Initialize Modules via the Engine =====
    if engine is None:
        engine = get_models(seg_model=seg_model)
    
    # Access pre-loaded models from engine
    detector = engine.detector
    seg_handler = engine.seg_handler
    scene_clf = engine.scene_clf
    # clip_clf = engine.clip_clf
    lighting_estimator = engine.lighting_estimator
    crowd_analyzer = engine.crowd_analyzer
    spatial_relations = engine.spatial_relations

    # ===== 3️⃣ Object Detection =====
    detected_objects = detector.detect(img, conf_threshold=CONF_THRESHOLD)

    # ===== 4️⃣ Segmentation =====
    segmentation_output = seg_handler.segment(img)

    # ===== 5️⃣ Scene Classification =====
    scene_output = scene_clf.classify(img, top_k=3)
    # clip_scene_output = clip_clf.classify(img, top_k=3)  # optional, can merge with scene_output

    # ===== 6️⃣ Lighting Estimation =====
    lighting_output = lighting_estimator.estimate(img)

    # ===== 7️⃣ Crowd Analysis =====
    crowd_output = crowd_analyzer.analyze(detected_objects)

    # ===== 8️⃣ Spatial Relations =====
    spatial_output = spatial_relations.get_spatial_json(detected_objects)

    # ===== 9️⃣ Build Final JSON =====
    final_json = create_base_json(job_id=job_id, image_url=image_path)
    update_objects(final_json, detected_objects)
    update_scene(final_json, scene_output)
    update_segmentation(final_json, segmentation_output)
    update_lighting(final_json, lighting_output)
    update_crowd(final_json, crowd_output)
    update_spatial_relations(final_json, spatial_output)

    # Deep copy to avoid modifying the original
    json_copy = copy.deepcopy(final_json)

    # Remove "mask" from each area if it exists
    if "segmentation_area_percent" in json_copy:
        for area in json_copy["segmentation_area_percent"]:
            if "mask" in area:
                del area["mask"]

    # Suppose json_copy is your mask-free JSON

    
    print("Sending request to Gemini...")
    result = summarize_json(json_copy)
    
    print("\n--- Summary ---")
    print(result)

    # Optional: dominant colors, vision confidence can be added here

        # ===== 9️⃣.5️⃣ Optional Visualization Output =====
    try:

        text = ("Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
        "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "
        "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.")

        vis_img = visualize_output(
            image=img,
            detections=detected_objects,
            segmentation=segmentation_output,
            summary_text=json.dumps(result),
        )

        vis_output_path = os.path.join(
            OUTPUT_JSON_DIR, f"{job_id}_scene_visual.png"
        )

        cv2.imwrite(vis_output_path, vis_img[:, :, ::-1])  # RGB → BGR
        print(f"SceneSense visualization saved to: {vis_output_path}")

    except Exception as e:
        print(f"[WARN] Visualization skipped: {e}")


    # ===== 🔟 Save JSON =====
    os.makedirs(OUTPUT_JSON_DIR, exist_ok=True)
    output_file = os.path.join(OUTPUT_JSON_DIR, f"{job_id}_scene_output.json")
    
    # 🔑 Convert segmentation masks to Base64 if present
    if "segmentation_area_percent" in final_json:
        seg_list = final_json["segmentation_area_percent"]
        if isinstance(seg_list, list):
            for area in seg_list:
                mask = area.get("mask")
                if mask is not None and isinstance(mask, np.ndarray):
                    # Encode mask as PNG
                    success, buffer = cv2.imencode(".png", mask)
                    if success:
                        mask_base64 = base64.b64encode(buffer).decode("utf-8")
                        area["mask"] = mask_base64
                    else:
                        area["mask"] = None
        
    with open(output_file, "w") as f:
        json.dump(final_json, f, indent=4)

    print(f"SceneSense JSON output saved to: {output_file}")
    return final_json


if __name__ == "__main__":

    # --- 3️⃣ MODIFIED: Pre-initialize engine before running ---
    vision_engine = get_models(seg_model="yolov8")

    # Example usage
    test_image_path = r"inputs/1.jpg"  # replace with your image
    result_json = run_pipeline(test_image_path, job_id="test_00"+test_image_path.split(".")[0].split("/")[-1], seg_model="yolov8",engine=vision_engine)
