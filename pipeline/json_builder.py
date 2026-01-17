# placeholder
"""
JSON Builder
-------------
Defines the strict output schema for the SceneSense system.

All vision modules must conform to this schema.
"""

from typing import Dict, List, Any


def create_base_json(job_id: str, image_url: str) -> Dict[str, Any]:
    """
    Creates the base JSON skeleton.
    """
    return {
        "job_id": job_id,
        "image_url": image_url,
        "objects": [],
        "scene": [],
        "segmentation_area_percent": [],
        "lighting": {
            "time_of_day": None,
            "brightness_mean": None
        },
        "crowd": {
            "people_count": 0,
            "people_area_percent": 0.0,
            "density": None
        },
        "spatial_relations": [],
        "dominant_colors": [],
        "confidence_summary": {
            "vision_confidence": None
        }
    }


def update_objects(base_json: Dict, objects: List[Dict]) -> None:
    base_json["objects"] = objects


def update_scene(base_json: Dict, scene: List[Dict]) -> None:
    base_json["scene"] = scene


def update_segmentation(base_json: Dict, segmentation: List[Dict]) -> None:
    base_json["segmentation_area_percent"] = segmentation


def update_lighting(base_json: Dict, lighting: Dict) -> None:
    base_json["lighting"] = lighting


def update_crowd(base_json: Dict, crowd: Dict) -> None:
    base_json["crowd"] = crowd


def update_spatial_relations(base_json: Dict, relations: List[Dict]) -> None:
    base_json["spatial_relations"] = relations


def update_dominant_colors(base_json: Dict, colors: List[str]) -> None:
    base_json["dominant_colors"] = colors


def update_confidence(base_json: Dict, confidence: float) -> None:
    base_json["confidence_summary"]["vision_confidence"] = confidence
