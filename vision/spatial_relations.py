# placeholder
"""
Spatial Relations Module
------------------------
Analyzes spatial relationships between detected objects.

Input Example (from YOLOv8 detector):
[
    {"label": "person", "count": 2, "bboxes": [[10,20,50,80],[100,120,140,180]]},
    {"label": "car", "count": 1, "bboxes": [[200,100,300,200]]}
]

Outputs JSON Example:
[
    {"subject": "person", "relation": "left_of", "object": "car"},
    {"subject": "person", "relation": "near", "object": "car"}
]
"""

from typing import List, Dict
import numpy as np

class SpatialRelations:
    def __init__(self, near_threshold: int = 50):
        """
        Args:
            near_threshold: pixel distance to consider objects 'near' each other
        """
        self.near_threshold = near_threshold

    @staticmethod
    def bbox_center(bbox: List[int]) -> np.ndarray:
        """
        Compute center of a bounding box [x1, y1, x2, y2]
        """
        x1, y1, x2, y2 = bbox
        return np.array([(x1 + x2) / 2, (y1 + y2) / 2])

    def is_near(self, bbox1: List[int], bbox2: List[int]) -> bool:
        """
        Determine if two objects are 'near' based on center distance
        """
        center1 = self.bbox_center(bbox1)
        center2 = self.bbox_center(bbox2)
        dist = np.linalg.norm(center1 - center2) # Euclidean distance between bbox centers
        return dist <= self.near_threshold

    @staticmethod
    def horizontal_relation(bbox1: List[int], bbox2: List[int]) -> str:
        """
        Determine horizontal relation: left_of, right_of, aligned
        """
        center1 = SpatialRelations.bbox_center(bbox1)
        center2 = SpatialRelations.bbox_center(bbox2)
        dx = center1[0] - center2[0]

        if abs(dx) < 20:  # threshold for aligned
            return "aligned"
        elif dx < 0:
            return "left_of"
        else:
            return "right_of"

    @staticmethod
    def vertical_relation(bbox1: List[int], bbox2: List[int]) -> str:
        """
        Determine vertical relation: above, below, aligned
        """
        center1 = SpatialRelations.bbox_center(bbox1)
        center2 = SpatialRelations.bbox_center(bbox2)
        dy = center1[1] - center2[1]

        if abs(dy) < 20:
            return "aligned"
        elif dy < 0:
            return "above"
        else:
            return "below"

    def get_spatial_json(self, detected_objects: List[Dict]) -> List[Dict]:
        """
        Compute spatial relationships between all object pairs

        Args:
            detected_objects: list of dicts from YOLOv8 detector

        Returns:
            List of relationships with subject, relation, object
        """
        relations = []
        for i, obj1 in enumerate(detected_objects):
            for j, obj2 in enumerate(detected_objects):
                if i >= j:
                    continue  # avoid duplicates and self-relation
                for bbox1 in obj1["bboxes"]:
                    for bbox2 in obj2["bboxes"]:
                        # Horizontal relation
                        h_rel = self.horizontal_relation(bbox1, bbox2)
                        # Vertical relation
                        v_rel = self.vertical_relation(bbox1, bbox2)
                        # Near relation
                        near = self.is_near(bbox1, bbox2)

                        # Append relations
                        relations.append({
                            "subject": obj1["label"],
                            "relation": h_rel,
                            "object": obj2["label"]
                        })
                        relations.append({
                            "subject": obj1["label"],
                            "relation": v_rel,
                            "object": obj2["label"]
                        })
                        if near:
                            relations.append({
                                "subject": obj1["label"],
                                "relation": "near",
                                "object": obj2["label"]
                            })
        return relations
