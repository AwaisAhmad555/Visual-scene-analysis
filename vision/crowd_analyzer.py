"""
Crowd Analyzer Module
--------------------
Analyzes detected people and estimates crowd density.

Input Example (from YOLOv8 detector):
[
    {"label": "person", "count": 3, "bboxes": [[10,20,50,80],[100,120,140,180],[200,50,240,100]], "avg_conf": 0.91},
    {"label": "car", "count": 2, "bboxes": [[300,100,400,200],[420,150,480,220]], "avg_conf": 0.85}
]

Outputs JSON:
{
    "person_count": int,
    "crowd_density": "low" | "medium" | "high"
}
"""

from typing import List, Dict

class CrowdAnalyzer:
    def __init__(self, low_threshold: int = 5, high_threshold: int = 15):
        """
        Args:
            low_threshold: person count <= low_threshold → 'low'
            high_threshold: person count >= high_threshold → 'high'
            medium = in between
        """
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold

    def analyze(self, detected_objects: List[Dict]) -> Dict:
        """
        Analyze people in detected objects.

        Args:
            detected_objects: list of dicts from YOLOv8 detector
            Example: [{"label": "person", "count": 3, "bboxes": [...], "avg_conf": 0.91}, ...]

        Returns:
            Dictionary with person_count and crowd_density
        """
        # Find 'person' object
        person_entry = next((obj for obj in detected_objects if obj["label"] == "person"), None)
        person_count = person_entry["count"] if person_entry else 0

        # Determine density
        if person_count <= self.low_threshold:
            density = "low"
        elif person_count >= self.high_threshold:
            density = "high"
        else:
            density = "medium"

        return {
            "person_count": person_count,
            "crowd_density": density
        }
