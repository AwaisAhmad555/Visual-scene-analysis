# placeholder
"""
Lighting / Day-Night Estimation
-------------------------------
Estimates basic lighting conditions of an image.

Outputs JSON with:
- time_of_day: "day" or "night"
- brightness_mean: average pixel brightness
"""

import numpy as np
from typing import Dict
from PIL import Image

class LightingEstimator:
    def __init__(self, brightness_threshold: float = 80.0):
        """
        Args:
            brightness_threshold: mean pixel value threshold to distinguish day/night
        """
        self.brightness_threshold = brightness_threshold

    def estimate(self, image: np.ndarray) -> Dict:
        """
        Estimate lighting conditions of the image.

        Args:
            image: Input image as numpy array (H, W, C) RGB

        Returns:
            Dictionary with time_of_day and brightness_mean
        """
        img = Image.fromarray(image).convert("L")  # convert to grayscale
        img_np = np.array(img)

        brightness_mean = float(img_np.mean())

        if brightness_mean >= self.brightness_threshold:
            time_of_day = "day"
        else:
            time_of_day = "night"

        return {
            "time_of_day": time_of_day,
            "brightness_mean": round(brightness_mean, 2)
        }
