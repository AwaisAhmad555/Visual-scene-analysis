import cv2
import numpy as np
import hashlib


def _color_from_label(label: str):
    """
    Generate a consistent RGB color for a given label string.

    The same label will always produce the same color.
    This is useful for visualizing bounding boxes and masks consistently.
    """
    
    # 1. Convert the label string to bytes and calculate its MD5 hash
    #    hashlib.md5(label.encode()) -> hash object
    #    .hexdigest() -> returns the hash as a hexadecimal string
    #    int(..., 16) -> converts hex string to an integer
    h = int(hashlib.md5(label.encode()).hexdigest(), 16)

    # 2. Extract RGB values from the integer hash using bitwise operations
    #    - `& 255` keeps only the last 8 bits (0-255)
    #    - `>> 8` shifts bits to the right by 8, moving to the next byte
    #    - `>> 16` shifts bits to the right by 16, moving to the third byte
    # This ensures each label maps to a unique but consistent color.
    # Scale factor to make color darker / more intense
    scale = 0.9  # 1.0 = original brightness, lower = darker

    return (
        min(int((h & 255) * scale), 255),          # Blue channel (least significant byte)
        min(int(((h >> 8) & 255) * scale), 255),   # Green channel (middle byte)
        min(int(((h >> 16) & 255) * scale), 255)   # Red channel (most significant of the first three bytes)
    )


def draw_label_box(img, text, x, y, color):
    """Draw a filled label box with text"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    padding = 6

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    # Background rectangle
    cv2.rectangle(
        img,
        (x, y - th - padding * 2),
        (x + tw + padding * 2, y),
        color,
        -1
    )

    # Text
    cv2.putText(
        img,
        text,
        (x + padding, y - padding),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


def visualize_output(image, detections, segmentation=None, summary_text=""):
    """
    High-quality visualization with:
    - Styled bounding boxes
    - Label background boxes
    - Alpha-blended segmentation masks
    """

    vis = image.copy()
    overlay = vis.copy()

    # ---------- Segmentation Overlay ----------
    # Updated to handle segmentation output as a list of areas with individual masks
    if segmentation and isinstance(segmentation, list):
        for area in segmentation:
            mask = area.get("mask")
            label = area.get("label", "mask")
            if mask is not None and isinstance(mask, np.ndarray):
                # Ensure mask is boolean
                mask_bool = mask > 0

                # Get consistent color per label
                color = _color_from_label(label)

                # Resize mask if it does not match image size
                if mask_bool.shape != vis.shape[:2]:
                    mask_bool = cv2.resize(mask_bool.astype(np.uint8),
                                           (vis.shape[1], vis.shape[0]),
                                           interpolation=cv2.INTER_NEAREST)
                    mask_bool = mask_bool.astype(bool)

                # Create colored overlay
                color_mask = np.zeros_like(vis, dtype=np.uint8)
                color_mask[mask_bool] = color

                # Blend overlay with original image
                overlay = cv2.addWeighted(overlay, 1.0, color_mask, 0.4, 0)

    vis = overlay

    # ---------- Bounding Boxes ----------
    for obj in detections:
        label = obj["label"]
        color = _color_from_label(label)

        for box in obj["bboxes"]:
            x1, y1, x2, y2 = map(int, box)

            # Box
            cv2.rectangle(
                vis,
                (x1, y1),
                (x2, y2),
                color,
                2,
                cv2.LINE_AA
            )

            # Optional confidence
            conf = obj.get("confidence")
            text = f"{label} {conf:.2f}" if conf else label

            draw_label_box(vis, text, x1, y1, color)

    # ---------- Top-Right Summary Box ----------
    # Heading and paragraph for demo
    heading = "--- Image Summary ---"
    
    lines = split_paragraph_to_lines(summary_text, max_words_per_line=10)
    paragraph = lines

    vis = draw_summary_box(vis, heading, paragraph)

    return vis


def draw_summary_box(image: np.ndarray, heading: str, paragraph: list, 
                     padding: int = 10, bottom_padding: int = 15, alpha: float = 0.6) -> np.ndarray:
    """
    Draw a modern transparent summary box at the top-right corner.
    Box width and height are dynamic based on the paragraph text.
    Only bottom padding is used to prevent last line from touching the box.

    Args:
        image: Input image
        heading: Heading text (string)
        paragraph: List of lines for paragraph
        padding: Padding from image borders (top/right)
        bottom_padding: Extra padding at the bottom of the box
        alpha: Transparency of the box

    Returns:
        Image with summary box drawn
    """
    vis = image.copy()
    h, w = vis.shape[:2]

    # ---------- Calculate dynamic box size ----------
    font_heading = cv2.FONT_HERSHEY_DUPLEX
    font_scale_heading = 0.6
    thickness_heading = 1
    (heading_width, heading_height), _ = cv2.getTextSize(heading, font_heading, font_scale_heading, thickness_heading)

    font_para = cv2.FONT_HERSHEY_SIMPLEX
    font_scale_para = 0.5
    thickness_para = 1
    line_height = 18

    # Calculate width based on the longest line
    all_lines = [heading] + paragraph
    max_width = 0
    for line in all_lines:
        (line_width, _), _ = cv2.getTextSize(
            line,
            font_para if line != heading else font_heading,
            font_scale_para if line != heading else font_scale_heading,
            thickness_para if line != heading else thickness_heading
        )
        if line_width > max_width:
            max_width = line_width
    box_width = max_width + 20  # horizontal padding inside box

    # Height: heading + top spacing + paragraph lines + bottom padding
    box_height = heading_height + 10 + len(paragraph) * line_height + bottom_padding

    # Top-right corner coordinates
    x0 = w - box_width - padding
    y0 = padding
    x1 = w - padding
    y1 = y0 + box_height

    # ---------- Create overlay for transparency ----------
    overlay = vis.copy()

    # Draw rounded rectangle (approximate by drawing 4 small circles at corners + rects)
    radius = 10
    color_box = (40, 40, 40)  # dark grey box

    # Central rectangles
    cv2.rectangle(overlay, (x0 + radius, y0), (x1 - radius, y1), color_box, -1)
    cv2.rectangle(overlay, (x0, y0 + radius), (x1, y1 - radius), color_box, -1)

    # 4 corner circles
    cv2.circle(overlay, (x0 + radius, y0 + radius), radius, color_box, -1)
    cv2.circle(overlay, (x1 - radius, y0 + radius), radius, color_box, -1)
    cv2.circle(overlay, (x0 + radius, y1 - radius), radius, color_box, -1)
    cv2.circle(overlay, (x1 - radius, y1 - radius), radius, color_box, -1)

    # Blend overlay with original image
    vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)

    # Draw heading centered horizontally
    x_heading = x0 + (box_width - heading_width) // 2
    y_heading = y0 + 25  # keep vertical position same
    cv2.putText(vis, heading, (x_heading, y_heading), font_heading, font_scale_heading,
                (255, 255, 255), thickness_heading, cv2.LINE_AA)


    # Draw paragraph
    y_text = y0 + 50
    for line in paragraph:
        cv2.putText(vis, line, (x0 + 10, y_text), font_para, font_scale_para,
                    (220, 220, 220), thickness_para, cv2.LINE_AA)
        y_text += line_height

    return vis



def split_paragraph_to_lines(paragraph: str, max_words_per_line: int = 10) -> list:
    """
    Split a long paragraph string into multiple lines with a maximum number of words per line.

    Args:
        paragraph: Long text string
        max_words_per_line: Maximum words allowed in one line

    Returns:
        List of strings, each string is a line
    """
    words = paragraph.split()
    lines = []
    
    for i in range(0, len(words), max_words_per_line):
        line = " ".join(words[i:i + max_words_per_line])
        lines.append(line)
    
    return lines
