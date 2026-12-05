"""Draw the target annotation on a camera image (shared by the dataset converter and the evaluator, so training and
test annotations are pixel-identical). Boxes come from collect_choice.py (projected 3D AABB, image pixels).

Styles:
  box    2-px magenta rectangle around the target (Point-VLA found boxes > masks)
  point  filled magenta dot at the box centre
  tint   magenta tint inside the box (35%)
  none   no annotation (control)
"""

import cv2
import numpy as np

COLOR = (255, 0, 255)


def annotate(img, box, style="box"):
    """img: HxWx3 uint8 (RGB), box: x1 y1 x2 y2 in this image's pixels (or all -1 if not visible)."""
    if style == "none" or box is None or box[0] < 0:
        return img
    out = img.copy()
    h, w = out.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
    if style == "box":
        cv2.rectangle(out, (x1, y1), (x2, y2), COLOR, 2)
    elif style == "point":
        cv2.circle(out, ((x1 + x2) // 2, (y1 + y2) // 2), max(3, w // 40), COLOR, -1)
    elif style == "tint":
        roi = out[y1 : y2 + 1, x1 : x2 + 1].astype(np.float32)
        out[y1 : y2 + 1, x1 : x2 + 1] = (0.65 * roi + 0.35 * np.array(COLOR, np.float32)).astype(np.uint8)
    else:
        raise ValueError(style)
    return out


def resize(img, size):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
