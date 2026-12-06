# -*- coding: utf-8 -*-
"""按 HSV 颜色比例判断是哪张图：紫色多 qianwen，红色多 pangu，只有深色 doubao。"""

import cv2
import numpy as np


DEFAULT_MIN_COLOR = 0.035
DEFAULT_MIN_DARK  = 0.008
DEFAULT_MAX_DARK  = 0.30
DEFAULT_MARGIN    = 2.0


# HSV 范围（OpenCV：H 0~179，S/V 0~255）
COLOR_RANGES = {
    "purple": ((110, 160, 100), (135, 255, 255),),
    "red":  ((0, 160, 100), (20, 255, 255),),
    "dark":  ((0, 0, 0), (179, 255, 90),),}


def color_ratios(hsv):
    h,w = hsv.shape[:2]
    total = h * w
    if total <= 0:
        return {name: 0.0 for name in COLOR_RANGES}
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    ratios = {}
    for name, (lower, upper) in COLOR_RANGES.items():
        mask = cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        count = cv2.countNonZero(mask)
        ratios[name] = count / total
    return ratios

def decide(ratios,
           min_color=DEFAULT_MIN_COLOR,
           min_dark=DEFAULT_MIN_DARK,
           max_dark=DEFAULT_MAX_DARK,
           margin=DEFAULT_MARGIN):
    p = ratios.get("purple", 0.0)
    r = ratios.get("red", 0.0)
    d = ratios.get("dark", 0.0)
    if p >= r :
        big, big_name, small = p, "qianwen", r
    else:
        big, big_name, small = r, "pangu", p
    if big >= min_color:
        if big / max(small, 1e-9) >= margin:
            return big_name
        return "ambiguous"
    if min_dark <= d <= max_dark:
        return "doubao"
    return "none"
