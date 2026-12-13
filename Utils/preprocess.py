import cv2
import numpy as np


_MORPH_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def to_grayscale(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def gaussian_blur(frame, kernel_size=5):
    return cv2.GaussianBlur(frame, (kernel_size, kernel_size), 0)


def canny_edge(frame, low_threshold=50, high_threshold=150):
    return cv2.Canny(frame, low_threshold, high_threshold)


def extract_lane_binary(frame, cfg, roi_top_ratio: float = 0.60):
    """Create a binary mask isolating white and yellow/orange lane markings.

    Optimized for real-time CPU execution:
    - Crops to the lower road ROI (skips sky/trees above roi_top_ratio).
    - Uses a single HSV color-space conversion for both white & yellow/orange.
    - Uses 16-bit integer Sobel-X gradient on the V channel.
    """
    height, width = frame.shape[:2]
    y_start = int(height * roi_top_ratio)
    road = frame[y_start:, :]

    hsv = cv2.cvtColor(road, cv2.COLOR_BGR2HSV)
    s_channel = hsv[:, :, 1]
    v_channel = hsv[:, :, 2]

    # 1. White lane markings (high value, low saturation)
    white_mask = (
        (v_channel >= cfg["white_hls_l_min"]) &
        (s_channel <= cfg["white_hls_s_max"])
    )

    # 2. Yellow / orange lane markings (HSV range)
    lower_yellow = np.array([
        cfg["yellow_hsv_h_min"],
        cfg["yellow_hsv_s_min"],
        cfg["yellow_hsv_v_min"],
    ], dtype=np.uint8)
    upper_yellow = np.array([
        cfg["yellow_hsv_h_max"],
        255,
        255,
    ], dtype=np.uint8)
    yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow) > 0

    # 3. Directional Sobel-X gradient on blurred V channel (CV_16S for speed)
    blurred_v = cv2.GaussianBlur(v_channel, (5, 5), 0)
    sobelx = cv2.Sobel(blurred_v, cv2.CV_16S, 1, 0, ksize=cfg["sobel_kernel"])
    abs_sobelx = np.abs(sobelx)
    max_val = int(abs_sobelx.max())
    if max_val > 0:
        scaled_sobel = (abs_sobelx * 255 // max_val).astype(np.uint8)
    else:
        scaled_sobel = np.zeros_like(v_channel)

    grad_mask = (
        (scaled_sobel >= cfg["sobel_x_min"]) &
        (scaled_sobel <= cfg["sobel_x_max"]) &
        (v_channel >= 120)
    )

    road_bin = np.zeros(road.shape[:2], dtype=np.uint8)
    road_bin[white_mask | yellow_mask | grad_mask] = 255
    road_bin = cv2.morphologyEx(road_bin, cv2.MORPH_OPEN, _MORPH_KERNEL)

    combined = np.zeros((height, width), dtype=np.uint8)
    combined[y_start:, :] = road_bin
    return combined
