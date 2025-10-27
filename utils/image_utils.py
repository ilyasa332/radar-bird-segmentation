import cv2
import numpy as np


def apply_viridis(arr: np.ndarray, vmin: float = -20.0, vmax: float = 20.0,
                                gray_val: int = 127) -> np.ndarray:
    """
    Apply viridis colormap to 'arr' with finite values mapped from [vmin, vmax] to [0,255],
    and NaNs rendered as gray (BGR = [gray_val, gray_val, gray_val]).
    """
    mask = np.isfinite(arr)

    # Prepare normalized 0..255 image for OpenCV; put 0 where NaN (will be overwritten by gray)
    norm = np.zeros_like(arr, dtype=np.float32)
    if mask.any():
        clipped = np.clip(arr, vmin, vmax, out=np.empty_like(arr), where=mask)
        norm[mask] = (clipped[mask] - vmin) / (vmax - vmin) * 255.0

    norm_u8 = norm.astype(np.uint8)

    # Apply viridis
    colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_VIRIDIS)  # BGR uint8

    # Overwrite NaNs with gray
    if not mask.all():
        gray_bgr = np.array([gray_val, gray_val, gray_val], dtype=np.uint8)
        colored[~mask] = gray_bgr

    return colored
