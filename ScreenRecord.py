import base64
import numpy as np
import cv2
from mss import mss


def takeScreenshot():
    """Capture the primary monitor as a numpy array (BGRA from MSS)."""
    with mss() as sct:
        monitor = sct.monitors[1]
        screenshot = sct.grab(monitor)
        return np.array(screenshot)


def _to_bgr(image: np.ndarray) -> np.ndarray:
    """Normalize screenshot to 3-channel BGR for OpenCV drawing and encoding."""
    if image is None:
        raise ValueError("Screenshot is None.")

    if len(image.shape) == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    if len(image.shape) != 3:
        raise ValueError(f"Unsupported screenshot shape: {image.shape}")

    # Normalize the image to 3-channel BGR
    channels = image.shape[2]
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if channels == 3:
        return image.copy()
    if channels == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    raise ValueError(f"Unsupported screenshot channel count: {channels}")


def _iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    """Intersection-over-union of two axis-aligned boxes (x, y, w, h)."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    union = (aw * ah) + (bw * bh) - intersection
    if union <= 0:
        return 0.0
    return intersection / float(union)


def _dedupe_boxes(boxes: list[tuple[int, int, int, int]], iou_threshold: float = 0.85) -> list[tuple[int, int, int, int]]:
    """Drop overlapping boxes, keeping the larger one when IoU is high."""
    sorted_boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for candidate in sorted_boxes:
        if all(_iou(candidate, existing) < iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


def boundBox(
    screenshot: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
    min_area_ratio: float = 0.0005,
    max_area_ratio: float = 0.60,
    max_boxes: int = 30,
) -> tuple[np.ndarray, dict[int, tuple[int, int, int, int]]]:
    """Find object-like regions via edges/contours, number them, return image + box map.

    Returns (annotated_bgr_image, boxes) where boxes[i] is [x, y, width, height].
    """
    print("Finding boxes...")
    bgr = _to_bgr(screenshot)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge map + morphology to connect broken outlines into closed regions.
    edges = cv2.Canny(blurred, canny_low, canny_high)
    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    edges = cv2.dilate(edges, kernel, iterations=1)

    # Find contours which are closed regions with more than 3 points
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    height, width = gray.shape
    frame_area = height * width
    min_area = max(300, int(frame_area * min_area_ratio))
    max_area = int(frame_area * max_area_ratio)

    # Find candidate boxes
    candidate_boxes = []
    for contour in contours:
        x, y, box_width, box_height = cv2.boundingRect(contour)
        area = box_width * box_height
        if area < min_area or area > max_area:
            continue
        if box_width < 20 or box_height < 20:
            continue
        aspect_ratio = box_width / float(box_height)
        if aspect_ratio < 0.15 or aspect_ratio > 7.0:
            continue
        candidate_boxes.append((x, y, box_width, box_height))

    # Deduplicate boxes
    filtered_boxes = _dedupe_boxes(candidate_boxes)
    # Stable order: top-to-bottom, then left-to-right (helps debugging).
    filtered_boxes = sorted(filtered_boxes, key=lambda b: (b[1], b[0]))
    filtered_boxes = filtered_boxes[:max_boxes]

    annotated = bgr.copy()
    boxes = {}
    # Draw boxes and numbers on the annotated image
    for index, (x, y, box_width, box_height) in enumerate(filtered_boxes, start=1):
        boxes[index] = [int(x), int(y), int(box_width), int(box_height)]
        cv2.rectangle(annotated, (x, y), (x + box_width, y + box_height), (0, 255, 255), 2)
        label_x = max(2, x + 2)
        label_y = max(18, y - 8)

        # Thick dark outline + bright fill so numbers stay readable on any background.
        cv2.putText(
            annotated,
            str(index),
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            annotated,
            str(index),
            (label_x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated, boxes


def image_to_base64_png(image: np.ndarray) -> str:
    """Encode a BGR/BGRA/grayscale image as a Base64 PNG string (e.g. for an LLM API)."""
    bgr = _to_bgr(image)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def box_center(box: tuple[int, int, int, int]) -> tuple[int, int]:
    """Return integer (cx, cy) at the center of [x, y, width, height]."""
    x, y, width, height = box
    return x + (width // 2), y + (height // 2)
