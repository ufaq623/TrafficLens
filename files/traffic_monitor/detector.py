"""detector.py - finds vehicles in a road image using YOLOv8 (a ready-made AI model).

Two tricks help with small cars / drone photos:
  1. imgsz  : look at the photo in bigger size (default 1280)
  2. tiles  : cut the photo into tiles x tiles pieces, check each piece, then join results
"""
import cv2
import numpy as np

# Names the models use -> our vehicle names.
#  - normal YOLO (side/front view photos): car, motorcycle, bus, truck, bicycle
#  - aerial "OBB" YOLO (drone / top view photos): small vehicle, large vehicle
VEHICLE_NAMES = {
    "car": "car", "motorcycle": "motorcycle", "bus": "bus",
    "truck": "truck", "bicycle": "bicycle",
    "small vehicle": "_small", "large vehicle": "_large",
    # extra names used by drone datasets such as VisDrone (for your own fine-tuned model)
    "van": "car", "vehicle": "car", "motor": "motorcycle",
    "tricycle": "motorcycle", "awning-tricycle": "motorcycle",
}

# Box colours (BGR) for drawing
COLORS = {
    "car": (0, 255, 0),
    "motorcycle": (0, 165, 255),
    "bus": (255, 120, 0),
    "truck": (0, 0, 255),
    "bicycle": (255, 0, 255),
}


def _area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _overlap(a, b):
    """Returns (IoU, intersection / smaller box area)."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = _area(a) + _area(b) - inter
    smaller = min(_area(a), _area(b))
    return (inter / union if union else 0.0), (inter / smaller if smaller else 0.0)


def retype_aerial(dets):
    """The drone model only says 'small vehicle' / 'large vehicle', and from a drone even normal
    cars can look 'large'. So we decide car vs truck by SIZE compared with the other vehicles."""
    aerial = [d for d in dets if d[5] in ("_small", "_large")]
    if not aerial:
        return dets
    longest = lambda d: max(d[2] - d[0], d[3] - d[1])
    median = float(np.median([longest(d) for d in aerial]))
    out = []
    for d in dets:
        if d[5] in ("_small", "_large"):
            if len(aerial) >= 4:
                name = "truck" if longest(d) > 1.6 * median else "car"
            else:                                   # too few vehicles to compare sizes
                name = "car" if d[5] == "_small" else "truck"
            d = d[:5] + (name,)
        out.append(d)
    return out


def merge_boxes(dets, iou_thr=0.45, contain_thr=0.85):
    """Remove duplicate boxes (same car seen in two tiles). Keeps the highest-confidence one.
    Each det = (x1, y1, x2, y2, score, name)."""
    dets = sorted(dets, key=lambda d: d[4], reverse=True)
    kept = []
    for d in dets:
        duplicate = False
        for k in kept:
            iou, contain = _overlap(d, k)
            if iou > iou_thr or contain > contain_thr:
                duplicate = True
                break
        if not duplicate:
            kept.append(d)
    return kept


class VehicleDetector:
    def __init__(self, model_name="yolov8s.pt"):
        from ultralytics import YOLO
        # First run downloads the model automatically (needs internet once)
        self.model = YOLO(model_name)

    def _run(self, img, conf, imgsz):
        result = self.model(img, conf=conf, imgsz=imgsz, verbose=False)[0]
        # aerial (OBB) models keep their boxes in result.obb, normal ones in result.boxes
        boxes = result.obb if getattr(result, "obb", None) is not None else result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)

        found = []
        for (x1, y1, x2, y2), score, c in zip(xyxy, scores, classes):
            name = VEHICLE_NAMES.get(str(result.names[c]).lower())
            if name is None:
                continue  # ignore people, planes, ships, tennis courts etc.
            found.append((float(x1), float(y1), float(x2), float(y2), float(score), name))
        return found

    def _tiled(self, image_bgr, conf, imgsz, tiles):
        h, w = image_bgr.shape[:2]
        if tiles <= 1:
            return list(self._run(image_bgr, conf, imgsz))

        overlap = 0.2
        tw = int(w / (tiles - (tiles - 1) * overlap))
        th = int(h / (tiles - (tiles - 1) * overlap))
        step_x, step_y = int(tw * (1 - overlap)), int(th * (1 - overlap))

        dets = list(self._run(image_bgr, conf, imgsz))  # whole photo (catches big vehicles)
        for ty in range(tiles):
            for tx in range(tiles):
                x0 = min(tx * step_x, w - tw)
                y0 = min(ty * step_y, h - th)
                tile = image_bgr[y0:y0 + th, x0:x0 + tw]
                for (a, b, c, d, sc, n) in self._run(tile, conf, imgsz):
                    dets.append((a + x0, b + y0, c + x0, d + y0, sc, n))
        return merge_boxes(dets)

    def find_boxes(self, image_bgr, conf=0.25, imgsz=1280, tiles=1, careful=False):
        dets = self._tiled(image_bgr, conf, imgsz, tiles)
        if careful:
            # Extra-careful mode: look again at a mirrored photo and at a bigger size,
            # then join everything. A vehicle missed once is often found the second time.
            w = image_bgr.shape[1]
            for (x1, y1, x2, y2, sc, n) in self._tiled(cv2.flip(image_bgr, 1), conf, imgsz, tiles):
                dets.append((w - x2, y1, w - x1, y2, sc, n))       # un-mirror the boxes
            bigger = min(2560, int(round(imgsz * 1.5 / 32)) * 32)
            if bigger != imgsz:
                dets += self._tiled(image_bgr, conf, bigger, tiles)
            dets = merge_boxes(dets)
        return retype_aerial(dets)

    def detect(self, image_bgr, conf=0.25, imgsz=1280, tiles=1, careful=False):
        """Returns (list_of_vehicles, annotated_image)."""
        boxes = self.find_boxes(image_bgr, conf, imgsz, tiles, careful)
        annotated = image_bgr.copy()
        h, w = annotated.shape[:2]
        thick = max(2, int(round(min(h, w) / 300)))        # thicker lines on big photos
        font = max(0.5, min(h, w) / 1200)

        vehicles = []
        for (x1, y1, x2, y2, score, name) in boxes:
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            vehicles.append({"type": name, "confidence": round(score, 2),
                             "bbox": (x1, y1, x2, y2)})
            color = COLORS.get(name, (0, 255, 255))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thick)
            cv2.putText(annotated, f"{name} {score:.2f}", (x1, max(y1 - 6, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, font, color, max(1, thick - 1))
        return vehicles, annotated


def best_of(detectors, image_bgr, conf=0.25, imgsz=1280, tiles=1, careful=False):
    """Auto mode: run every detector, keep the result with the strongest evidence.
    detectors = {"name": VehicleDetector, ...}.  Returns (name_used, vehicles, annotated)."""
    best = None
    for name, det in detectors.items():
        vehicles, annotated = det.detect(image_bgr, conf, imgsz, tiles, careful)
        score = sum(v["confidence"] for v in vehicles)   # many confident boxes = good match
        if best is None or score > best[0]:
            best = (score, name, vehicles, annotated)
    return best[1], best[2], best[3]
