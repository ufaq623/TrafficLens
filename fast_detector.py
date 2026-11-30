"""fast_detector.py - quicker AND cleaner counting than detector.py (detector.py is NOT changed).

Speed:
  1. the tiles of one photo go through the model together (one batch)
  2. on a GPU, the model runs in half precision

Cleaner counts (fewer wrong / double boxes):
  3. a vehicle cut by a tile edge is dropped if the same vehicle was found whole elsewhere
  4. duplicate boxes are removed a bit more strictly
  5. very small far-away boxes must be MORE sure to be counted (they are mostly guesses)
"""
import detector as dtc

BATCH = 4            # tiles sent to the model together (keeps memory small)

# ---- settings you can change ------------------------------------------------
EDGE_PX = 4          # a box this close to a tile edge counts as "cut by the tile"
CUT_COVER = 0.60     # a cut box is dropped if a whole box covers at least this much of it
DUP_IOU = 0.40       # duplicate removal: lower = removes more (was 0.45)
DUP_CONTAIN = 0.80   # duplicate removal: lower = removes more (was 0.85)
MIN_SIDE_FRAC = 0.006   # boxes smaller than this x image width are ignored (about 12 px on a 1920 px photo)
TINY_FRAC = 0.020       # boxes smaller than this x image width are "tiny" ...
TINY_MIN_CONF = 0.45    # ... and are counted only if the model is at least this sure
# ------------------------------------------------------------------------------


def drop_cut_duplicates(whole, cut, cover=CUT_COVER):
    """Keep a tile-edge box only if no whole box already covers most of it."""
    keep = []
    for c in cut:
        covered = False
        for w in whole:
            _, contain = dtc._overlap(c, w)
            if contain >= cover:
                covered = True
                break
        if not covered:
            keep.append(c)
    return keep


def drop_small_guesses(dets, img_h, img_w):
    """Remove far-away specks, and keep tiny boxes only when the model is fairly sure."""
    base = max(img_h, img_w)
    out = []
    for d in dets:
        side = max(d[2] - d[0], d[3] - d[1])
        if side < MIN_SIDE_FRAC * base:
            continue
        if side < TINY_FRAC * base and d[4] < TINY_MIN_CONF:
            continue
        out.append(d)
    return out


class FastDetector(dtc.VehicleDetector):
    def __init__(self, model_name="yolov8s.pt"):
        super().__init__(model_name)
        try:
            import torch
            self._half = bool(torch.cuda.is_available())
        except Exception:
            self._half = False

    def _predict(self, images, conf, imgsz):
        kw = dict(conf=conf, imgsz=imgsz, verbose=False)
        if self._half:
            kw["half"] = True
        return self.model(images, **kw)

    @staticmethod
    def _parse(result):
        """Turns one model result into [(x1, y1, x2, y2, score, name), ...] (same as detector._run)."""
        boxes = result.obb if getattr(result, "obb", None) is not None else result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        scores = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        found = []
        for (x1, y1, x2, y2), score, c in zip(xyxy, scores, classes):
            name = dtc.VEHICLE_NAMES.get(str(result.names[c]).lower())
            if name is None:
                continue
            found.append((float(x1), float(y1), float(x2), float(y2), float(score), name))
        return found

    def _run(self, img, conf, imgsz):
        return self._parse(self._predict(img, conf, imgsz)[0])

    def _tiled(self, image_bgr, conf, imgsz, tiles):
        h, w = image_bgr.shape[:2]
        if tiles <= 1:
            return list(self._run(image_bgr, conf, imgsz))

        overlap = 0.2
        tw = int(w / (tiles - (tiles - 1) * overlap))
        th = int(h / (tiles - (tiles - 1) * overlap))
        step_x, step_y = int(tw * (1 - overlap)), int(th * (1 - overlap))

        whole = list(self._run(image_bgr, conf, imgsz))     # whole photo (catches big vehicles)

        crops, offsets = [], []
        for ty in range(tiles):
            for tx in range(tiles):
                x0 = min(tx * step_x, w - tw)
                y0 = min(ty * step_y, h - th)
                crops.append(image_bgr[y0:y0 + th, x0:x0 + tw])
                offsets.append((x0, y0))

        inside, cut = [], []                                # boxes fully inside a tile / cut by a tile edge
        for i in range(0, len(crops), BATCH):               # all tiles have the same size -> safe to batch
            results = self._predict(crops[i:i + BATCH], conf, imgsz)
            for res, (x0, y0) in zip(results, offsets[i:i + BATCH]):
                for (a, b, c, d, sc, n) in self._parse(res):
                    touches = ((x0 > 0 and a <= EDGE_PX) or (x0 + tw < w - 1 and c >= tw - EDGE_PX) or
                               (y0 > 0 and b <= EDGE_PX) or (y0 + th < h - 1 and d >= th - EDGE_PX))
                    box = (a + x0, b + y0, c + x0, d + y0, sc, n)
                    (cut if touches else inside).append(box)

        kept = dtc.merge_boxes(whole + inside, DUP_IOU, DUP_CONTAIN)
        kept += drop_cut_duplicates(kept, cut)
        return dtc.merge_boxes(kept, DUP_IOU, DUP_CONTAIN)

    def find_boxes(self, image_bgr, conf=0.25, imgsz=1280, tiles=1, careful=False):
        dets = self._tiled(image_bgr, conf, imgsz, tiles)
        if careful:
            w = image_bgr.shape[1]
            import cv2
            for (x1, y1, x2, y2, sc, n) in self._tiled(cv2.flip(image_bgr, 1), conf, imgsz, tiles):
                dets.append((w - x2, y1, w - x1, y2, sc, n))
            bigger = min(2560, int(round(imgsz * 1.5 / 32)) * 32)
            if bigger != imgsz:
                dets += self._tiled(image_bgr, conf, bigger, tiles)
            dets = dtc.merge_boxes(dets, DUP_IOU, DUP_CONTAIN)
        dets = drop_small_guesses(dets, *image_bgr.shape[:2])
        return dtc.retype_aerial(dets)