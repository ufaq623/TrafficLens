"""video_utils.py - pick evenly spaced frames from a traffic video."""
import cv2


def probe(path, every_sec=5, max_frames=40):
    """Returns (fps, list_of_frame_numbers_to_check)."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open this video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    step = max(1, int(round(fps * every_sec)))
    return fps, list(range(0, max(total, 0), step))[:max_frames]


def iter_frames(path, frame_numbers):
    """Yields (frame_number, frame) one at a time (saves memory)."""
    cap = cv2.VideoCapture(path)
    try:
        for n in frame_numbers:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
            ok, frame = cap.read()
            if ok:
                yield n, frame
    finally:
        cap.release()
