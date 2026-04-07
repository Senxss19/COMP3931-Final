from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FacePriorConfig:
    sigma: float = 4.0
    use_mediapipe: bool = True
    keypoint_indices: tuple[int, int, int, int, int] = (33, 263, 1, 61, 291)


class FacePriorHeatmap:
    """Generate face keypoint heatmaps for concatenation with degraded image."""

    def __init__(self, cfg: FacePriorConfig | None = None) -> None:
        self.cfg = cfg or FacePriorConfig()
        self._mp_face_mesh = None
        self._cascade = None

    def _init_mediapipe(self) -> None:
        if not self.cfg.use_mediapipe or self._mp_face_mesh is not None:
            return
        try:
            import mediapipe as mp

            self._mp_face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=False,
                min_detection_confidence=0.5,
            )
        except Exception:
            self._mp_face_mesh = None

    def _init_cascade(self) -> None:
        if self._cascade is None:
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._cascade = cv2.CascadeClassifier(cascade_path)

    def _fallback_keypoints(self, h: int, w: int) -> np.ndarray:
        points = np.array(
            [
                [0.35 * w, 0.40 * h],
                [0.65 * w, 0.40 * h],
                [0.50 * w, 0.55 * h],
                [0.40 * w, 0.70 * h],
                [0.60 * w, 0.70 * h],
            ],
            dtype=np.float32,
        )
        return points

    def _bbox_proxy_keypoints(self, x: int, y: int, w: int, h: int) -> np.ndarray:
        return np.array(
            [
                [x + 0.30 * w, y + 0.38 * h],
                [x + 0.70 * w, y + 0.38 * h],
                [x + 0.50 * w, y + 0.56 * h],
                [x + 0.36 * w, y + 0.74 * h],
                [x + 0.64 * w, y + 0.74 * h],
            ],
            dtype=np.float32,
        )

    def _detect_with_mediapipe(self, image_rgb: np.ndarray) -> np.ndarray | None:
        self._init_mediapipe()
        if self._mp_face_mesh is None:
            return None

        res = self._mp_face_mesh.process(image_rgb)
        if not res.multi_face_landmarks:
            return None

        h, w, _ = image_rgb.shape
        landmarks = res.multi_face_landmarks[0].landmark
        points = []
        for idx in self.cfg.keypoint_indices:
            lm = landmarks[idx]
            points.append([lm.x * w, lm.y * h])
        return np.array(points, dtype=np.float32)

    def _detect_with_cascade(self, image_bgr: np.ndarray) -> np.ndarray | None:
        self._init_cascade()
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        boxes = self._cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(24, 24))
        if len(boxes) == 0:
            return None
        x, y, w, h = max(boxes, key=lambda b: b[2] * b[3])
        return self._bbox_proxy_keypoints(int(x), int(y), int(w), int(h))

    def detect_keypoints(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w, _ = image_bgr.shape
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pts = self._detect_with_mediapipe(image_rgb)
        if pts is None:
            pts = self._detect_with_cascade(image_bgr)
        if pts is None:
            pts = self._fallback_keypoints(h, w)
        return pts

    def _gaussian_heatmap(self, h: int, w: int, cx: float, cy: float) -> np.ndarray:
        ys, xs = np.mgrid[0:h, 0:w]
        d2 = (xs - cx) ** 2 + (ys - cy) ** 2
        heat = np.exp(-d2 / (2 * self.cfg.sigma ** 2))
        return heat.astype(np.float32)

    def __call__(self, image_bgr: np.ndarray) -> np.ndarray:
        h, w, _ = image_bgr.shape
        points = self.detect_keypoints(image_bgr)
        channels = [self._gaussian_heatmap(h, w, float(x), float(y)) for x, y in points]
        return np.stack(channels, axis=0)
