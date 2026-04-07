from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DegradationConfig:
    blur_prob: float = 0.8
    noise_prob: float = 0.8
    scratch_prob: float = 0.9
    jpeg_prob: float = 0.3
    max_scratches: int = 18


class DegradationPipeline:
    """Synthetic old-photo degradation pipeline."""

    def __init__(self, cfg: DegradationConfig | None = None) -> None:
        self.cfg = cfg or DegradationConfig()

    def _gaussian_blur(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        k = int(rng.integers(1, 5)) * 2 + 1
        sigma = float(rng.uniform(0.2, 2.4))
        return cv2.GaussianBlur(image, (k, k), sigmaX=sigma, sigmaY=sigma)

    def _salt_pepper_noise(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        noisy = image.copy()
        amount = float(rng.uniform(0.002, 0.03))
        salt_vs_pepper = float(rng.uniform(0.35, 0.65))
        h, w, _ = noisy.shape
        num_pixels = int(amount * h * w)
        num_salt = int(num_pixels * salt_vs_pepper)
        num_pepper = num_pixels - num_salt

        if num_salt > 0:
            ys = rng.integers(0, h, size=num_salt)
            xs = rng.integers(0, w, size=num_salt)
            noisy[ys, xs] = 255
        if num_pepper > 0:
            ys = rng.integers(0, h, size=num_pepper)
            xs = rng.integers(0, w, size=num_pepper)
            noisy[ys, xs] = 0
        return noisy

    def _draw_random_scratches(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        scratched = image.copy()
        h, w, _ = scratched.shape
        num_lines = int(rng.integers(2, self.cfg.max_scratches + 1))
        for _ in range(num_lines):
            x1 = int(rng.integers(0, w))
            y1 = int(rng.integers(0, h))
            angle = float(rng.uniform(0, 2 * math.pi))
            length = int(rng.integers(max(6, min(h, w) // 8), max(12, min(h, w))))
            x2 = int(np.clip(x1 + length * math.cos(angle), 0, w - 1))
            y2 = int(np.clip(y1 + length * math.sin(angle), 0, h - 1))
            is_bright = bool(rng.integers(0, 2))
            color = int(rng.integers(190, 255)) if is_bright else int(rng.integers(0, 75))
            thickness = int(rng.integers(1, 3))
            cv2.line(scratched, (x1, y1), (x2, y2), (color, color, color), thickness, cv2.LINE_AA)
            if rng.random() < 0.5:
                # Local blur around scratches to simulate aging.
                scratched = cv2.GaussianBlur(scratched, (3, 3), sigmaX=0.8)
        return scratched

    def _jpeg_artifact(self, image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        quality = int(rng.integers(20, 60))
        ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if not ok:
            return image
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        if dec is None:
            return image
        return dec

    def __call__(self, image_bgr: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        if image_bgr.dtype != np.uint8:
            raise ValueError("Expected uint8 image.")

        rng = rng or np.random.default_rng()
        out = image_bgr.copy()

        if rng.random() < self.cfg.blur_prob:
            out = self._gaussian_blur(out, rng)
        if rng.random() < self.cfg.noise_prob:
            out = self._salt_pepper_noise(out, rng)
        if rng.random() < self.cfg.scratch_prob:
            out = self._draw_random_scratches(out, rng)
        if rng.random() < self.cfg.jpeg_prob:
            out = self._jpeg_artifact(out, rng)
        return np.clip(out, 0, 255).astype(np.uint8)
