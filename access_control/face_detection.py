"""
Face detection with YuNet (OpenCV zoo, cv2.FaceDetectorYN).

YuNet is a small CNN detector (~0.23 MB) that returns, for each face, a box,
5 landmarks (needed for alignment) and a confidence score. It runs in a few
milliseconds on a CPU, which keeps the whole system real-time.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Detection:
    box: np.ndarray        # x1, y1, x2, y2 (float, full-frame coords)
    landmarks: np.ndarray  # 5 x 2 (float)
    score: float

    @property
    def width(self) -> float:
        return float(self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])


class YuNetDetector:
    def __init__(self, model_path: str, score_threshold: float = 0.8,
                 nms_threshold: float = 0.3, top_k: int = 50):
        self.model_path = str(model_path)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self._size = (320, 320)
        self._net = cv2.FaceDetectorYN.create(self.model_path, "", self._size,
                                              score_threshold, nms_threshold, top_k)

    def set_score_threshold(self, value: float) -> None:
        self.score_threshold = value
        self._net.setScoreThreshold(value)

    def detect(self, img: np.ndarray, scale: float = 1.0) -> list[Detection]:
        """Detect faces in `img`. If the image was downscaled before calling,
        pass `scale` (= original_width / img_width) to map results back."""
        h, w = img.shape[:2]
        if (w, h) != self._size:
            self._size = (w, h)
            self._net.setInputSize(self._size)
        _, faces = self._net.detect(img)
        out: list[Detection] = []
        if faces is None:
            return out
        for f in faces:
            x, y, bw, bh = f[:4]
            lm = f[4:14].reshape(5, 2)
            out.append(Detection(
                box=np.array([x, y, x + bw, y + bh], np.float32) * scale,
                landmarks=lm.astype(np.float32) * scale,
                score=float(f[14]),
            ))
        out.sort(key=lambda d: d.width * d.height, reverse=True)
        return out
