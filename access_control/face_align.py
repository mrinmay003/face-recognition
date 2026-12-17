"""
5-point face alignment.

Every face (training images, LFW test images and live webcam faces) is
warped with a similarity transform (rotation + uniform scale + shift) so
the eyes, nose tip and mouth corners land on the same fixed positions in a
112x112 image (the standard ArcFace template). This removes head tilt and
distance-to-camera differences before recognition.

Landmark order everywhere: [eye on image-left, eye on image-right, nose tip,
mouth corner on image-left, mouth corner on image-right].
"""
from __future__ import annotations

import cv2
import numpy as np

FACE_SIZE = 112

ARCFACE_TEMPLATE = np.array(
    [[38.2946, 51.6963],
     [73.5318, 51.5014],
     [56.0252, 71.7366],
     [41.5493, 92.3655],
     [70.7299, 92.2041]], dtype=np.float32)


def order_landmarks(lm) -> np.ndarray:
    """Make sure eyes and mouth corners are ordered left-to-right in the image."""
    lm = np.asarray(lm, dtype=np.float32).reshape(5, 2).copy()
    if lm[0, 0] > lm[1, 0]:
        lm[[0, 1]] = lm[[1, 0]]
    if lm[3, 0] > lm[4, 0]:
        lm[[3, 4]] = lm[[4, 3]]
    return lm


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (Umeyama 1991), returns 2x3 matrix."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(cov) < 0:
        d[-1] = -1
    R = U @ np.diag(d) @ Vt
    var_s = (sc ** 2).sum() / n
    scale = (S * d).sum() / var_s if var_s > 0 else 1.0
    t = mu_d - scale * R @ mu_s
    M = np.zeros((2, 3), np.float64)
    M[:, :2] = scale * R
    M[:, 2] = t
    return M.astype(np.float32)


def align_face(img: np.ndarray, landmarks, size: int = FACE_SIZE) -> np.ndarray:
    """Warp `img` so `landmarks` match the ArcFace template. Returns size x size BGR."""
    lm = order_landmarks(landmarks)
    dst = ARCFACE_TEMPLATE * (size / 112.0)
    M = similarity_transform(lm, dst)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def interocular_distance(landmarks) -> float:
    lm = order_landmarks(landmarks)
    return float(np.linalg.norm(lm[1] - lm[0]))


def frontal_score(landmarks) -> float:
    """0..1, 1 = looking straight at the camera (nose centred between the eyes)."""
    lm = order_landmarks(landmarks)
    eye_mid = (lm[0] + lm[1]) / 2.0
    eye_d = np.linalg.norm(lm[1] - lm[0]) + 1e-6
    offset = abs(lm[2, 0] - eye_mid[0]) / eye_d
    return float(np.clip(1.0 - 2.0 * offset, 0.0, 1.0))
