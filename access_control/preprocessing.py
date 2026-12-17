"""
Image preprocessing: lighting correction and noise removal.

This file is shared by the real-time access-control app AND the Kaggle
training notebook, so the recognition model is trained on exactly the
same kind of images it sees at the door.

Face pipeline (preprocess_face), applied to every aligned 112x112 face:

    1. Noise removal        - the noise level is *measured* first:
                                * impulse (salt-and-pepper) -> 3x3 median filter
                                * Gaussian sensor noise     -> bilateral filter
                                  (edge preserving, strength follows the
                                  measured sigma)
                              clean faces are left untouched.
    2. Exposure correction  - adaptive gamma on the L (lightness) channel
                              pulls under/over-exposed faces to mid-grey.
    3. Residual noise check - brightening a dark face amplifies its noise and
                              one filter pass can leave some behind, so noise
                              is measured again and removed if still present.
    4. Local contrast       - CLAHE on the L channel evens out side lighting
                              and shadows without changing skin colour.

Each step was kept because it made a degraded face measurably closer
(PSNR) to the same face captured in good conditions.

Frame pipeline (enhance_frame) is a cheap version used only on the frame
fed to the face detector, so faces are still found in a dark or noisy room:
noise removal first (median / bilateral, only when measured), then global
gamma and CLAHE.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

# ----------------------------------------------------------------------------
# Tunable constants
# ----------------------------------------------------------------------------
TARGET_LIGHTNESS = 0.50       # desired mean of L channel (0..1)
GAMMA_DEADBAND = 0.06         # no gamma if |mean - target| below this
GAMMA_MIN, GAMMA_MAX = 0.35, 2.5

CLAHE_CLIP = 2.0
CLAHE_TILES_FACE = (4, 4)
CLAHE_TILES_FRAME = (8, 8)

NOISE_SIGMA_THRESHOLD = 6.0   # per-channel Gaussian-noise sigma above which we denoise
IMPULSE_RATIO_THRESHOLD = 0.01   # fraction of impulse pixels above which we median-filter
GRAY_TO_CHANNEL = 0.668       # sigma(gray) = 0.668 * sigma(per channel) for i.i.d. colour noise

_IMMERKAER_KERNEL = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
_CLAHE_CACHE: dict = {}


# ----------------------------------------------------------------------------
# Measurements
# ----------------------------------------------------------------------------
def estimate_noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer (1996) fast noise-variance estimation.

    Convolves with a kernel that cancels image structure (a difference of two
    Laplacians) so what remains is mostly noise. To stay robust on textured
    faces, only the flattest 50% of pixels (lowest gradient) are used.
    """
    g = gray.astype(np.float32)
    h, w = g.shape[:2]
    if h < 8 or w < 8:
        return 0.0
    resp = np.abs(cv2.filter2D(g, -1, _IMMERKAER_KERNEL, borderType=cv2.BORDER_REFLECT))[1:-1, 1:-1]
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[1:-1, 1:-1]
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)[1:-1, 1:-1]
    grad = np.abs(gx) + np.abs(gy)
    flat = resp[grad <= np.median(grad)]
    if flat.size == 0:
        return 0.0
    return float(np.sqrt(np.pi / 2.0) * flat.mean() / 6.0)


def impulse_noise_ratio(gray: np.ndarray) -> float:
    """Fraction of pixels that look like salt-and-pepper impulses."""
    med = cv2.medianBlur(gray, 3)
    diff = cv2.absdiff(gray, med)
    extreme = (gray <= 30) | (gray >= 225)
    return float(np.mean((diff > 50) & extreme))


def mean_lightness(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return float(gray.mean()) / 255.0


# ----------------------------------------------------------------------------
# Lighting correction
# ----------------------------------------------------------------------------
def _gamma_for(mean01: float) -> float:
    mean01 = float(np.clip(mean01, 0.02, 0.98))
    if abs(mean01 - TARGET_LIGHTNESS) < GAMMA_DEADBAND:
        return 1.0
    g = np.log(TARGET_LIGHTNESS) / np.log(mean01)
    return float(np.clip(g, GAMMA_MIN, GAMMA_MAX))


def _gamma_lut(gamma: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(np.power(x, gamma) * 255.0 + 0.5, 0, 255).astype(np.uint8)


def gamma_correct(img_bgr: np.ndarray, gamma: float | None = None) -> tuple[np.ndarray, float]:
    """Adaptive gamma on the L channel of LAB (colour is preserved)."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0]
    if gamma is None:
        gamma = _gamma_for(float(L.mean()) / 255.0)
    if gamma != 1.0:
        lab[:, :, 0] = cv2.LUT(L, _gamma_lut(gamma))
        img_bgr = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return img_bgr, gamma


def clahe_lightness(img_bgr: np.ndarray, tiles=CLAHE_TILES_FACE, clip: float = CLAHE_CLIP) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation on the L channel."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    key = (clip, tiles)
    if key not in _CLAHE_CACHE:
        _CLAHE_CACHE[key] = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
    lab[:, :, 0] = _CLAHE_CACHE[key].apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ----------------------------------------------------------------------------
# Noise removal
# ----------------------------------------------------------------------------
def remove_noise(img_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Measure noise, then median-filter impulses and bilateral-filter Gaussian noise."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    info = {"impulse_ratio": impulse_noise_ratio(gray), "median": False}
    if info["impulse_ratio"] > IMPULSE_RATIO_THRESHOLD:
        img_bgr = cv2.medianBlur(img_bgr, 3)
        info["median"] = True
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sigma = estimate_noise_sigma(gray) / GRAY_TO_CHANNEL
    info["sigma"] = sigma
    info["bilateral"] = False
    if sigma > NOISE_SIGMA_THRESHOLD:
        sigma_color = float(np.clip(3.5 * sigma, 20.0, 110.0))
        img_bgr = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=sigma_color, sigmaSpace=3.0)
        if sigma > 15.0:  # very noisy: second, lighter pass
            img_bgr = cv2.bilateralFilter(img_bgr, d=5, sigmaColor=sigma_color * 0.7, sigmaSpace=3.0)
        info["bilateral"] = True
    return img_bgr, info


# ----------------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------------
@dataclass
class PreprocessResult:
    image: np.ndarray
    gamma: float = 1.0
    noise_sigma: float = 0.0
    impulse_ratio: float = 0.0
    median_applied: bool = False
    bilateral_applied: bool = False
    steps: dict = field(default_factory=dict)   # name -> image, only if keep_steps

    def summary(self) -> str:
        parts = [f"gamma={self.gamma:.2f}", f"noise_sigma={self.noise_sigma:.1f}"]
        if self.median_applied:
            parts.append("median")
        if self.bilateral_applied:
            parts.append("bilateral")
        return " ".join(parts)


def preprocess_face(face_bgr: np.ndarray, keep_steps: bool = False) -> PreprocessResult:
    """Full lighting-correction + noise-removal pipeline for an aligned face."""
    if face_bgr.ndim == 2:
        face_bgr = cv2.cvtColor(face_bgr, cv2.COLOR_GRAY2BGR)
    steps = {"input": face_bgr} if keep_steps else {}

    # 1. noise removal on the captured face
    img, n1 = remove_noise(face_bgr)
    if keep_steps:
        steps["denoise"] = img

    # 2. exposure correction
    img, gamma = gamma_correct(img)
    if keep_steps:
        steps["gamma"] = img

    # 3. brightening amplifies noise, and one pass may leave some -> check again
    img, n2 = remove_noise(img)

    # 4. local contrast. The same clip limit is used for every face: a
    #    "gentler" setting for noisy faces made them less similar to the
    #    same face in good conditions, which is what matters for matching.
    img = clahe_lightness(img, CLAHE_TILES_FACE, CLAHE_CLIP)
    if keep_steps:
        steps["clahe"] = img

    return PreprocessResult(
        image=img,
        gamma=gamma,
        noise_sigma=max(n1["sigma"], n2["sigma"]),
        impulse_ratio=n1["impulse_ratio"],
        median_applied=n1["median"] or n2["median"],
        bilateral_applied=n1["bilateral"] or n2["bilateral"],
        steps=steps,
    )


def enhance_frame(frame_bgr: np.ndarray) -> tuple[np.ndarray, dict]:
    """Cheap whole-frame enhancement used only for the face detector input.

    1. Noise removal first: brightening or contrast-stretching a noisy frame
       amplifies the noise and makes the detector miss faces (on dark + noisy
       LFW photos detection fell from 97% to 50% when gamma/CLAHE ran on the
       raw frame). Noise is measured on the central half of the frame (fast),
       then a median filter (impulses) and/or one bilateral pass (sensor
       noise) is applied to the whole frame only when needed.
    2. Global gamma (fast LUT on all three channels) when the scene is too
       dark or too bright.
    3. CLAHE when contrast is very low.
    """
    out = frame_bgr
    h, w = out.shape[:2]
    cy, cx = h // 4, w // 4
    centre = cv2.cvtColor(out[cy:h - cy, cx:w - cx], cv2.COLOR_BGR2GRAY)
    median = impulse_noise_ratio(centre) > IMPULSE_RATIO_THRESHOLD
    if median:
        out = cv2.medianBlur(out, 3)
        centre = cv2.medianBlur(centre, 3)
    sigma = estimate_noise_sigma(centre) / GRAY_TO_CHANNEL
    bilateral = sigma > NOISE_SIGMA_THRESHOLD
    if bilateral:
        out = cv2.bilateralFilter(out, d=5, sigmaColor=float(np.clip(3.5 * sigma, 20.0, 110.0)), sigmaSpace=3.0)

    gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (64, 36), interpolation=cv2.INTER_AREA)
    mean01 = float(small.mean()) / 255.0
    std = float(small.std())
    gamma = _gamma_for(mean01)
    if gamma != 1.0:
        out = cv2.LUT(out, _gamma_lut(gamma))
    clahe = std < 35.0
    if clahe:
        out = clahe_lightness(out, CLAHE_TILES_FRAME)
    return out, {"mean": mean01, "std": std, "gamma": gamma, "clahe": clahe,
                 "noise_sigma": sigma, "median": median, "bilateral": bilateral}


# ----------------------------------------------------------------------------
# Synthetic degradations (used for training augmentation and the
# robustness evaluation; kept here so both sides use identical code)
# ----------------------------------------------------------------------------
def degrade(img_bgr: np.ndarray, kind: str, rng: np.random.Generator | None = None) -> np.ndarray:
    rng = rng or np.random.default_rng(0)
    x = img_bgr.astype(np.float32)
    if kind == "clean":
        return img_bgr
    if kind == "low_light":
        x = 255.0 * np.power(x / 255.0, 1.6) * 0.35
        x += rng.normal(0, 4.0, x.shape)
    elif kind == "over_exposed":
        x = x * 1.7 + 45.0
    elif kind == "side_light":
        h, w = x.shape[:2]
        ramp = np.linspace(0.2, 1.25, w, dtype=np.float32)[None, :, None]
        x = x * ramp
    elif kind == "gaussian_noise":
        x += rng.normal(0, 20.0, x.shape)
    elif kind == "salt_pepper":
        out = img_bgr.copy()
        m = rng.random(img_bgr.shape[:2])
        out[m < 0.02] = 0
        out[m > 0.98] = 255
        return out
    elif kind == "low_light_noise":
        x = 255.0 * np.power(x / 255.0, 1.6) * 0.35
        x += rng.normal(0, 10.0, x.shape)
    else:
        raise ValueError(f"unknown degradation {kind}")
    return np.clip(x, 0, 255).astype(np.uint8)


DEGRADATIONS = ["clean", "low_light", "over_exposed", "side_light",
                "gaussian_noise", "salt_pepper", "low_light_noise"]
