"""Paths and tunable settings for the access-control system."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
USERS_DIR = DATA_DIR / "users"
LOG_DIR = ROOT / "logs"
SNAPSHOT_DIR = LOG_DIR / "snapshots"

DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_r50_arcface_celeba.onnx"
MODEL_INFO = MODELS_DIR / "model_info.json"

FALLBACK_THRESHOLD = 0.40


def load_model_info() -> dict:
    if MODEL_INFO.exists():
        return json.loads(MODEL_INFO.read_text(encoding="utf-8"))
    return {}


@dataclass
class Settings:
    # camera
    camera: int | str = 0
    frame_width: int = 1280
    frame_height: int = 720

    # detection
    detect_width: int = 640          # frames are downscaled to this width for YuNet
    detection_score: float = 0.80
    enhance_frames: bool = True      # lighting correction on the detector input

    # face quality gate (faces failing it are not used for decisions)
    min_interocular_px: float = 22.0
    min_frontal: float = 0.40
    min_sharpness: float = 15.0      # variance of Laplacian of the aligned face

    # recognition
    threshold: float = FALLBACK_THRESHOLD   # cosine similarity needed to accept
    use_preprocessing: bool = True
    flip_test: bool = True

    # decision (temporal voting over consecutive frames)
    vote_window: int = 5             # look at the last N recognitions of a face track
    votes_to_grant: int = 3          # ... at least this many must agree on the same person
    attempts_to_deny: int = 8        # deny after this many recognitions without a grant
    recheck_every: int = 10          # frames between re-checks of an already-decided track

    # events
    door_open_seconds: float = 5.0
    event_cooldown_seconds: float = 10.0

    @classmethod
    def from_model_info(cls, **overrides) -> "Settings":
        s = cls()
        info = load_model_info()
        if "recommended_threshold" in info:
            s.threshold = float(info["recommended_threshold"])
        if "preprocess_face" in info:
            s.use_preprocessing = bool(info["preprocess_face"])
        for k, v in overrides.items():
            if v is not None:
                setattr(s, k, v)
        return s
