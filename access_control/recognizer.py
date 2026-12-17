"""
Face embedding with the ResNet-50 / ArcFace model trained on Kaggle.

Input : aligned 112x112 BGR faces (uint8)
Output: L2-normalised 512-d embeddings. Two faces belong to the same person
        when the cosine similarity (dot product) of their embeddings is
        above the decision threshold.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np

from .preprocessing import PreprocessResult, preprocess_face


class FaceEmbedder:
    def __init__(self, model_path: str | Path, use_preprocessing: bool = True, flip_test: bool = True):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Recognition model not found: {self.model_path}\n"
                "Train it with the Kaggle notebook (kaggle/) and copy the .onnx file into models/.")
        self.use_preprocessing = use_preprocessing
        self.flip_test = flip_test
        self.model_id = self._file_id(self.model_path)
        self._ort = None
        self._net = None
        try:
            import onnxruntime as ort
            so = ort.SessionOptions()
            so.log_severity_level = 3
            self._ort = ort.InferenceSession(str(self.model_path), so, providers=["CPUExecutionProvider"])
            self._input = self._ort.get_inputs()[0].name
            self.backend = "onnxruntime"
        except ImportError:
            self._net = cv2.dnn.readNetFromONNX(str(self.model_path))
            self.backend = "opencv-dnn"

    @staticmethod
    def _file_id(path: Path) -> str:
        h = hashlib.sha1()
        with open(path, "rb") as f:
            h.update(f.read(1 << 20))
        return f"{path.name}:{path.stat().st_size}:{h.hexdigest()[:12]}"

    def prepare(self, face: np.ndarray, keep_steps: bool = False) -> PreprocessResult:
        if self.use_preprocessing:
            return preprocess_face(face, keep_steps=keep_steps)
        return PreprocessResult(image=face, steps={"input": face} if keep_steps else {})

    def _forward(self, batch: np.ndarray) -> np.ndarray:
        if self._ort is not None:
            return self._ort.run(None, {self._input: batch})[0]
        self._net.setInput(batch)
        return self._net.forward()

    def embed_prepared(self, faces: list[np.ndarray]) -> np.ndarray:
        """Embed faces that were already passed through `prepare`."""
        if not faces:
            return np.zeros((0, 512), np.float32)
        x = np.ascontiguousarray(np.stack(faces).transpose(0, 3, 1, 2).astype(np.float32))
        n = len(faces)
        if self.flip_test:
            x = np.concatenate([x, x[:, :, :, ::-1]], 0)
            x = np.ascontiguousarray(x)
        e = self._forward(x)
        if self.flip_test:
            e = e[:n] + e[n:]
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-12)
        return e.astype(np.float32)

    def embed(self, aligned_faces: list[np.ndarray]) -> np.ndarray:
        return self.embed_prepared([self.prepare(f).image for f in aligned_faces])
