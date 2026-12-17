"""
Enrolled-user database.

data/users/<user>/
    meta.json        name, role, details (ID, department, phone, email,
                     access valid until), enrolment date, model id
    face_000.png ... aligned 112x112 faces as captured (before preprocessing)
    embeddings.npy   one 512-d embedding per face

A user's *template* is the normalised mean of their embeddings. A live face
is matched against every template by cosine similarity. The raw aligned
faces are kept so the database can be rebuilt if the model is retrained.
"""
from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import cv2
import numpy as np


def safe_folder(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9 _-]", "", name).strip().replace(" ", "_")
    if not s:
        raise ValueError("name must contain letters or digits")
    return s


@dataclass
class User:
    name: str
    folder: Path
    meta: dict
    embeddings: np.ndarray
    template: np.ndarray


@dataclass
class Match:
    name: str | None      # None = nobody above the threshold
    score: float          # similarity with the best-matching user
    best_name: str | None # best-matching user even if below threshold
    second_score: float


class FaceDatabase:
    def __init__(self, users_dir: Path, embedder=None):
        self.users_dir = Path(users_dir)
        self.users_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        self.users: dict[str, User] = {}
        self._names: list[str] = []
        self._T = np.zeros((0, 512), np.float32)
        self.load()

    # ------------------------------------------------------------------ io
    def load(self) -> None:
        self.users.clear()
        for folder in sorted(p for p in self.users_dir.iterdir() if p.is_dir()):
            meta_p = folder / "meta.json"
            if not meta_p.exists():
                continue
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            emb_p = folder / "embeddings.npy"
            emb = np.load(emb_p) if emb_p.exists() else None
            stale = self.embedder is not None and meta.get("model_id") != self.embedder.model_id
            if emb is None or stale:
                emb = self._reembed(folder, meta)
                if emb is None:
                    continue
            self.users[meta["name"]] = User(meta["name"], folder, meta, emb, self._template(emb))
        self._rebuild_index()

    def _reembed(self, folder: Path, meta: dict):
        if self.embedder is None:
            return None
        faces = [cv2.imread(str(p)) for p in sorted(folder.glob("face_*.png"))]
        faces = [f for f in faces if f is not None]
        if not faces:
            return None
        emb = self.embedder.embed(faces)
        np.save(folder / "embeddings.npy", emb)
        meta["model_id"] = self.embedder.model_id
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[db] re-computed embeddings for {meta['name']} ({len(faces)} faces) with the current model")
        return emb

    @staticmethod
    def _template(emb: np.ndarray) -> np.ndarray:
        t = emb.mean(0)
        return (t / (np.linalg.norm(t) + 1e-12)).astype(np.float32)

    def _rebuild_index(self) -> None:
        self._names = list(self.users)
        self._T = (np.stack([self.users[n].template for n in self._names])
                   if self._names else np.zeros((0, 512), np.float32))

    # ------------------------------------------------------------------ edit
    def add_user(self, name: str, faces: list[np.ndarray], embeddings: np.ndarray, role: str = "member",
                 details: dict | None = None) -> User:
        folder = self.users_dir / safe_folder(name)
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for i, f in enumerate(faces):
            cv2.imwrite(str(folder / f"face_{i:03d}.png"), f)
        np.save(folder / "embeddings.npy", embeddings.astype(np.float32))
        meta = {"name": name, "role": role, "details": details or {},
                "enrolled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "num_faces": len(faces), "model_id": getattr(self.embedder, "model_id", None)}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.users[name] = User(name, folder, meta, embeddings, self._template(embeddings))
        self._rebuild_index()
        return self.users[name]

    def update_details(self, name: str, role: str, details: dict) -> bool:
        """Change a user's role / details without capturing the face again."""
        u = self.users.get(name)
        if u is None:
            return False
        u.meta["role"] = role
        u.meta["details"] = details
        u.meta["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (u.folder / "meta.json").write_text(json.dumps(u.meta, indent=2), encoding="utf-8")
        return True

    def access_status(self, name: str) -> tuple[bool, str]:
        """(allowed, reason). A recognised user is refused once their access has expired."""
        u = self.users.get(name)
        if u is None:
            return False, "not registered"
        until = u.meta.get("details", {}).get("valid_until")
        if until:
            try:
                if date.today() > date.fromisoformat(until):
                    return False, f"access expired on {until}"
            except ValueError:
                pass
        return True, ""

    def summary(self, name: str) -> str:
        """Short 'ID | role | department' line shown when access is granted."""
        u = self.users.get(name)
        if u is None:
            return ""
        d = u.meta.get("details", {})
        parts = [f"ID {d['id']}" if d.get("id") else "", u.meta.get("role", ""), d.get("department", "")]
        return " | ".join(p for p in parts if p)

    def remove_user(self, name: str) -> bool:
        u = self.users.pop(name, None)
        if u is None:
            return False
        shutil.rmtree(u.folder, ignore_errors=True)
        self._rebuild_index()
        return True

    # ------------------------------------------------------------------ query
    def __len__(self) -> int:
        return len(self.users)

    def match(self, embedding: np.ndarray, threshold: float) -> Match:
        if not self._names:
            return Match(None, 0.0, None, 0.0)
        sims = self._T @ embedding
        order = np.argsort(-sims)
        best = int(order[0])
        second = float(sims[order[1]]) if len(order) > 1 else -1.0
        score = float(sims[best])
        name = self._names[best] if score >= threshold else None
        return Match(name, score, self._names[best], second)
