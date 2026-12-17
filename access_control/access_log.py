"""
Access event log.

Every decision is appended to logs/access_log.csv and a snapshot of the face
is saved in logs/snapshots/, giving an audit trail of who entered and which
unknown people were refused.
"""
from __future__ import annotations

import csv
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

FIELDS = ["timestamp", "event", "name", "similarity", "track_id", "snapshot"]


class AccessLogger:
    def __init__(self, log_dir: Path, snapshot_dir: Path, cooldown_s: float = 10.0):
        self.log_dir = Path(log_dir)
        self.snapshot_dir = Path(snapshot_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "access_log.csv"
        if not self.csv_path.exists():
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(FIELDS)
        self.cooldown_s = cooldown_s
        self._last: dict[tuple, float] = {}
        self.recent: deque = deque(maxlen=8)

    def log(self, event: str, name: str | None, similarity: float, frame: np.ndarray,
            box, track_id: int, note: str = "") -> bool:
        """Write an event unless the same (event, person) was logged within the cooldown.
        `note` says why a recognised person was refused, e.g. "access expired on 2026-12-15"."""
        key = (event, name or f"track{track_id}")
        now = time.time()
        if now - self._last.get(key, 0.0) < self.cooldown_s:
            return False
        self._last[key] = now
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        snap = self._snapshot(frame, box, event, name)
        who = (name or "UNKNOWN") + (f" ({note})" if note else "")
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([stamp, event, who, f"{similarity:.3f}", track_id, snap])
        shown = "EXPIRED" if note.startswith("access expired") else event   # fits the side panel
        self.recent.appendleft((time.strftime("%H:%M:%S"), shown, name or "Unknown", similarity))
        print(f"[{stamp}] {event:8s} {who:20s} similarity={similarity:.3f}")
        return True

    def _snapshot(self, frame, box, event, name) -> str:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in box]
        mx, my = int((x2 - x1) * 0.4), int((y2 - y1) * 0.4)
        crop = frame[max(0, y1 - my):min(h, y2 + my), max(0, x1 - mx):min(w, x2 + mx)]
        if crop.size == 0:
            return ""
        tag = (name or "unknown").replace(" ", "_")
        path = self.snapshot_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{event.lower()}_{tag}.jpg"
        cv2.imwrite(str(path), crop)
        return str(path.relative_to(self.log_dir.parent))


def read_log(csv_path: Path, last: int = 20) -> list[dict]:
    if not Path(csv_path).exists():
        return []
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[-last:]
