"""
Face tracking + temporal decision making.

Each face is followed from frame to frame (IoU matching), and every
recognition result for that face is stored as a "vote". Access is decided
from several consecutive votes rather than a single frame, which makes the
system far more robust to one bad frame (blink, motion blur, odd angle):

    GRANTED  - at least `votes_to_grant` of the last `vote_window` votes
               name the same enrolled user above the threshold
    DENIED   - `attempts_to_deny` votes collected without a grant
    PENDING  - still collecting votes

An already-granted face keeps being re-checked; if the last votes stop
matching (e.g. a different person steps into the same spot) it drops back
to PENDING.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field

import numpy as np

PENDING, GRANTED, DENIED = "pending", "granted", "denied"


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Vote:
    name: str | None
    score: float
    best_name: str | None


@dataclass
class FaceTrack:
    track_id: int
    box: np.ndarray
    landmarks: np.ndarray
    score: float
    last_seen: int
    created: float = field(default_factory=time.time)
    votes: deque = field(default_factory=lambda: deque(maxlen=30))
    state: str = PENDING
    name: str | None = None
    similarity: float = 0.0
    last_recognised: int = -10 ** 9
    quality_msg: str = ""
    note: str = ""               # why a recognised person is refused (e.g. access expired)
    refused_name: str | None = None
    logged_state: str | None = None
    preview: object = None       # PreprocessResult of the latest recognised face (for the UI)

    def needs_recognition(self, frame_idx: int, recheck_every: int) -> bool:
        if self.state == PENDING:
            return True
        return frame_idx - self.last_recognised >= recheck_every

    def add_vote(self, vote: Vote, frame_idx: int) -> None:
        self.votes.append(vote)
        self.last_recognised = frame_idx
        self.similarity = vote.score

    def decide(self, vote_window: int, votes_to_grant: int, attempts_to_deny: int) -> str | None:
        """Update the state; returns the new state if it changed, else None."""
        recent = list(self.votes)[-vote_window:]
        counts = Counter(v.name for v in recent if v.name is not None)
        old = self.state
        if counts:
            who, n = counts.most_common(1)[0]
        else:
            who, n = None, 0

        if self.state in (PENDING, DENIED):
            if n >= votes_to_grant:
                self.state, self.name = GRANTED, who
                self.similarity = float(np.mean([v.score for v in recent if v.name == who]))
            elif self.state == PENDING and len(self.votes) >= attempts_to_deny:
                self.state, self.name = DENIED, None
        elif self.state == GRANTED:
            last3 = list(self.votes)[-3:]
            if len(last3) == 3 and all(v.name != self.name for v in last3):
                self.state, self.name = PENDING, None
                self.votes.clear()
        return self.state if self.state != old else None


class FaceTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missing: int = 15):
        self.iou_threshold = iou_threshold
        self.max_missing = max_missing
        self.tracks: list[FaceTrack] = []
        self._next_id = 1

    def update(self, detections, frame_idx: int) -> list[FaceTrack]:
        unmatched = list(range(len(detections)))
        pairs = []
        for ti, t in enumerate(self.tracks):
            for di in unmatched:
                pairs.append((iou(t.box, detections[di].box), ti, di))
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        for score, ti, di in pairs:
            if score < self.iou_threshold or ti in used_t or di in used_d:
                continue
            t, d = self.tracks[ti], detections[di]
            t.box, t.landmarks, t.score, t.last_seen = d.box, d.landmarks, d.score, frame_idx
            used_t.add(ti)
            used_d.add(di)
        for di in range(len(detections)):
            if di not in used_d:
                d = detections[di]
                self.tracks.append(FaceTrack(self._next_id, d.box, d.landmarks, d.score, frame_idx))
                self._next_id += 1
        self.tracks = [t for t in self.tracks if frame_idx - t.last_seen <= self.max_missing]
        return [t for t in self.tracks if t.last_seen == frame_idx]

    def reset(self) -> None:
        self.tracks.clear()
