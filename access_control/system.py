"""
Real-time access-control system.

Per frame:
  1. grab the newest camera frame (background thread, so there is no lag)
  2. lighting-correct a downscaled copy and run YuNet face detection
  3. track faces across frames
  4. for faces that still need a decision: quality gate -> 5-point alignment
     -> preprocessing (noise removal + lighting correction) -> embedding
  5. match against enrolled users, vote over frames, grant / deny, log
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from . import config
from .access_log import AccessLogger
from .config import Settings
from .database import FaceDatabase, Match
from .face_align import align_face, frontal_score, interocular_distance
from .face_detection import YuNetDetector
from .preprocessing import enhance_frame
from .recognizer import FaceEmbedder
from .tracker import DENIED, GRANTED, FaceTracker, Vote
from .ui import compose

WINDOW = "Face Access Control"


# ----------------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------------
class CameraStream:
    """Reads a webcam in a background thread and always returns the newest
    frame. For a video file, frames are read in order instead."""

    def __init__(self, source, width=1280, height=720):
        self.is_file = isinstance(source, str) and not source.isdigit()
        src = source if self.is_file else int(source)
        self.cap = None
        if not self.is_file and os.name == "nt":
            self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)   # opens much faster on Windows
            if not self.cap.isOpened():
                self.cap.release()
                self.cap = None
        if self.cap is None:
            self.cap = cv2.VideoCapture(src)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera/video: {source}")
        if not self.is_file:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._frame = None
        self._lock = threading.Lock()
        self._running = False
        self._thread = None

    def start(self):
        if not self.is_file:
            self._running = True
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            t0 = time.time()
            while self._frame is None and time.time() - t0 < 5:
                time.sleep(0.01)
        return self

    def _loop(self):
        while self._running:
            ok, f = self.cap.read()
            if ok:
                with self._lock:
                    self._frame = f
            else:
                time.sleep(0.01)

    def read(self):
        if self.is_file:
            ok, f = self.cap.read()
            return f if ok else None
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def release(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1)
        self.cap.release()


# ----------------------------------------------------------------------------
# Detection + alignment + quality
# ----------------------------------------------------------------------------
class FacePipeline:
    def __init__(self, settings: Settings):
        self.s = settings
        self.detector = YuNetDetector(config.DETECTOR_MODEL, settings.detection_score)
        self.embedder = FaceEmbedder(config.RECOGNIZER_MODEL, settings.use_preprocessing, settings.flip_test)

    def detect(self, frame, enhance=True):
        h, w = frame.shape[:2]
        scale = w / self.s.detect_width if w > self.s.detect_width else 1.0
        small = cv2.resize(frame, (int(round(w / scale)), int(round(h / scale)))) if scale != 1.0 else frame
        info = {}
        if enhance:
            small, info = enhance_frame(small)
        return self.detector.detect(small, scale), info

    def quality(self, frame, det):
        """Returns (ok, message, aligned_face)."""
        if interocular_distance(det.landmarks) < self.s.min_interocular_px:
            return False, "Move closer", None
        if frontal_score(det.landmarks) < self.s.min_frontal:
            return False, "Look at the camera", None
        aligned = align_face(frame, det.landmarks)
        sharp = cv2.Laplacian(cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if sharp < self.s.min_sharpness:
            return False, "Hold still", None
        return True, "", aligned


# ----------------------------------------------------------------------------
# Live access control
# ----------------------------------------------------------------------------
class AccessControlSystem:
    def __init__(self, settings: Settings):
        self.s = settings
        self.pipe = FacePipeline(settings)
        self.db = FaceDatabase(config.USERS_DIR, self.pipe.embedder)
        self.tracker = FaceTracker()
        self.logger = AccessLogger(config.LOG_DIR, config.SNAPSHOT_DIR, settings.event_cooldown_seconds)
        self.enhance = settings.enhance_frames
        self.show_steps = True
        self.ui = {"door_open_until": 0.0, "denied_until": 0.0, "door_name": "", "door_info": "",
                   "denied_reason": ""}

    def process(self, frame, frame_idx):
        dets, finfo = self.pipe.detect(frame, self.enhance)
        tracks = self.tracker.update(dets, frame_idx)
        largest = max(tracks, key=lambda t: (t.box[2] - t.box[0]), default=None)

        todo, faces = [], []
        for t in tracks:
            if not t.needs_recognition(frame_idx, self.s.recheck_every):
                continue
            ok, msg, aligned = self.pipe.quality(frame, t)
            t.quality_msg = msg
            if not ok:
                continue
            pre = self.pipe.embedder.prepare(aligned, keep_steps=(t is largest))
            if t is largest:
                t.preview = pre
            todo.append(t)
            faces.append(pre.image)

        if todo:
            embs = self.pipe.embedder.embed_prepared(faces)
            for t, e in zip(todo, embs):
                m = self.db.match(e, self.s.threshold)
                if m.name is not None:
                    allowed, reason = self.db.access_status(m.name)
                    if not allowed:   # recognised, but not allowed in (e.g. access expired)
                        t.note, t.refused_name = f"{m.name} - {reason}", m.name
                        m = Match(None, m.score, m.best_name, m.second_score)
                t.add_vote(Vote(m.name, m.score, m.best_name), frame_idx)
                changed = t.decide(self.s.vote_window, self.s.votes_to_grant, self.s.attempts_to_deny)
                if changed == GRANTED:
                    self.logger.log("GRANTED", t.name, t.similarity, frame, t.box, t.track_id)
                    self.ui.update(door_open_until=time.time() + self.s.door_open_seconds, door_name=t.name,
                                   door_info=self.db.summary(t.name), granted_at=time.time())
                elif changed == DENIED:
                    reason = t.note.split(" - ", 1)[1] if t.refused_name else ""
                    self.logger.log("DENIED", t.refused_name, t.similarity, frame, t.box, t.track_id, reason)
                    self.ui.update(denied_until=time.time() + 3.0, denied_reason=t.note or "Unknown person",
                                   denied_at=time.time())

        if finfo:
            noise = "+".join(n for n in ("median", "bilateral") if finfo[n]) or "not needed"
            fi = (f"gamma {finfo['gamma']:.2f}" + (" +CLAHE" if finfo["clahe"] else "")
                  + f" | {noise} (sigma {finfo['noise_sigma']:.1f})")
        else:
            fi = "OFF | OFF"
        return tracks, largest, fi

    def run(self):
        cam = CameraStream(self.s.camera, self.s.frame_width, self.s.frame_height).start()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if len(self.db) == 0:
            print("No users enrolled yet - everyone will be DENIED. Enrol with:\n"
                  "    python app.py enroll --name \"Your Name\"")
        print(f"Running. {len(self.db)} enrolled users, threshold {self.s.threshold:.3f}, "
              f"preprocessing {'ON' if self.s.use_preprocessing else 'OFF'}, model backend {self.pipe.embedder.backend}")
        frame_idx, fps, t_prev = 0, 0.0, time.time()
        shots = config.LOG_DIR / "screenshots"
        try:
            while True:
                frame = cam.read()
                if frame is None:
                    if cam.is_file:
                        break
                    time.sleep(0.01)
                    continue
                frame_idx += 1
                tracks, largest, finfo = self.process(frame, frame_idx)

                now = time.time()
                dt = now - t_prev
                t_prev = now
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / max(dt, 1e-3)
                state = dict(self.ui, n_users=len(self.db), threshold=self.s.threshold, fps=fps,
                             frame_info=finfo, preprocess=self.s.use_preprocessing,
                             preview=largest.preview if largest is not None else None,
                             show_steps=self.show_steps, events=self.logger.recent)
                canvas = compose(frame, tracks, state, self.s.votes_to_grant)
                cv2.imshow(WINDOW, canvas)

                key = cv2.waitKey(1 if not cam.is_file else 15) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("p"), ord("P")):
                    self.show_steps = not self.show_steps
                elif key in (ord("e"), ord("E")):
                    self.enhance = not self.enhance
                elif key in (ord("s"), ord("S")):
                    shots.mkdir(parents=True, exist_ok=True)
                    path = shots / f"screen_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                    cv2.imwrite(str(path), canvas)
                    print("saved", path)
                elif key in (ord("+"), ord("=")):
                    self.s.threshold = min(0.95, self.s.threshold + 0.01)
                elif key in (ord("-"), ord("_")):
                    self.s.threshold = max(0.05, self.s.threshold - 0.01)
                elif key in (ord("r"), ord("R")):
                    self.tracker.reset()
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
        finally:
            cam.release()
            cv2.destroyAllWindows()


# ----------------------------------------------------------------------------
# Enrolment
# ----------------------------------------------------------------------------
POSE_PROMPTS = ["Look straight at the camera", "Turn your head slightly LEFT", "Turn your head slightly RIGHT",
                "Tilt your head slightly UP", "Tilt your head slightly DOWN", "Look straight - natural expression"]


def _finish_enrolment(pipe: FacePipeline, db: FaceDatabase, name: str, faces, threshold: float,
                      role: str, force: bool, details: dict | None = None) -> bool:
    emb = pipe.embedder.embed(faces)
    t = emb.mean(0)
    t /= np.linalg.norm(t)
    sims = emb @ t
    keep = sims >= max(0.0, np.median(sims) - 0.25)   # drop outlier captures (blink, wrong face)
    faces = [f for f, k in zip(faces, keep) if k]
    emb = emb[keep]
    if len(faces) < 3:
        print("Not enough good face samples - please try again.")
        return False
    t = emb.mean(0)
    t /= np.linalg.norm(t)
    m = db.match(t, threshold)
    if m.name is not None and m.name != name and not force:
        print(f"WARNING: this face already matches enrolled user '{m.name}' (similarity {m.score:.2f}).")
        if input("Enrol anyway? [y/N] ").strip().lower() != "y":
            return False
    db.add_user(name, faces, emb, role, details)
    print(f"Enrolled '{name}' with {len(faces)} face samples "
          f"(self-consistency {float(np.mean(emb @ t)):.2f}).")
    return True


def enroll_from_camera(settings: Settings, name: str, samples: int = 15, role: str = "member",
                       force: bool = False, details: dict | None = None) -> bool:
    pipe = FacePipeline(settings)
    db = FaceDatabase(config.USERS_DIR, pipe.embedder)
    cam = CameraStream(settings.camera, settings.frame_width, settings.frame_height).start()
    win = f"Enrolment - {name}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    faces, last = [], 0.0
    ok_done = False
    try:
        while len(faces) < samples:
            frame = cam.read()
            if frame is None:
                if cam.is_file:
                    break
                time.sleep(0.01)
                continue
            dets, _ = pipe.detect(frame, settings.enhance_frames)
            view = frame.copy()
            msg = POSE_PROMPTS[min(len(faces) * len(POSE_PROMPTS) // samples, len(POSE_PROMPTS) - 1)]
            color = (0, 200, 255)
            if len(dets) == 0:
                msg, color = "No face found", (60, 60, 230)
            elif len(dets) > 1:
                msg, color = "Only ONE person in front of the camera", (60, 60, 230)
            else:
                d = dets[0]
                good, qmsg, aligned = pipe.quality(frame, d)
                if not good:
                    msg, color = qmsg, (60, 60, 230)
                elif time.time() - last > 0.35:
                    faces.append(aligned)
                    last = time.time()
                    color = (80, 200, 60)
                x1, y1, x2, y2 = d.box.astype(int)
                cv2.rectangle(view, (x1, y1), (x2, y2), color, 2)
            h, w = view.shape[:2]
            cv2.rectangle(view, (0, h - 70), (w, h), (30, 30, 30), -1)
            cv2.putText(view, f"Enrolling {name}: {msg}", (20, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            bar = int((w - 40) * len(faces) / samples)
            cv2.rectangle(view, (20, h - 22), (20 + bar, h - 10), (80, 200, 60), -1)
            cv2.rectangle(view, (20, h - 22), (w - 20, h - 10), (200, 200, 200), 1)
            cv2.imshow(win, view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                print("Enrolment cancelled.")
                return False
        cv2.destroyWindow(win)
        if len(faces) >= 3:
            ok_done = _finish_enrolment(pipe, db, name, faces, settings.threshold, role, force, details)
    finally:
        cam.release()
        cv2.destroyAllWindows()
    return ok_done


def enroll_from_images(settings: Settings, name: str, paths, role: str = "member", force: bool = False,
                       details: dict | None = None) -> bool:
    pipe = FacePipeline(settings)
    db = FaceDatabase(config.USERS_DIR, pipe.embedder)
    faces = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            print("  skip (unreadable):", p)
            continue
        dets, _ = pipe.detect(img, settings.enhance_frames)
        if not dets:
            print("  skip (no face):", p)
            continue
        faces.append(align_face(img, dets[0].landmarks))   # largest face
    print(f"{len(faces)} faces found in {len(paths)} images")
    return _finish_enrolment(pipe, db, name, faces, settings.threshold, role, force, details)


# ----------------------------------------------------------------------------
# Single image (demo / testing without a webcam)
# ----------------------------------------------------------------------------
def recognize_image(settings: Settings, path: Path, out_path: Path | None = None):
    pipe = FacePipeline(settings)
    db = FaceDatabase(config.USERS_DIR, pipe.embedder)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    dets, _ = pipe.detect(img, settings.enhance_frames)
    results = []
    if dets:
        faces = [align_face(img, d.landmarks) for d in dets]
        embs = pipe.embedder.embed(faces)
        for d, e in zip(dets, embs):
            m = db.match(e, settings.threshold)
            results.append((d, m))
            color = (80, 200, 60) if m.name else (60, 60, 230)
            label = f"{m.name} {m.score:.2f}" if m.name else f"Unknown {m.score:.2f}"
            x1, y1, x2, y2 = d.box.astype(int)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, label, (x1, max(15, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if out_path is not None:
        cv2.imwrite(str(out_path), img)
    return results
