"""
Offline test of the complete system on LFW photos (no webcam needed).

1. Face DETECTION under simulated door-camera conditions, with the frame
   enhancement off, lighting-only, and noise-removal + lighting (deployed).
2. End-to-end ACCESS CONTROL with the real app code: 4 people are enrolled
   from 5 photos each, then other photos of them (clean and dark + noisy)
   and 300 strangers are presented.
3. The LIVE LOOP (tracking + voting + log) on a synthetic camera sequence:
   enrolled person -> stranger -> enrolled person in a dark room.

Enrolled users and logs go to a temporary folder; data/users is not touched.

    python tools/robustness_test.py --lfw <folder of jessicali9530/lfw-dataset>
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from access_control import config  # noqa: E402
from access_control.preprocessing import (CLAHE_TILES_FRAME, _gamma_for, _gamma_lut,  # noqa: E402
                                          clahe_lightness, degrade, enhance_frame)

CONDITIONS = ["clean", "low_light", "over_exposed", "side_light", "gaussian_noise", "salt_pepper", "low_light_noise"]


def lighting_only(img):
    """The frame enhancement WITHOUT noise removal (the earlier version)."""
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (64, 36), interpolation=cv2.INTER_AREA)
    gamma = _gamma_for(float(g.mean()) / 255.0)
    if gamma != 1.0:
        img = cv2.LUT(img, _gamma_lut(gamma))
    if float(g.std()) < 35.0:
        img = clahe_lightness(img, CLAHE_TILES_FRAME)
    return img


def detection_test(lfw: Path, n=300):
    from access_control.face_detection import YuNetDetector
    det = YuNetDetector(config.DETECTOR_MODEL, 0.8)
    rng = random.Random(1)
    files = [sorted(d.glob("*.jpg"))[0] for d in rng.sample(sorted(lfw.iterdir()), n)]
    variants = {"none": lambda x: x, "lighting_only": lighting_only,
                "denoise_and_lighting": lambda x: enhance_frame(x)[0]}
    out = {}
    print(f"\n1. Face detection rate on {n} LFW photos (YuNet, score >= 0.8)")
    print(f"{'condition':16s} {'no enhancement':>15s} {'lighting only':>14s} {'denoise+light':>14s}")
    for kind in CONDITIONS:
        nrng = np.random.default_rng(0)
        imgs = [degrade(cv2.imread(str(f)), kind, nrng) for f in files]
        out[kind] = {v: float(np.mean([len(det.detect(fn(im))) > 0 for im in imgs])) for v, fn in variants.items()}
        print(f"{kind:16s} " + " ".join(f"{out[kind][v] * 100:14.1f}%" for v in variants))
    return out


def access_test(lfw: Path, work: Path):
    config.USERS_DIR = work / "users"
    config.LOG_DIR = work / "logs"
    config.SNAPSHOT_DIR = work / "logs" / "snapshots"
    from access_control.config import Settings
    from access_control.database import FaceDatabase
    from access_control.face_align import align_face
    from access_control.system import AccessControlSystem, FacePipeline, enroll_from_images

    s = Settings.from_model_info()
    rng = random.Random(0)
    people = ["Colin_Powell", "Tony_Blair", "Serena_Williams", "Jennifer_Aniston"]
    probes = {}
    print(f"\n2. Access control, threshold {s.threshold:.3f}: enrol {len(people)} people from 5 photos each")
    for p in people:
        files = sorted((lfw / p).glob("*.jpg"))
        rng.shuffle(files)
        enroll_from_images(s, p.replace("_", " "), files[:5], force=True)
        probes[p.replace("_", " ")] = files[5:35]

    pipe = FacePipeline(s)
    db = FaceDatabase(config.USERS_DIR, pipe.embedder)

    def match(img):
        dets, _ = pipe.detect(img, s.enhance_frames)
        if not dets:
            return None
        return db.match(pipe.embedder.embed([align_face(img, dets[0].landmarks)])[0], s.threshold)

    res = {"threshold": s.threshold}
    nrng = np.random.default_rng(0)
    for cond in ("clean", "low_light_noise"):
        c = {"granted": 0, "refused": 0, "wrong_person": 0, "no_face": 0}
        for name, files in probes.items():
            for f in files:
                img = cv2.imread(str(f))
                m = match(img if cond == "clean" else degrade(img, cond, nrng))
                key = "no_face" if m is None else "granted" if m.name == name else \
                      "refused" if m.name is None else "wrong_person"
                c[key] += 1
        n = sum(c.values())
        res[f"genuine_{cond}"] = {k: v / n for k, v in c.items()} | {"photos": n}
        print(f"   enrolled people, {cond:15s}: {n} photos, granted {c['granted'] / n * 100:.1f}%, "
              f"refused {c['refused'] / n * 100:.1f}%, no face {c['no_face']}, WRONG person {c['wrong_person']}")

    others = [d for d in sorted(lfw.iterdir()) if d.name not in people]
    strangers = [sorted(d.glob("*.jpg"))[0] for d in rng.sample(others, 300)]
    scores, accepted = [], 0
    for f in strangers:
        m = match(cv2.imread(str(f)))
        if m is not None:
            scores.append(m.score)
            accepted += m.name is not None
    res["strangers"] = {"faces": len(scores), "accepted": accepted, "max_score": float(np.max(scores)),
                        "median_score": float(np.median(scores))}
    print(f"   strangers: {accepted} of {len(scores)} let in; highest similarity {np.max(scores):.3f}")

    # ------------------------------------------------------------------ live loop
    acs = AccessControlSystem(s)

    def clip(path, n, cond=None):
        img = cv2.imread(str(path))
        frames = []
        for _ in range(n):
            canvas = np.full((720, 1280, 3), 40, np.uint8)
            canvas[220:470, 515:765] = img
            if cond:
                canvas = degrade(canvas, cond, nrng)
            frames.append(np.clip(canvas + nrng.normal(0, 3, canvas.shape), 0, 255).astype(np.uint8))
        return frames

    blank = [np.full((720, 1280, 3), 40, np.uint8)] * 20
    seq = (clip(probes["Tony Blair"][0], 15) + blank + clip(strangers[5], 15) + blank
           + clip(probes["Serena Williams"][1], 20, "low_light"))
    print("\n3. Live loop: Tony Blair -> stranger -> Serena Williams in a dark room")
    t = time.perf_counter()
    for i, f in enumerate(seq, 1):
        acs.process(f, i)
    ms = (time.perf_counter() - t) / len(seq) * 1000
    events = [(e[1], e[2]) for e in
              (line.split(",") for line in (config.LOG_DIR / "access_log.csv").read_text().splitlines()[1:])]
    print(f"   events: {events}\n   {ms:.1f} ms per frame on this CPU")
    res["live_loop"] = {"events": events, "ms_per_frame": ms}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lfw", required=True, help="folder of the downloaded jessicali9530/lfw-dataset")
    ap.add_argument("--out", default=str(ROOT / "results" / "robustness_test.json"))
    a = ap.parse_args()
    lfw = next(p.parent for p in Path(a.lfw).rglob("Aaron_Peirsol"))
    work = Path(tempfile.mkdtemp(prefix="face_access_test_"))
    try:
        results = {"detection_rate": detection_test(lfw), "access": access_test(lfw, work)}
    finally:
        shutil.rmtree(work, ignore_errors=True)
    Path(a.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nwritten", a.out)


if __name__ == "__main__":
    main()
