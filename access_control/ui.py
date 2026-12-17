"""Drawing helpers for the live window: video with face boxes + a side panel."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .tracker import DENIED, GRANTED, PENDING

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (80, 200, 60)
RED = (60, 60, 230)
YELLOW = (0, 200, 255)
GREY = (160, 160, 160)
WHITE = (240, 240, 240)
PANEL_BG = (32, 30, 28)

VIDEO_W, VIDEO_H = 960, 540
PANEL_W = 340


def _text(img, s, org, scale=0.5, color=WHITE, thick=1):
    # no black outline: OpenCV 5 renders thick and thin text with different
    # spacing, so an outline shows up as a ghost copy. The panel is dark anyway.
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def track_style(track, votes_to_grant):
    if track.quality_msg and track.state == PENDING:
        return GREY, track.quality_msg
    if track.state == GRANTED:
        return GREEN, f"{track.name}  {track.similarity:.2f}"
    if track.state == DENIED:
        return RED, (track.note if track.note else f"Unknown  {track.similarity:.2f}")
    n = 0
    if track.votes:
        last = list(track.votes)[-5:]
        names = [v.name for v in last if v.name]
        n = max((names.count(x) for x in set(names)), default=0)
    return YELLOW, f"Verifying {n}/{votes_to_grant}"


def draw_video(frame, tracks, votes_to_grant):
    h, w = frame.shape[:2]
    s = VIDEO_W / w
    view = cv2.resize(frame, (VIDEO_W, int(round(h * s))))
    if view.shape[0] != VIDEO_H:
        pad = np.zeros((VIDEO_H, VIDEO_W, 3), np.uint8)
        y0 = max(0, (VIDEO_H - view.shape[0]) // 2)
        pad[y0:y0 + min(VIDEO_H, view.shape[0])] = view[:VIDEO_H]
        view, yoff = pad, y0
    else:
        yoff = 0
    for t in tracks:
        color, label = track_style(t, votes_to_grant)
        x1, y1, x2, y2 = (t.box * s).astype(int)
        y1 += yoff
        y2 += yoff
        cv2.rectangle(view, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        for (lx, ly) in t.landmarks * s:
            cv2.circle(view, (int(lx), int(ly) + yoff), 2, color, -1, cv2.LINE_AA)
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.6, 2)
        ty = y1 - 8 if y1 - th - 12 > 0 else y2 + th + 8
        cv2.rectangle(view, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
        cv2.putText(view, label, (x1 + 4, ty), FONT, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return view


def _thumb(img, size=72):
    if img is None:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def draw_panel(state: dict):
    p = np.full((VIDEO_H, PANEL_W, 3), PANEL_BG, np.uint8)
    y = 30
    _text(p, "FACE ACCESS CONTROL", (14, y), 0.65, WHITE, 2)
    y += 16

    # door status
    now = time.time()
    l3 = ""
    granted, denied = now < state.get("door_open_until", 0), now < state.get("denied_until", 0)
    if granted and denied:   # show whichever decision is the most recent
        granted = state.get("granted_at", 0) > state.get("denied_at", 0)
    if granted:
        col, l1, l2 = GREEN, "ACCESS GRANTED", f"Welcome, {state.get('door_name', '')}"
        l3 = state.get("door_info", "")
    elif denied:
        col, l1, l2 = RED, "ACCESS DENIED", state.get("denied_reason") or "Unknown person"
        if " - " in l2:                       # "Name - access expired on ..." on two lines
            l2, l3 = l2.split(" - ", 1)
    else:
        col, l1, l2 = (70, 70, 70), "DOOR LOCKED", "Look at the camera"
    cv2.rectangle(p, (12, y), (PANEL_W - 12, y + 84), col, -1)
    _text(p, l1, (24, y + 30), 0.75, WHITE, 2)
    _text(p, l2[:30], (24, y + 54), 0.5, WHITE, 1)
    _text(p, l3[:38], (24, y + 74), 0.42, WHITE, 1)
    y += 104

    # stats
    for line in [
        f"Enrolled users : {state['n_users']}",
        f"Threshold      : {state['threshold']:.3f}   (+/- to change)",
        f"FPS            : {state['fps']:.1f}",
        f"Frame lighting : {state['frame_info'].split(' | ')[0]}",
        f"Frame denoise  : {(state['frame_info'].split(' | ') + [''])[1]}",
        f"Face preprocess: {'ON' if state['preprocess'] else 'OFF'}",
    ]:
        _text(p, line, (14, y), 0.45, GREY)
        y += 20

    # preprocessing stages of the main face
    pre = state.get("preview")
    if state.get("show_steps") and pre is not None and pre.steps:
        y += 6
        _text(p, "Preprocessing (largest face)", (14, y), 0.5, WHITE, 1)
        y += 8
        keys = [("input", "aligned"), ("denoise", "denoise"), ("gamma", "gamma"), ("clahe", "CLAHE")]
        x = 12
        for k, lab in keys:
            p[y:y + 72, x:x + 72] = _thumb(pre.steps.get(k))
            _text(p, lab, (x + 2, y + 86), 0.4, GREY)
            x += 80
        y += 100
        _text(p, f"noise sigma {pre.noise_sigma:.1f}  gamma {pre.gamma:.2f}", (14, y), 0.42, GREY)
        y += 16
        flags = [f for f, on in (("median", pre.median_applied), ("bilateral", pre.bilateral_applied)) if on]
        _text(p, "filters: " + (", ".join(flags) if flags else "none needed"), (14, y), 0.42, GREY)
        y += 10

    # recent events
    y += 22
    _text(p, "Recent events", (14, y), 0.5, WHITE, 1)
    y += 20
    room = max(0, (VIDEO_H - 30 - y) // 18)      # as many events as fit above the key help
    for (t, ev, name, sim) in list(state.get("events", []))[:min(6, room)]:
        col = GREEN if ev == "GRANTED" else RED
        _text(p, f"{t}  {ev:7s}  {name[:16]}  {sim:.2f}", (14, y), 0.42, col)
        y += 18

    _text(p, "Q quit  P stages  E enhance  S snap", (14, VIDEO_H - 12), 0.42, GREY)
    return p


def compose(frame, tracks, state, votes_to_grant):
    return np.hstack([draw_video(frame, tracks, votes_to_grant), draw_panel(state)])
