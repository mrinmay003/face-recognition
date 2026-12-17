"""
Real-Time Face Detection and Recognition System for Access Control
==================================================================

    python app.py run                              start the live access-control camera
    python app.py enroll --name "Alice"            enrol a person from the webcam
    python app.py enroll --name "Bob" --images photos/bob    enrol from photos
    python app.py users                            list enrolled people
    python app.py remove --name "Alice"            delete a person
    python app.py recognize --image group.jpg      recognise faces in a photo
    python app.py logs                             show the latest access events

Options for run / enroll: --camera 0 (or a video file), --threshold 0.30,
--no-preprocess (turn off lighting correction + noise removal for comparison).
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # hide OpenCV's harmless backend warnings

from access_control import config  # noqa: E402
from access_control.access_log import read_log  # noqa: E402
from access_control.config import Settings  # noqa: E402


def make_settings(a) -> Settings:
    over = {"camera": getattr(a, "camera", None), "threshold": getattr(a, "threshold", None)}
    if getattr(a, "no_preprocess", False):
        over["use_preprocessing"] = False
    if getattr(a, "no_enhance", False):
        over["enhance_frames"] = False
    return Settings.from_model_info(**over)


def cmd_run(a):
    from access_control.system import AccessControlSystem
    AccessControlSystem(make_settings(a)).run()


def cmd_enroll(a):
    from access_control.system import enroll_from_camera, enroll_from_images
    s = make_settings(a)
    if a.images:
        folder = Path(a.images)
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        ok = enroll_from_images(s, a.name, paths, a.role, a.force)
    else:
        ok = enroll_from_camera(s, a.name, a.samples, a.role, a.force)
    sys.exit(0 if ok else 1)


def cmd_users(a):
    from access_control.database import FaceDatabase
    db = FaceDatabase(config.USERS_DIR)
    if not db.users:
        print("No users enrolled.")
        return
    print(f"{'name':24s} {'role':10s} {'faces':>5s}  enrolled")
    for u in db.users.values():
        print(f"{u.name:24s} {u.meta.get('role', ''):10s} {len(u.embeddings):5d}  {u.meta.get('enrolled_at', '')}")


def cmd_remove(a):
    from access_control.database import FaceDatabase
    db = FaceDatabase(config.USERS_DIR)
    print("removed" if db.remove_user(a.name) else f"no user named '{a.name}'")


def cmd_recognize(a):
    from access_control.system import recognize_image
    out = Path(a.out) if a.out else Path(a.image).with_name(Path(a.image).stem + "_result.jpg")
    res = recognize_image(make_settings(a), Path(a.image), out)
    if not res:
        print("no faces found")
    for d, m in res:
        verdict = f"GRANTED  {m.name}" if m.name else "DENIED   unknown"
        print(f"{verdict:30s} similarity {m.score:.3f}  (closest: {m.best_name})  box {d.box.astype(int).tolist()}")
    print("annotated image:", out)


def cmd_logs(a):
    rows = read_log(config.LOG_DIR / "access_log.csv", a.last)
    if not rows:
        print("log is empty")
    for r in rows:
        print(f"{r['timestamp']}  {r['event']:8s} {r['name']:20s} {r['similarity']}  {r['snapshot']}")


def main():
    ap = argparse.ArgumentParser(description="Face recognition access control")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--camera", default=None, help="camera index (0, 1, ...) or a video file")
        p.add_argument("--threshold", type=float, default=None, help="cosine similarity needed to grant access")
        p.add_argument("--no-preprocess", action="store_true", help="disable face lighting correction + noise removal")
        p.add_argument("--no-enhance", action="store_true", help="disable frame enhancement before detection")

    p = sub.add_parser("run", help="live access control")
    common(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("enroll", help="enrol a person")
    common(p)
    p.add_argument("--name", required=True)
    p.add_argument("--role", default="member")
    p.add_argument("--images", default=None, help="folder of photos instead of the webcam")
    p.add_argument("--samples", type=int, default=15)
    p.add_argument("--force", action="store_true", help="enrol even if the face matches another user")
    p.set_defaults(fn=cmd_enroll)

    p = sub.add_parser("users", help="list enrolled people")
    p.set_defaults(fn=cmd_users)

    p = sub.add_parser("remove", help="delete an enrolled person")
    p.add_argument("--name", required=True)
    p.set_defaults(fn=cmd_remove)

    p = sub.add_parser("recognize", help="recognise faces in a still image")
    common(p)
    p.add_argument("--image", required=True)
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_recognize)

    p = sub.add_parser("logs", help="show recent access events")
    p.add_argument("--last", type=int, default=20)
    p.set_defaults(fn=cmd_logs)

    a = ap.parse_args()
    if getattr(a, "camera", None) is not None and str(a.camera).isdigit():
        a.camera = int(a.camera)
    try:
        a.fn(a)
    except (FileNotFoundError, RuntimeError) as e:
        print("ERROR:", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
