"""
Real-Time Face Detection and Recognition System for Access Control
==================================================================
Menu version:   python main.py

  1. Face entry         register a person: their details + live face capture
  2. Check              live access control with the webcam (or check a photo)
  3. Registered people
  4. Remove a person
  5. Access log
  0. Exit

app.py offers the same features as command-line options.
"""
from __future__ import annotations

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # hide OpenCV's harmless backend warnings

import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

from access_control import config  # noqa: E402
from access_control.access_log import read_log  # noqa: E402
from access_control.config import Settings  # noqa: E402
from access_control.database import FaceDatabase, safe_folder  # noqa: E402 

ROLES = ["Student", "Faculty", "Staff", "Visitor", "Admin"]
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
LOG_CSV = config.LOG_DIR / "access_log.csv"
RULE = "-" * 64


# ---------------------------------------------------------------- input helpers
def ask(prompt: str, required: bool = False, default: str = "", check=None, skip_hint: str = "Enter to skip") -> str:
    """Ask until the answer is valid. Enter keeps the [default]; '-' clears it.
    check(answer) returns an error message, or None when the answer is fine."""
    hint = f" [{default}]" if default else (" (required)" if required else f" ({skip_hint})")
    while True:
        ans = input(f"  {prompt}{hint}: ").strip()
        if ans == "-" and not required:
            return ""
        if not ans:
            ans = default
        if not ans:
            if required:
                print("This field is required.")
                continue
            return ""
        err = check(ans) if check else None
        if err:
            print(f"     {err}")
            continue
        return ans


def choose(prompt: str, options: list[str], default: int = 1) -> int:
    for i, o in enumerate(options, 1):
        print(f"       {i}. {o}")
    ans = ask(prompt, default=str(default),
              check=lambda a: None if a.isdigit() and 1 <= int(a) <= len(options)
              else f"Enter a number from 1 to {len(options)}.")
    return int(ans) - 1


def yes(prompt: str, default: bool = True) -> bool:
    ans = input(f"  {prompt} [{'Y/n' if default else 'y/N'}]: ").strip().lower()
    return default if not ans else ans in ("y", "yes")


# ---------------------------------------------------------------- validators
def check_name(a: str):
    if not re.fullmatch(r"[A-Za-z][A-Za-z .'-]{1,39}", a):
        return "Use letters, spaces, . ' or - (2 to 40 characters)."
    return None


def check_id(db: FaceDatabase, owner: str | None):
    def _check(a: str):
        if not re.fullmatch(r"[A-Za-z0-9/_-]{1,20}", a):
            return "Use letters, digits, / _ or - (up to 20 characters)."
        for u in db.users.values():
            if u.name != owner and str(u.meta.get("details", {}).get("id", "")).lower() == a.lower():
                return f"ID {a} already belongs to {u.name}."
        return None
    return _check


def check_phone(a: str):
    return None if re.fullmatch(r"\+?\d{10,13}", re.sub(r"[ -]", "", a)) else "Enter 10 to 13 digits, e.g. 98765 43210."


def check_email(a: str):
    return None if re.fullmatch(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}", a) else "That is not a valid email address."


def check_date(a: str):
    try:
        date.fromisoformat(a)
    except ValueError:
        return "Use the format YYYY-MM-DD, e.g. 2027-06-30."
    return None


def check_folder(a: str):
    p = Path(a.strip('"'))
    if not p.is_dir():
        return "Folder not found."
    if sum(f.suffix.lower() in PHOTO_EXT for f in p.iterdir()) < 3:
        return "The folder needs at least 3 photos (.jpg / .png)."
    return None


# ---------------------------------------------------------------- shared
def settings() -> Settings:
    return Settings.from_model_info()


def load_db() -> FaceDatabase:
    return FaceDatabase(config.USERS_DIR)   # details only; no model needed


def status(db: FaceDatabase, name: str) -> str:
    ok, reason = db.access_status(name)
    return "active" if ok else "EXPIRED"


def show_details(name: str, role: str, d: dict, face: str = "") -> None:
    rows = [("Name", name), ("ID number", d.get("id", "")), ("Role", role),
            ("Department", d.get("department", "")), ("Phone", d.get("phone", "")),
            ("Email", d.get("email", "")), ("Valid until", d.get("valid_until") or "no end date")]
    if face:
        rows.append(("Face", face))
    for k, v in rows:
        print(f"     {k:12s}: {v or '-'}")


# ---------------------------------------------------------------- 1. face entry
def face_entry() -> None:
    print(f"\n{RULE}\n  1. FACE ENTRY - register a person\n{RULE}")
    print("  Enter keeps the value in [brackets], '-' clears an optional field.\n")
    db = load_db()

    name = ask("Full name", required=True, check=check_name)
    name = " ".join(name.split())
    existing = next((u for u in db.users.values() if u.folder.name.lower() == safe_folder(name).lower()), None)
    old, old_role, capture = {}, "", True
    if existing:
        print(f"\n  '{existing.name}' is already registered "
              f"({len(existing.embeddings)} face photos, {existing.meta.get('enrolled_at', '')}).")
        c = choose("What do you want to do",
                   ["Update the details only (keep the face photos)", "Capture the face again and update the details",
                    "Cancel"], 1)
        if c == 2:
            return
        capture = c == 1
        name = existing.name
        old = dict(existing.meta.get("details", {}))
        old_role = existing.meta.get("role", "")
        print()

    details = {"id": ask("ID number (roll no. / employee no.)", required=True, default=old.get("id", ""),
                         check=check_id(db, existing.name if existing else None))}
    role_default = next((i + 1 for i, r in enumerate(ROLES) if r.lower() == old_role.lower()), 1)
    print("  Role:")
    role = ROLES[choose("Choose the role", ROLES, role_default)]
    details["department"] = ask("Department / class", default=old.get("department", ""))
    details["phone"] = re.sub(r"[ -]", "", ask("Phone number", default=old.get("phone", ""), check=check_phone))
    details["email"] = ask("Email", default=old.get("email", ""), check=check_email)
    until_default = old.get("valid_until", "")
    if not until_default and role == "Visitor":
        until_default = date.today().isoformat()          # visitors: a pass for today
    details["valid_until"] = ask("Access valid until (YYYY-MM-DD)", default=until_default, check=check_date,
                                 skip_hint="Enter = no end date")
    if details["valid_until"] and date.fromisoformat(details["valid_until"]) < date.today():
        print(f"     Note: this date has passed - {name} will be recognised but REFUSED (access expired).")
    details = {k: v for k, v in details.items() if v}

    folder, face = None, ""
    if capture:
        print("  Face capture:")
        src = choose("Capture from", ["Webcam - 15 live photos (recommended)", "Photos in a folder"], 1)
        if src == 1:
            folder = Path(ask("Folder with at least 3 photos of the person", required=True,
                              check=check_folder).strip('"'))
            face = f"photos from {folder}"
        else:
            face = "webcam, 15 live photos"

    print(f"\n  Please check:")
    show_details(name, role, details, face or "keep the current face photos")
    if not yes("Save this person?"):
        print("  Not saved.")
        return

    if not capture:
        db.update_details(name, role, details)
        print(f"\n  Details of '{name}' updated.")
        return

    from access_control.system import enroll_from_camera, enroll_from_images
    if folder is None:
        print("\n  A camera window will open. Sit in front of the camera, alone and in good light,")
        print("  and follow the prompts (look straight, turn slightly left / right / up / down).")
        print("  Press Q in the camera window to cancel.")
        input("  Press Enter to start the camera...")
        ok = enroll_from_camera(settings(), name, 15, role, force=False, details=details)
    else:
        paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in PHOTO_EXT)
        ok = enroll_from_images(settings(), name, paths, role, force=False, details=details)
    print(f"\n  '{name}' is registered and can now be checked with option 2." if ok
          else "\n  Face entry was not completed - nothing was saved.")


# ---------------------------------------------------------------- 2. check
def check() -> None:
    print(f"\n{RULE}\n  2. CHECK - access control\n{RULE}")
    db = load_db()
    if not db.users:
        print("  Nobody is registered yet. Use option 1 (Face entry) first.")
        return
    expired = [n for n in db.users if status(db, n) != "active"]
    print(f"  {len(db)} registered people" + (f" ({len(expired)} with expired access)" if expired else "") + ".")
    src = input("  Press Enter to start the webcam, or type the path of a photo to check: ").strip().strip('"')

    if src:
        from access_control.system import recognize_image
        path = Path(src)
        if not path.is_file():
            print("  File not found.")
            return
        out = path.with_name(path.stem + "_checked.jpg")
        res = recognize_image(settings(), path, out)
        if not res:
            print("  No face found in the photo.")
        for d, m in res:
            if m.name is None:
                print(f"  ACCESS DENIED   unknown person          (closest {m.best_name}, similarity {m.score:.2f})")
                continue
            ok, reason = db.access_status(m.name)
            if ok:
                print(f"  ACCESS GRANTED  {m.name}  ({db.summary(m.name)})  similarity {m.score:.2f}")
            else:
                print(f"  ACCESS DENIED   {m.name} - {reason}")
        print(f"  Result image: {out}")
        return

    from access_control.system import AccessControlSystem
    print("\n  The camera window is opening. Look at the camera:")
    print("    yellow box = verifying, green = ACCESS GRANTED, red = ACCESS DENIED")
    print("    keys: Q quit, S screenshot, P preprocessing view, + / - threshold")
    started = time.strftime("%Y-%m-%d %H:%M:%S")
    AccessControlSystem(settings()).run()
    events = [r for r in read_log(LOG_CSV, 10_000) if r["timestamp"] >= started]
    print(f"\n  Session summary: {sum(e['event'] == 'GRANTED' for e in events)} granted, "
          f"{sum(e['event'] == 'DENIED' for e in events)} denied.")
    for e in events[-10:]:
        print(f"    {e['timestamp']}  {e['event']:8s} {e['name']:28s} similarity {e['similarity']}")


# ---------------------------------------------------------------- 3-5
def list_people() -> None:
    print(f"\n{RULE}\n  3. REGISTERED PEOPLE\n{RULE}")
    db = load_db()
    if not db.users:
        print("  Nobody is registered yet.")
        return
    print(f"  {'#':>2}  {'Name':20s} {'ID':12s} {'Role':8s} {'Department':14s} {'Valid until':11s} {'Status':8s} Photos")
    for i, u in enumerate(db.users.values(), 1):
        d = u.meta.get("details", {})
        print(f"  {i:>2}  {u.name[:20]:20s} {d.get('id', '-')[:12]:12s} {u.meta.get('role', '')[:8]:8s} "
              f"{d.get('department', '-')[:14]:14s} {d.get('valid_until', '-'):11s} {status(db, u.name):8s} "
              f"{len(u.embeddings)}")
    print("\n  Full details:")
    for u in db.users.values():
        d = u.meta.get("details", {})
        extra = ", ".join(x for x in (d.get("phone", ""), d.get("email", "")) if x)
        print(f"   - {u.name}: registered {u.meta.get('enrolled_at', '')}" + (f", {extra}" if extra else ""))


def remove_person() -> None:
    print(f"\n{RULE}\n  4. REMOVE A PERSON\n{RULE}")
    db = load_db()
    names = list(db.users)
    if not names:
        print("  Nobody is registered.")
        return
    i = choose("Who should be removed", names + ["Cancel"], len(names) + 1)
    if i == len(names):
        return
    if yes(f"Delete '{names[i]}' and their face photos?", default=False):
        db.remove_user(names[i])
        print(f"  '{names[i]}' removed.")


def show_log() -> None:
    print(f"\n{RULE}\n  5. ACCESS LOG (latest 15)\n{RULE}")
    rows = read_log(LOG_CSV, 15)
    if not rows:
        print("  No access events yet.")
        return
    for r in rows:
        print(f"  {r['timestamp']}  {r['event']:8s} {r['name']:30s} similarity {r['similarity']}")
    print(f"\n  Full log: {LOG_CSV}   snapshots: {config.SNAPSHOT_DIR}")


# ---------------------------------------------------------------- menu
MENU = [("Face entry  (register a person)", face_entry),
        ("Check       (live access control)", check),
        ("Registered people", list_people),
        ("Remove a person", remove_person),
        ("Access log", show_log)]


def main() -> None:
    if not config.RECOGNIZER_MODEL.exists():
        print(f"Recognition model missing: {config.RECOGNIZER_MODEL}")
        sys.exit(1)
    while True:
        print(f"\n{'=' * 64}\n  FACE RECOGNITION ACCESS CONTROL\n{'=' * 64}")
        for i, (label, _) in enumerate(MENU, 1):
            print(f"  {i}. {label}")
        print("  0. Exit")
        try:
            c = input("\n  Choose an option: ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if c == "0":
            return
        if not (c.isdigit() and 1 <= int(c) <= len(MENU)):
            print("  Please enter a number from the menu.")
            continue
        try:
            MENU[int(c) - 1][1]()
        except (KeyboardInterrupt, EOFError):
            print("\n  Cancelled.")
        except (FileNotFoundError, RuntimeError, ValueError) as e:
            print(f"  ERROR: {e}")


if __name__ == "__main__":
    main()
