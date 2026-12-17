"""
Build aligned 112x112 face caches from the Kaggle datasets.

CelebA (training, 10,177 identities / 202,599 images)
    jessicali9530/celeba-dataset  -> img_align_celeba + list_landmarks_align_celeba.csv
    kymo9890/identity-celeba      -> identity_CelebA.txt (person id of every image)
    Faces are aligned with the 5 landmarks shipped with CelebA and stored as
    JPEG bytes in one flat binary file (+ an index), which every DataLoader
    worker memory-maps instead of opening 200k small files.

LFW (testing, 13,233 images / 5,749 people)
    jessicali9530/lfw-dataset     -> lfw-deepfunneled + pairs.csv (6,000 pairs)
    Landmarks come from our own YuNet detector, i.e. exactly the same
    detect -> align path the live system uses.

Kaggle serves dataset files from network storage, so every file read has a
high latency (~70 ms). Files are therefore read by many threads at once.
Threads (not processes) are used on purpose: OpenCV releases the GIL, and
forking a process that already used OpenCV can deadlock its children.
"""
import argparse
import csv
import os
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

cv2.setNumThreads(1)   # parallelism comes from our reader threads

from face_align import align_face, order_landmarks  # noqa: E402
from face_detection import YuNetDetector  # noqa: E402

CHUNK = 5000


def find_path(root, test, max_depth=7):
    """Breadth-first search for the first directory where test(dir) returns a path.
    Shallow and cheap: every directory listing is a slow network call on Kaggle,
    so all directories of a level are tested before any of them is listed, and
    huge image folders are never descended into."""
    frontier = [root]
    for _ in range(max_depth):
        for d in frontier:
            hit = test(d)
            if hit:
                return hit
        nxt = []
        for d in frontier:
            try:
                entries = list(os.scandir(d))
            except OSError:
                continue
            if len(entries) <= 2000:
                nxt += [e.path for e in entries if e.is_dir()]
        frontier = nxt
    raise FileNotFoundError(f"nothing matching under {root}")


def find_file(root, name):
    def test(d):
        p = os.path.join(d, name)
        return p if os.path.isfile(p) else None
    try:
        return find_path(root, test)
    except FileNotFoundError:
        raise FileNotFoundError(f"{name} not found under {root}") from None


def _list_jpgs(person_dir):
    try:
        return sorted(f for f in os.listdir(person_dir) if f.lower().endswith(".jpg"))
    except OSError:   # not a directory
        return []


def _read_bytes(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _decode(data):
    if data is None:
        return None
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


# ----------------------------------------------------------------------------
# CelebA
# ----------------------------------------------------------------------------
def _align_one(img_dir, job):
    fname, lm = job
    img = _decode(_read_bytes(os.path.join(img_dir, fname)))
    if img is None:
        return None
    face = align_face(img, lm)
    ok, buf = cv2.imencode(".jpg", face, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return buf.tobytes() if ok else None


def prepare_celeba(input_root, out_dir, threads=32, limit=None):
    t0 = time.time()
    img_dir = os.path.dirname(find_file(input_root, "000001.jpg"))
    ident_path = find_file(input_root, "identity_CelebA.txt")
    lm_path = find_file(input_root, "list_landmarks_align_celeba.csv")
    print("CelebA images   :", img_dir)
    print("identity file   :", ident_path)
    print("landmarks file  :", lm_path)

    ident = {}
    with open(ident_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2:
                ident[parts[0]] = int(parts[1])

    jobs, labels = [], []
    with open(lm_path) as f:
        reader = csv.reader(f)
        header = next(reader)
        assert header[0] == "image_id" and header[1] == "lefteye_x", header
        for row in reader:
            fname = row[0]
            if fname not in ident:
                continue
            lm = order_landmarks(np.array(row[1:11], np.float32).reshape(5, 2))
            jobs.append((fname, lm))
            labels.append(ident[fname])
    if limit:
        jobs, labels = jobs[:limit], labels[:limit]

    uniq = {v: i for i, v in enumerate(sorted(set(labels)))}
    labels = np.array([uniq[v] for v in labels], np.int64)
    print(f"{len(jobs)} images, {len(uniq)} identities -> aligning ...")

    os.makedirs(out_dir, exist_ok=True)
    bin_path = os.path.join(out_dir, "celeba_faces.bin")
    offsets = np.zeros(len(jobs), np.int64)
    lengths = np.zeros(len(jobs), np.int64)
    keep = np.ones(len(jobs), bool)
    pos = 0
    with open(bin_path, "wb") as fout, ThreadPoolExecutor(max(1, threads)) as ex:
        for c0 in range(0, len(jobs), CHUNK):
            chunk = jobs[c0:c0 + CHUNK]
            for i, b in enumerate(ex.map(lambda j: _align_one(img_dir, j), chunk), start=c0):
                if b is None:
                    keep[i] = False
                    continue
                fout.write(b)
                offsets[i], lengths[i] = pos, len(b)
                pos += len(b)
            done = min(c0 + CHUNK, len(jobs))
            if c0 == 0 or done % 25000 < CHUNK or done == len(jobs):
                rate = done / max(time.time() - t0, 1e-6)
                print(f"  {done}/{len(jobs)}  ({time.time() - t0:.0f}s, {rate:.0f} img/s)", flush=True)

    # drop unreadable images and re-index labels so they are contiguous
    labels = labels[keep]
    uniq2 = {v: i for i, v in enumerate(np.unique(labels))}
    labels = np.array([uniq2[v] for v in labels], np.int64)
    np.savez(os.path.join(out_dir, "celeba_index.npz"),
             offsets=offsets[keep], lengths=lengths[keep], labels=labels,
             num_classes=np.int64(len(uniq2)))
    print(f"CelebA cache: {keep.sum()} faces, {len(uniq2)} classes, "
          f"{pos / 1e9:.2f} GB, {time.time() - t0:.0f}s")
    return bin_path


# ----------------------------------------------------------------------------
# LFW
# ----------------------------------------------------------------------------
def _pick_central(dets, w, h):
    if not dets:
        return None
    c = np.array([w / 2, h / 2])
    return min(dets, key=lambda d: np.linalg.norm((d.box[:2] + d.box[2:]) / 2 - c))


def prepare_lfw(input_root, out_dir, yunet_path, threads=32):
    t0 = time.time()
    pairs_path = find_file(input_root, "pairs.csv")
    lfw_root = find_path(input_root, lambda d: d if os.path.isdir(os.path.join(d, "Aaron_Peirsol")) else None)
    print("LFW images :", lfw_root)
    print("LFW pairs  :", pairs_path)

    people = sorted(os.listdir(lfw_root))
    with ThreadPoolExecutor(max(1, threads)) as ex:
        listings = list(ex.map(_list_jpgs, [os.path.join(lfw_root, p) for p in people]))
    files, names = [], []
    for person, jpgs in zip(people, listings):
        for f in jpgs:
            files.append(f"{person}/{f}")
            names.append(person)
    print(f"{len(files)} images of {len(set(names))} people ({time.time() - t0:.0f}s) -> detecting + aligning ...")

    det = YuNetDetector(yunet_path, score_threshold=0.5)
    faces = np.zeros((len(files), 112, 112, 3), np.uint8)
    landmarks = np.zeros((len(files), 5, 2), np.float32)
    detected = np.zeros(len(files), bool)
    imgs = []
    with ThreadPoolExecutor(max(1, threads)) as ex:   # read all files in parallel (network storage)
        raw = list(ex.map(_read_bytes, [os.path.join(lfw_root, rel) for rel in files]))
    print(f"  read {len(raw)} files in {time.time() - t0:.0f}s", flush=True)
    for i, rel in enumerate(files):
        img = _decode(raw[i])
        raw[i] = None
        h, w = img.shape[:2]
        d = _pick_central(det.detect(img), w, h)
        if d is None:   # retry on an upscaled copy with a lower threshold
            det.set_score_threshold(0.3)
            big = cv2.resize(img, (w * 2, h * 2))
            d = _pick_central(det.detect(big, scale=0.5), w, h)
            det.set_score_threshold(0.5)
        if d is not None:
            landmarks[i] = order_landmarks(d.landmarks)
            detected[i] = True
        imgs.append(img if d is None else None)
        if d is not None:
            faces[i] = align_face(img, landmarks[i])
    # images where no face was found: use the median landmark position
    # (deep-funneled LFW images are roughly centred already)
    med = np.median(landmarks[detected], axis=0)
    for i in np.where(~detected)[0]:
        faces[i] = align_face(imgs[i], med)
    print(f"  detected {detected.sum()}/{len(files)}, fallback {(~detected).sum()}")

    index = {f: i for i, f in enumerate(files)}

    def path(name, n):
        return f"{name}/{name}_{int(n):04d}.jpg"

    idx1, idx2, issame = [], [], []
    with open(pairs_path) as f:
        rows = [r for r in csv.reader(f)][1:]
    for r in rows:
        r = [x.strip() for x in r]
        if len(r) >= 3 and r[2].isdigit() and (len(r) < 4 or r[3] == ""):
            a, b, same = path(r[0], r[1]), path(r[0], r[2]), True
        else:
            a, b, same = path(r[0], r[1]), path(r[2], r[3]), False
        idx1.append(index[a])
        idx2.append(index[b])
        issame.append(same)
    n = len(idx1)
    folds = (np.arange(n) * 10) // n   # pairs.csv lists the 10 folds in order
    issame = np.array(issame)
    print(f"  {n} pairs ({issame.sum()} same / {(~issame).sum()} different)")

    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "lfw_faces.npy"), faces)
    np.savez(os.path.join(out_dir, "lfw_meta.npz"),
             files=np.array(files), names=np.array(names), detected=detected,
             idx1=np.array(idx1), idx2=np.array(idx2), issame=issame, folds=folds)
    print(f"LFW cache done in {time.time() - t0:.0f}s")


def load_lfw(data_dir):
    faces = np.load(os.path.join(data_dir, "lfw_faces.npy"))
    meta = dict(np.load(os.path.join(data_dir, "lfw_meta.npz")))
    return faces, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="/kaggle/input")
    ap.add_argument("--out", default="/tmp/facedata")
    ap.add_argument("--yunet", required=True)
    ap.add_argument("--threads", type=int, default=32, help="parallel file readers")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    prepare_lfw(a.input, a.out, a.yunet, a.threads)
    prepare_celeba(a.input, a.out, a.threads, a.limit)
