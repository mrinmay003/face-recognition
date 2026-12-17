"""
Calibrate the access-control threshold of the deployed model on LFW.

Why this is needed
------------------
The LFW benchmark compares ONE pair of photos at a time. A door camera
compares every face with ALL enrolled users and takes the best match, so a
stranger only has to resemble one of them. A threshold that gives 0.1 % false
accepts on LFW pairs therefore lets far more strangers in at a door with
many users. This script reproduces the door situation (open-set
identification) with exactly what app.py uses - the ONNX model, the face
preprocessing, flip-test and mean templates of 3 enrolment photos - and picks
the lowest threshold that keeps the stranger acceptance rate under a target.

Usage
-----
    python -m kaggle datasets download jessicali9530/lfw-dataset -p <dir> --unzip
    python tools/calibrate_threshold.py --lfw <dir>            # report only
    python tools/calibrate_threshold.py --lfw <dir> --write    # also update
                                                    # models/model_info.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from access_control import config  # noqa: E402
from access_control.recognizer import FaceEmbedder  # noqa: E402

GALLERY_SIZES = (5, 20, 100)
THRESHOLDS = np.round(np.arange(0.0, 1.0001, 0.0025), 4)


# ----------------------------------------------------------------- data
def load_lfw_faces(lfw_dir: Path, cache: Path):
    """Detect + align every LFW image once (same code as the Kaggle notebook)."""
    if not (cache / "lfw_faces.npy").exists():
        sys.path.insert(0, str(ROOT / "access_control"))   # prepare_data imports face_align / face_detection
        sys.path.insert(0, str(ROOT / "kaggle" / "src"))
        from prepare_data import prepare_lfw
        prepare_lfw(str(lfw_dir), str(cache), str(config.DETECTOR_MODEL), threads=8)
    faces = np.load(cache / "lfw_faces.npy")
    meta = dict(np.load(cache / "lfw_meta.npz"))
    return faces, meta


def embed_all(embedder: FaceEmbedder, faces: np.ndarray, cache: Path, batch: int = 64) -> np.ndarray:
    path = cache / "lfw_embeddings.npz"
    if path.exists():
        z = np.load(path)
        if str(z["model_id"]) == embedder.model_id and bool(z["pre"]) == embedder.use_preprocessing:
            return z["emb"]
    t0 = time.time()
    out = []
    for i in range(0, len(faces), batch):
        out.append(embedder.embed(list(faces[i:i + batch])))
        if (i // batch) % 40 == 0:
            done = i + len(out[-1])
            print(f"  embedded {done}/{len(faces)}  ({done / (time.time() - t0):.0f} faces/s)", flush=True)
    emb = np.concatenate(out)
    np.savez(path, emb=emb, model_id=embedder.model_id, pre=embedder.use_preprocessing)
    print(f"  embeddings done in {time.time() - t0:.0f}s")
    return emb


# ----------------------------------------------------------------- LFW verification
def lfw_report(emb, meta):
    s = np.sum(emb[meta["idx1"]] * emb[meta["idx2"]], axis=1)
    same, folds = meta["issame"].astype(bool), meta["folds"]
    grid = np.arange(-1, 1, 0.0025)
    accs = []
    for k in range(10):
        tr, te = folds != k, folds == k
        acc_tr = ((s[tr][None, :] > grid[:, None]) == same[tr][None, :]).mean(1)
        t = grid[int(np.argmax(acc_tr))]
        accs.append(((s[te] > t) == same[te]).mean())
    imp = np.sort(s[~same])[::-1]
    t_1e3 = imp[int(len(imp) * 1e-3)]
    return {"accuracy": float(np.mean(accs)), "accuracy_std": float(np.std(accs)),
            "tar_at_far_1e-3": float(np.mean(s[same] > t_1e3)), "threshold_far_1e-3": float(t_1e3)}


# ----------------------------------------------------------------- door simulation
def open_set(emb, names, gallery_size, n_enrol=3, n_impostors=2000, trials=10, seed=0):
    """Enrol `gallery_size` people with 3 photos each (mean template, as in
    database.py), then present their other photos (genuine) and photos of
    people who are not enrolled (strangers). Returns per-threshold FAR/FRR."""
    rng = np.random.default_rng(seed)
    names = np.asarray(names)
    uniq, counts = np.unique(names, return_counts=True)
    eligible = uniq[counts >= n_enrol + 1]
    gen_s, gen_ok, imp_s = [], [], []
    for _ in range(trials):
        gallery = rng.choice(eligible, min(gallery_size, len(eligible)), replace=False)
        templates, probes, labels = [], [], []
        for gi, person in enumerate(gallery):
            idx = rng.permutation(np.where(names == person)[0])
            t = emb[idx[:n_enrol]].mean(0)
            templates.append(t / np.linalg.norm(t))
            probes += list(idx[n_enrol:])
            labels += [gi] * (len(idx) - n_enrol)
        T = np.stack(templates)
        others = np.where(~np.isin(names, gallery))[0]
        strangers = rng.choice(others, min(n_impostors, len(others)), replace=False)
        sg = emb[probes] @ T.T
        gen_s.append(sg.max(1))
        gen_ok.append(sg.argmax(1) == np.array(labels))
        imp_s.append((emb[strangers] @ T.T).max(1))
    gen_s, gen_ok, imp_s = map(np.concatenate, (gen_s, gen_ok, imp_s))
    far = (imp_s[None, :] >= THRESHOLDS[:, None]).mean(1)
    # an enrolled person is refused if the best score is too low OR the best match is someone else
    frr = 1 - ((gen_s[None, :] >= THRESHOLDS[:, None]) & gen_ok[None, :]).mean(1)
    return {"far": far, "frr": frr, "rank1": float(gen_ok.mean()),
            "genuine": int(len(gen_s)), "impostor": int(len(imp_s))}


def at(curve, t):
    i = int(np.argmin(np.abs(THRESHOLDS - t)))
    return float(curve["far"][i]), float(curve["frr"][i])


def plot(curves, old_t, new_t, target_far, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    styles = {5: ":", 20: "--", 100: "-"}
    for g, c in curves.items():
        ax.plot(THRESHOLDS, c["far"] * 100, styles.get(g, "-"), color="#e76f51",
                label=f"FAR - stranger let in ({g} enrolled)")
        ax.plot(THRESHOLDS, c["frr"] * 100, styles.get(g, "-"), color="#2a9d8f",
                label=f"FRR - enrolled person refused ({g} enrolled)")
    ax.axvline(old_t, color="gray", ls="-.", lw=1, label=f"LFW pair threshold {old_t:.3f} (too low)")
    ax.axvline(new_t, color="k", ls="--", lw=1.5,
               label=f"deployed threshold {new_t:.3f} (FAR {target_far * 100:g}% @100)")
    ax.set_xlim(0.2, 0.9)
    ax.set_xlabel("cosine similarity threshold")
    ax.set_ylabel("rate per single frame (%)")
    ax.set_title("Access-control simulation on LFW (3 enrolment photos per person)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="center right")
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lfw", required=True, help="folder of the downloaded jessicali9530/lfw-dataset")
    ap.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "face_access_lfw_eval"),
                    help="work folder for aligned faces + embeddings (~550 MB)")
    ap.add_argument("--model", default=str(config.RECOGNIZER_MODEL))
    ap.add_argument("--target-far", type=float, default=0.01,
                    help="max share of strangers accepted per frame with 100 enrolled people")
    ap.add_argument("--write", action="store_true", help="update models/model_info.json and results/")
    a = ap.parse_args()

    info = config.load_model_info()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    faces, meta = load_lfw_faces(Path(a.lfw), cache)
    embedder = FaceEmbedder(a.model, use_preprocessing=info.get("preprocess_face", True), flip_test=True)
    print(f"model {embedder.model_id}  preprocessing={embedder.use_preprocessing}  backend={embedder.backend}")
    emb = embed_all(embedder, faces, cache)

    lfw = lfw_report(emb, meta)
    print(f"\nLFW 6000 pairs (deployed ONNX, local CPU): accuracy {lfw['accuracy'] * 100:.2f}% "
          f"+- {lfw['accuracy_std'] * 100:.2f}   TAR@FAR=0.1% {lfw['tar_at_far_1e-3'] * 100:.1f}%")

    curves = {g: open_set(emb, meta["names"], g) for g in GALLERY_SIZES}
    big = curves[max(GALLERY_SIZES)]
    ok = np.where(big["far"] <= a.target_far)[0]
    new_t = float(THRESHOLDS[ok[0]])
    old_t = float(info.get("thresholds", {}).get("far_1e-3", lfw["threshold_far_1e-3"]))

    print(f"\nDoor simulation, single frame (rank-1 identification {big['rank1'] * 100:.2f}% with 100 enrolled)")
    print(f"{'threshold':>10} " + " ".join(f"{'FAR@' + str(g):>9} {'FRR@' + str(g):>9}" for g in GALLERY_SIZES))
    for t in sorted({0.40, 0.45, 0.50, 0.55, 0.60, round(old_t, 4), new_t}):
        print(f"{t:10.3f} " + " ".join(f"{at(c, t)[0] * 100:8.2f}% {at(c, t)[1] * 100:8.2f}%"
                                       for c in curves.values()))
    print(f"\n-> lowest threshold with FAR <= {a.target_far * 100:g}% at 100 enrolled people: {new_t:.3f}")

    if a.write:
        sim = {"target_far_per_frame": a.target_far, "enrol_images_per_person": 3, "trials": 10,
               "threshold": new_t, "previous_threshold_lfw_pairs": old_t,
               "rank1_identification_100": big["rank1"]}
        for g, c in curves.items():
            far, frr = at(c, new_t)
            far_old, frr_old = at(c, old_t)
            sim[f"gallery_{g}"] = {"far": far, "frr": frr, "far_at_previous": far_old,
                                   "frr_at_previous": frr_old, "genuine_attempts": c["genuine"],
                                   "impostor_attempts": c["impostor"]}
        info.setdefault("thresholds", {})[f"open_set_far_{a.target_far:g}"] = new_t
        info["recommended_threshold"] = new_t
        info["threshold_note"] = ("Chosen on LFW by simulating a door with 100 enrolled people: lowest "
                                  f"threshold with <= {a.target_far * 100:g}% strangers accepted per frame "
                                  "(tools/calibrate_threshold.py).")
        info["open_set_calibration"] = sim
        for p in (config.MODEL_INFO, ROOT / "results" / "model_info.json"):
            p.write_text(json.dumps(info, indent=2), encoding="utf-8")
        mpath = ROOT / "results" / "metrics.json"
        if mpath.exists():
            metrics = json.loads(mpath.read_text(encoding="utf-8"))
            metrics["open_set_calibrated"] = sim
            metrics["lfw_local_onnx_check"] = lfw
            mpath.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        plot(curves, old_t, new_t, a.target_far, ROOT / "results" / "access_control_far_frr.png")
        print(f"updated {config.MODEL_INFO}, results/metrics.json and results/access_control_far_frr.png")


if __name__ == "__main__":
    main()
