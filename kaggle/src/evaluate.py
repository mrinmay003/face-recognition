"""
Final evaluation of the trained models on LFW.

1. LFW verification (standard 6,000 pairs, 10-fold)  -> accuracy, AUC, TAR@FAR
2. Preprocessing ablation under simulated door-camera conditions
   (dark, over-exposed, side light, noise, salt-and-pepper)
3. Open-set access-control simulation: enrol 100 people, then present
   enrolled people (should be granted) and strangers (should be denied)
4. Speed of each pipeline stage on CPU
5. model_info.json with the decision thresholds used by the live system
"""
import argparse
import json
import os
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from face_eval import embed_images, pair_scores, roc, verification_report  # noqa: E402
from model_def import FaceEmbeddingNet  # noqa: E402
from prepare_data import load_lfw  # noqa: E402
from preprocessing import DEGRADATIONS, degrade, preprocess_face  # noqa: E402

PRETTY = {"clean": "Clean", "low_light": "Low light", "over_exposed": "Over-exposed",
          "side_light": "Side light", "gaussian_noise": "Gaussian noise",
          "salt_pepper": "Salt & pepper", "low_light_noise": "Dark + noise"}


def load_model(path, device):
    m = FaceEmbeddingNet(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(device).eval()


def degraded_copy(faces, kind, seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([degrade(f, kind, rng) for f in faces])


def open_set_simulation(emb, names, gallery_size=100, n_enrol=3, n_impostors=2000, trials=10, seed=0):
    """Returns genuine (best-match score, correct-id flag) and impostor best-match scores."""
    rng = np.random.default_rng(seed)
    names = np.asarray(names)
    uniq, counts = np.unique(names, return_counts=True)
    eligible = uniq[counts >= n_enrol + 1]
    gal_size = min(gallery_size, len(eligible))
    gen_s, gen_ok, imp_s = [], [], []
    for _ in range(trials):
        gallery = rng.choice(eligible, gal_size, replace=False)
        gset = set(gallery)
        templates, probe_idx, probe_lab = [], [], []
        for gi, person in enumerate(gallery):
            idx = rng.permutation(np.where(names == person)[0])
            t = emb[idx[:n_enrol]].mean(0)
            templates.append(t / np.linalg.norm(t))
            probe_idx += list(idx[n_enrol:])
            probe_lab += [gi] * len(idx[n_enrol:])
        T = np.stack(templates)
        others = np.where([n not in gset for n in names])[0]
        imp_idx = rng.choice(others, min(n_impostors, len(others)), replace=False)
        sg = emb[probe_idx] @ T.T
        gen_s.append(sg.max(1))
        gen_ok.append(sg.argmax(1) == np.array(probe_lab))
        imp_s.append((emb[imp_idx] @ T.T).max(1))
    return np.concatenate(gen_s), np.concatenate(gen_ok), np.concatenate(imp_s), gal_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/facedata")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--main-run", default="with_preprocessing")
    ap.add_argument("--baseline-run", default="without_preprocessing")
    ap.add_argument("--out", default="results")
    ap.add_argument("--trials", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    faces, meta = load_lfw(args.data)
    idx1, idx2, issame, folds = meta["idx1"], meta["idx2"], meta["issame"], meta["folds"]
    print(f"LFW: {len(faces)} faces, {len(idx1)} pairs, detector found {meta['detected'].mean() * 100:.1f}% of faces")

    runs = {"with_preprocessing": (args.main_run, True), "without_preprocessing": (args.baseline_run, False)}
    models = {}
    for key, (run, _pre) in runs.items():
        p = os.path.join(args.runs, run, "model.pt")
        if os.path.exists(p):
            models[key] = load_model(p, dev)
    print("models:", list(models))
    results = {"lfw": {}, "ablation": {}, "open_set": {}, "timing_ms": {}}

    # ------------------------------------------------------------------ 1. LFW clean
    main_key = "with_preprocessing" if "with_preprocessing" in models else list(models)[0]
    main_pre = runs[main_key][1]
    emb_main = embed_images(models[main_key], faces, main_pre, dev)
    s_main = pair_scores(emb_main, idx1, idx2)
    results["lfw"][main_key] = verification_report(s_main, issame, folds)
    curves = {main_key: roc(s_main, issame)}
    for key, model in models.items():
        if key == main_key:
            continue
        e = embed_images(model, faces, runs[key][1], dev)
        s = pair_scores(e, idx1, idx2)
        results["lfw"][key] = verification_report(s, issame, folds)
        curves[key] = roc(s, issame)
    for k, r in results["lfw"].items():
        print(f"LFW [{k}] acc {r['accuracy'] * 100:.2f}% +- {r['accuracy_std'] * 100:.2f}  AUC {r['auc']:.4f}  "
              f"TAR@FAR=1e-2 {r['tar_at_far_1e-2'] * 100:.1f}%  TAR@FAR=1e-3 {r['tar_at_far_1e-3'] * 100:.1f}%")

    # ROC
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, (fpr, tpr, _thr, auc) in curves.items():
        ax.plot(fpr, tpr, label=f"{k.replace('_', ' ')} (AUC {auc:.4f})")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_xlabel("False accept rate")
    ax.set_ylabel("True accept rate")
    ax.set_title("LFW verification ROC (6,000 pairs)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "lfw_roc.png"), dpi=150)
    plt.close(fig)

    # score distributions
    r = results["lfw"][main_key]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(s_main[issame], bins=80, alpha=0.6, label="same person", color="#2a9d8f")
    ax.hist(s_main[~issame], bins=80, alpha=0.6, label="different people", color="#e76f51")
    ax.axvline(r["threshold_far_1e-3"], color="k", ls="--", label=f"threshold FAR=0.1% ({r['threshold_far_1e-3']:.3f})")
    ax.set_xlabel("cosine similarity")
    ax.set_ylabel("pairs")
    ax.set_title("LFW genuine vs impostor similarity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "lfw_score_distribution.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ 2. Ablation
    # the second image of each pair is degraded (enrolment photo is good, door photo is bad)
    probe_ids = np.unique(idx2)
    for kind in DEGRADATIONS:
        deg = faces.copy()
        deg[probe_ids] = degraded_copy(faces[probe_ids], kind, seed=1)
        results["ablation"][kind] = {}
        for key, model in models.items():
            for test_pre in (True, False):
                e = embed_images(model, deg, test_pre, dev)
                rep = verification_report(pair_scores(e, idx1, idx2), issame, folds)
                results["ablation"][kind][f"{key}|test_pre={test_pre}"] = rep["accuracy"]
        print(f"ablation {kind:16s} " + "  ".join(f"{k}: {v * 100:.2f}" for k, v in results["ablation"][kind].items()))

    # bar chart: deployed system vs no-preprocessing system (each tested the way it was trained)
    sys_keys = [("with_preprocessing|test_pre=True", "With preprocessing (deployed)", "#264653"),
                ("without_preprocessing|test_pre=False", "Without preprocessing", "#e9c46a")]
    sys_keys = [k for k in sys_keys if k[0] in results["ablation"]["clean"]]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(DEGRADATIONS))
    w = 0.8 / max(len(sys_keys), 1)
    for i, (k, label, col) in enumerate(sys_keys):
        vals = [results["ablation"][d][k] * 100 for d in DEGRADATIONS]
        bars = ax.bar(x + (i - (len(sys_keys) - 1) / 2) * w, vals, w, label=label, color=col)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([PRETTY[d] for d in DEGRADATIONS])
    lo = min(results["ablation"][d][k] for d in DEGRADATIONS for k, _, _ in sys_keys) * 100
    ax.set_ylim(max(0, lo - 5), 100)
    ax.set_ylabel("LFW accuracy (%)")
    ax.set_title("Effect of preprocessing under degraded capture conditions")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "preprocessing_ablation.png"), dpi=150)
    plt.close(fig)

    # visual example of the preprocessing pipeline
    sample = faces[probe_ids[np.array([3, 50, 400]) % len(probe_ids)]]
    rows = []
    for kind in ["low_light", "side_light", "gaussian_noise", "salt_pepper", "low_light_noise"]:
        row = []
        for f in sample:
            d = degrade(f, kind, np.random.default_rng(2))
            row += [d, preprocess_face(d).image]
        rows.append(np.hstack(row))
    grid = cv2.cvtColor(np.vstack(rows), cv2.COLOR_BGR2RGB)
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.imshow(grid)
    ax.set_xticks([56 + 112 * i for i in range(6)])
    ax.set_xticklabels(["degraded", "preprocessed"] * 3)
    ax.set_yticks([56 + 112 * i for i in range(5)])
    ax.set_yticklabels([PRETTY[k] for k in ["low_light", "side_light", "gaussian_noise", "salt_pepper", "low_light_noise"]])
    ax.set_title("Lighting correction + noise removal on LFW faces")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "preprocessing_examples.png"), dpi=120)
    plt.close(fig)

    # ------------------------------------------------------------------ 3. Open-set access control
    names = meta["names"]
    gen_s, gen_ok, imp_s, gal = open_set_simulation(emb_main, names, trials=args.trials)
    ths = np.linspace(0, 1, 401)
    far = np.array([np.mean(imp_s > t) for t in ths])
    frr = np.array([np.mean(~((gen_s > t) & gen_ok)) for t in ths])
    i_eer = int(np.argmin(np.abs(far - frr)))
    # A door compares each face with ALL enrolled users, so the LFW pair threshold
    # (one comparison) is too low; use the lowest threshold that keeps the
    # per-frame stranger acceptance rate at <= 1 % with 100 enrolled people.
    deploy_th = float(ths[np.where(far <= 0.01)[0][0]])
    results["open_set"] = {
        "gallery_size": int(gal), "enrol_images_per_person": 3, "trials": args.trials,
        "genuine_attempts": int(len(gen_s)), "impostor_attempts": int(len(imp_s)),
        "rank1_identification": float(gen_ok.mean()),
        "eer": float((far[i_eer] + frr[i_eer]) / 2), "eer_threshold": float(ths[i_eer]),
        "deploy_threshold": deploy_th,
        "far_at_deploy": float(np.mean(imp_s > deploy_th)),
        "frr_at_deploy": float(np.mean(~((gen_s > deploy_th) & gen_ok))),
    }
    o = results["open_set"]
    print(f"open-set ({gal} enrolled): rank-1 {o['rank1_identification'] * 100:.2f}%  EER {o['eer'] * 100:.2f}%  "
          f"@th={deploy_th:.3f}: FAR {o['far_at_deploy'] * 100:.2f}%  FRR {o['frr_at_deploy'] * 100:.2f}%")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(ths, far * 100, label="FAR - stranger let in", color="#e76f51")
    ax.plot(ths, frr * 100, label="FRR - enrolled person refused", color="#2a9d8f")
    ax.axvline(deploy_th, color="k", ls="--", label=f"deployed threshold {deploy_th:.3f}")
    ax.set_xlabel("cosine similarity threshold")
    ax.set_ylabel("rate (%)")
    ax.set_title(f"Access-control simulation ({gal} enrolled people, single frame)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "access_control_far_frr.png"), dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------ 4. Timing (CPU)
    f0 = faces[idx2[0]]
    t = time.perf_counter()
    for _ in range(200):
        preprocess_face(f0)
    results["timing_ms"]["preprocess_face"] = (time.perf_counter() - t) / 200 * 1000
    onnx_path = os.path.join(args.runs, runs[main_key][0], "model.onnx")
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        x = np.ascontiguousarray(f0.transpose(2, 0, 1)[None].astype(np.float32))
        for _ in range(5):
            sess.run(None, {"input": x})
        t = time.perf_counter()
        for _ in range(30):
            sess.run(None, {"input": x})
        results["timing_ms"]["embedding_onnx_cpu"] = (time.perf_counter() - t) / 30 * 1000
    except Exception as ex:  # noqa: BLE001
        print("ONNX timing skipped:", ex)
    print("timing (ms):", {k: round(v, 2) for k, v in results["timing_ms"].items()})

    # ------------------------------------------------------------------ 5. model_info.json
    hist_path = os.path.join(args.runs, runs[main_key][0], "history.json")
    history = json.load(open(hist_path)) if os.path.exists(hist_path) else []
    r = results["lfw"][main_key]
    info = {
        "model_file": "face_recognition_r50_arcface_celeba.onnx",
        "architecture": "ResNet-50 (ImageNet init) + BN-Dropout-FC-BN, 512-d embedding",
        "loss": "ArcFace (s=64, m=0.5)",
        "train_dataset": "CelebA (identity labels), aligned 112x112",
        "test_dataset": "LFW, 6000 pairs, 10-fold",
        "input": "1x3x112x112 float32, BGR, raw 0..255, aligned with ArcFace 5-point template",
        "preprocess_face": main_pre,
        "flip_test": True,
        "epochs": len(history),
        "lfw_accuracy": r["accuracy"], "lfw_accuracy_std": r["accuracy_std"], "lfw_auc": r["auc"],
        "tar_at_far_1e-2": r["tar_at_far_1e-2"], "tar_at_far_1e-3": r["tar_at_far_1e-3"],
        "thresholds": {
            "far_1e-3": r["threshold_far_1e-3"],
            "far_1e-2": r["threshold_far_1e-2"],
            "best_accuracy": r["best_threshold"],
            "open_set_eer": results["open_set"]["eer_threshold"],
            "open_set_far_0.01": results["open_set"]["deploy_threshold"],
        },
        "recommended_threshold": results["open_set"]["deploy_threshold"],
    }
    with open(os.path.join(args.out, "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # training curves
    if history:
        fig, ax1 = plt.subplots(figsize=(7, 4))
        for key, (run, _pre) in runs.items():
            hp = os.path.join(args.runs, run, "history.json")
            if os.path.exists(hp):
                h = json.load(open(hp))
                ax1.plot([e["epoch"] for e in h], [e["lfw_acc"] * 100 for e in h], marker="o", ms=3,
                         label=f"LFW acc - {key.replace('_', ' ')}")
        ax1.set_xlabel("epoch")
        ax1.set_ylabel("LFW accuracy (%)")
        ax2 = ax1.twinx()
        ax2.plot([e["epoch"] for e in history], [e["loss"] for e in history], color="gray", ls=":", label="train loss (main)")
        ax2.set_ylabel("ArcFace loss")
        ax1.grid(alpha=0.3)
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="center right")
        ax1.set_title("Training progress (CelebA -> LFW)")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "training_curves.png"), dpi=150)
        plt.close(fig)
    print("results written to", args.out)


if __name__ == "__main__":
    main()
