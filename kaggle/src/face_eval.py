"""
Evaluation helpers: embeddings, LFW 10-fold verification, ROC, TAR@FAR.
Pure numpy so they run anywhere.
"""
import numpy as np
import torch

from preprocessing import preprocess_face

THRESHOLD_GRID = np.arange(-1.0, 1.0, 0.0025)


def prepare_batch(imgs_uint8, preprocess: bool):
    """(N,112,112,3) uint8 BGR -> list of processed uint8 images."""
    if not preprocess:
        return imgs_uint8
    return np.stack([preprocess_face(im).image for im in imgs_uint8])


@torch.no_grad()
def embed_images(model, imgs_uint8, preprocess: bool, device, batch_size: int = 256, flip: bool = True):
    """Return L2-normalised embeddings (N, D). Flip-test: emb(x) + emb(mirror(x))."""
    model.eval()
    out = []
    for i in range(0, len(imgs_uint8), batch_size):
        chunk = prepare_batch(imgs_uint8[i:i + batch_size], preprocess)
        x = torch.from_numpy(np.ascontiguousarray(chunk.transpose(0, 3, 1, 2))).to(device).float()
        e = model(x)
        if flip:
            e = e + model(torch.flip(x, dims=[3]))
        out.append(torch.nn.functional.normalize(e.float(), dim=1).cpu().numpy())
    return np.concatenate(out, 0)


def pair_scores(emb, idx1, idx2):
    return np.sum(emb[idx1] * emb[idx2], axis=1)


def _best_threshold(scores, issame):
    accs = [np.mean((scores > t) == issame) for t in THRESHOLD_GRID]
    i = int(np.argmax(accs))
    return float(THRESHOLD_GRID[i]), float(accs[i])


def kfold_accuracy(scores, issame, folds):
    """Standard LFW protocol: threshold chosen on 9 folds, tested on the 10th."""
    accs, ths = [], []
    for k in np.unique(folds):
        test = folds == k
        th, _ = _best_threshold(scores[~test], issame[~test])
        accs.append(np.mean((scores[test] > th) == issame[test]))
        ths.append(th)
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(ths))


def roc(scores, issame):
    order = np.argsort(-scores)
    s = scores[order]
    y = issame[order].astype(np.float64)
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    tpr = np.concatenate([[0], tps / max(y.sum(), 1)])
    fpr = np.concatenate([[0], fps / max((1 - y).sum(), 1)])
    thr = np.concatenate([[np.inf], s])
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    return fpr, tpr, thr, auc


def tar_at_far(scores, issame, far):
    """True-accept rate when the threshold is set so the false-accept rate <= far."""
    imp = np.sort(scores[~issame])[::-1]
    gen = scores[issame]
    k = int(np.floor(far * len(imp)))
    th = imp[k] if k < len(imp) else imp[-1]
    th = float(th) + 1e-6
    return float(np.mean(gen > th)), th


def verification_report(scores, issame, folds):
    acc, std, th = kfold_accuracy(scores, issame, folds)
    _, _, _, auc = roc(scores, issame)
    tar2, th2 = tar_at_far(scores, issame, 1e-2)
    tar3, th3 = tar_at_far(scores, issame, 1e-3)
    return {
        "accuracy": acc, "accuracy_std": std, "best_threshold": th, "auc": auc,
        "tar_at_far_1e-2": tar2, "threshold_far_1e-2": th2,
        "tar_at_far_1e-3": tar3, "threshold_far_1e-3": th3,
    }
