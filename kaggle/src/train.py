"""
Train the face-embedding network on CelebA with ArcFace loss.

    python train.py --data /tmp/facedata --out runs/with_preprocessing --preprocess 1

--preprocess 1 : every training face goes through preprocessing.preprocess_face
                 (lighting correction + noise removal) - the deployed setting.
--preprocess 0 : same everything, but no preprocessing (ablation baseline).

Both runs use the same augmentation, which simulates the conditions at a
door camera: dark rooms, over-exposure, side lighting, sensor noise,
salt-and-pepper noise, blur, low resolution and JPEG artefacts.
"""
import argparse
import json
import math
import os
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from face_eval import embed_images, pair_scores, verification_report
from model_def import ArcFaceHead, FaceEmbeddingNet
from prepare_data import load_lfw
from preprocessing import preprocess_face


# ----------------------------------------------------------------------------
# Augmentation
# ----------------------------------------------------------------------------
def augment(img):
    r = np.random.random
    if r() < 0.5:
        img = img[:, ::-1]
    if r() < 0.5:   # small misalignment, as a real detector would produce
        M = cv2.getRotationMatrix2D((56, 56), np.random.uniform(-8, 8), np.random.uniform(0.93, 1.07))
        M[:, 2] += np.random.uniform(-4, 4, 2)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (112, 112), borderMode=cv2.BORDER_CONSTANT)
    if r() < 0.15:  # low resolution (person far from the camera)
        s = np.random.randint(28, 80)
        img = cv2.resize(cv2.resize(np.ascontiguousarray(img), (s, s), interpolation=cv2.INTER_AREA),
                         (112, 112), interpolation=cv2.INTER_LINEAR)
    if r() < 0.10:  # grey / IR camera
        g = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2GRAY)
        img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

    x = img.astype(np.float32)
    p = r()
    if p < 0.25:      # brightness / contrast
        x = x * np.random.uniform(0.5, 1.5) + np.random.uniform(-50, 50)
    elif p < 0.45:    # exposure (gamma) - darker or brighter
        x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0, np.random.uniform(0.4, 2.8))
    elif p < 0.55:    # side / top lighting
        lo, hi = np.random.uniform(0.25, 0.7), np.random.uniform(1.0, 1.4)
        ramp = np.linspace(lo, hi, 112, dtype=np.float32)
        if r() < 0.5:
            ramp = ramp[::-1]
        x = x * (ramp[None, :, None] if r() < 0.7 else ramp[:, None, None])
    elif p < 0.65:    # dark room: dim + sensor noise
        x = 255.0 * np.power(np.clip(x, 0, 255) / 255.0, np.random.uniform(1.2, 1.8)) * np.random.uniform(0.2, 0.5)
        x += np.random.normal(0, np.random.uniform(2, 8), x.shape)

    q = r()
    if q < 0.20:
        x += np.random.normal(0, np.random.uniform(3, 25), x.shape)
    img = np.clip(x, 0, 255).astype(np.uint8)
    if 0.20 <= q < 0.25:   # salt-and-pepper
        amount = np.random.uniform(0.005, 0.04)
        m = np.random.random(img.shape[:2])
        img[m < amount / 2] = 0
        img[m > 1 - amount / 2] = 255
    if r() < 0.10:
        k = 3 if r() < 0.6 else 5
        img = cv2.GaussianBlur(img, (k, k), 0)
    if r() < 0.20:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(np.random.randint(30, 90))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return np.ascontiguousarray(img)


class CelebAFaces(Dataset):
    def __init__(self, data_dir, preprocess: bool):
        idx = np.load(os.path.join(data_dir, "celeba_index.npz"))
        self.offsets, self.lengths, self.labels = idx["offsets"], idx["lengths"], idx["labels"]
        self.num_classes = int(idx["num_classes"])
        self.bin_path = os.path.join(data_dir, "celeba_faces.bin")
        self.preprocess = preprocess
        self._blob = None

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        if self._blob is None:
            self._blob = np.memmap(self.bin_path, dtype=np.uint8, mode="r")
        o, n = self.offsets[i], self.lengths[i]
        img = cv2.imdecode(np.asarray(self._blob[o:o + n]), cv2.IMREAD_COLOR)
        img = augment(img)
        if self.preprocess:
            img = preprocess_face(img).image
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), int(self.labels[i])


def worker_init(_):
    cv2.setNumThreads(1)
    np.random.seed(torch.initial_seed() % (2 ** 32))


# ----------------------------------------------------------------------------
# ONNX export
# ----------------------------------------------------------------------------
def export_onnx(model, path):
    model = model.eval().cpu().float().to(memory_format=torch.contiguous_format)
    dummy = torch.rand(2, 3, 112, 112) * 255.0
    kw = dict(input_names=["input"], output_names=["embedding"], opset_version=17,
              dynamic_axes={"input": {0: "batch"}, "embedding": {0: "batch"}})
    try:
        torch.onnx.export(model, dummy, path, dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(model, dummy, path, **kw)
    with torch.no_grad():
        ref = model(dummy).numpy()
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        got = sess.run(None, {"input": dummy.numpy()})[0]
        cos = np.sum(F.normalize(torch.from_numpy(ref)).numpy() * F.normalize(torch.from_numpy(got)).numpy(), 1)
        print(f"ONNX check: max|diff|={np.abs(ref - got).max():.2e}  min cosine={cos.min():.6f}")
    except ImportError:
        print("onnxruntime not installed - skipped ONNX check")


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/facedata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--preprocess", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--max-hours", type=float, default=9.0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--limit-steps", type=int, default=0, help="debug: stop each epoch after N steps")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    dev = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    use_amp = dev.type == "cuda"
    pre = bool(args.preprocess)
    print(f"run={args.out} preprocess={pre} device={dev} "
          f"{torch.cuda.get_device_name(dev) if dev.type == 'cuda' else ''}", flush=True)

    cv2.setNumThreads(1)
    ds = CelebAFaces(args.data, pre)
    loader = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                        pin_memory=use_amp, drop_last=True, worker_init_fn=worker_init,
                        persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers > 0 else None,
                        timeout=600 if args.workers > 0 else 0)   # fail loudly instead of hanging
    lfw_faces, lfw = load_lfw(args.data)
    print(f"train: {len(ds)} faces / {ds.num_classes} identities | LFW pairs: {len(lfw['idx1'])}", flush=True)

    model = FaceEmbeddingNet(pretrained=not args.no_pretrained).to(dev).to(memory_format=torch.channels_last)
    head = ArcFaceHead(512, ds.num_classes).to(dev)
    opt = torch.optim.SGD([{"params": model.parameters()}, {"params": head.parameters()}],
                          lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    steps_per_epoch = len(loader) if not args.limit_steps else min(len(loader), args.limit_steps)
    sched = {"epochs": args.epochs, "total": steps_per_epoch * args.epochs}
    warmup = steps_per_epoch  # 1 epoch

    def lr_at(step):
        if step < warmup:
            return args.lr * (step + 1) / warmup
        t = min(1.0, (step - warmup) / max(1, sched["total"] - warmup))
        return args.lr * 0.5 * (1 + math.cos(math.pi * t))

    def margin_at(step):  # ramp ArcFace margin 0.2 -> 0.5 during the first epoch
        return 0.2 + 0.3 * min(1.0, step / max(1, warmup))

    history = []
    t_start = time.time()
    step = 0
    stop = False
    epoch = 0
    while epoch < sched["epochs"]:
        model.train()
        head.train()
        t_ep = time.time()
        run_loss, run_acc, n_seen = 0.0, 0.0, 0
        for it, (x, y) in enumerate(loader):
            if args.limit_steps and it >= args.limit_steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x = x.to(dev, non_blocking=True).float().contiguous(memory_format=torch.channels_last)
            y = y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                emb = model(x)
            logits, cos = head(emb, y, margin_at(step))
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 5.0)
            scaler.step(opt)
            scaler.update()

            bs = y.size(0)
            run_loss += loss.item() * bs
            run_acc += (cos.argmax(1) == y).float().sum().item()
            n_seen += bs
            step += 1
            if epoch == 0 and it == 300 and not args.limit_steps:
                # fit the number of epochs into the time budget (keeps the full cosine schedule)
                sec_per_epoch = (time.time() - t_ep) / 300 * steps_per_epoch + 60   # + LFW check
                fit = int((args.max_hours * 3600 - (time.time() - t_start)) // sec_per_epoch)
                if fit < sched["epochs"]:
                    sched["epochs"] = max(2, fit)
                    sched["total"] = steps_per_epoch * sched["epochs"]
                    print(f"time budget {args.max_hours} h -> training for {sched['epochs']} epochs", flush=True)
            if it % 100 == 0:
                el = time.time() - t_ep
                ips = n_seen / max(el, 1e-6)
                eta = (sched["total"] - step) * args.batch / max(ips, 1e-6) / 60
                print(f"ep {epoch + 1:02d} it {it:4d}/{steps_per_epoch} loss {run_loss / n_seen:.3f} "
                      f"acc {run_acc / n_seen:.3f} lr {lr_at(step):.4f} m {margin_at(step):.2f} "
                      f"{ips:.0f} img/s ETA {eta:.0f} min", flush=True)
            if (time.time() - t_start) / 3600 > args.max_hours * 1.15:
                print("time budget exceeded - stopping early", flush=True)
                stop = True
                break

        # ---- epoch end: LFW verification (monitoring only, NOT used for model selection)
        emb = embed_images(model, lfw_faces, pre, dev)
        rep = verification_report(pair_scores(emb, lfw["idx1"], lfw["idx2"]), lfw["issame"], lfw["folds"])
        rec = {"epoch": epoch + 1, "loss": run_loss / max(n_seen, 1), "train_acc": run_acc / max(n_seen, 1),
               "lfw_acc": rep["accuracy"], "lfw_auc": rep["auc"], "tar_far_1e-3": rep["tar_at_far_1e-3"],
               "epoch_min": (time.time() - t_ep) / 60}
        history.append(rec)
        print(f"== epoch {epoch + 1}: loss {rec['loss']:.3f} train_acc {rec['train_acc']:.3f} "
              f"LFW acc {rec['lfw_acc'] * 100:.2f}% AUC {rec['lfw_auc']:.4f} "
              f"TAR@FAR1e-3 {rec['tar_far_1e-3'] * 100:.1f}% ({rec['epoch_min']:.1f} min)", flush=True)
        torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
        with open(os.path.join(args.out, "history.json"), "w") as f:
            json.dump(history, f, indent=1)
        epoch += 1
        if stop:
            break

    export_onnx(model, os.path.join(args.out, "model.onnx"))
    print(f"done in {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
