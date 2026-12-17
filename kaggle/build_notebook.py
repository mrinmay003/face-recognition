"""
Builds the Kaggle training notebook from the project's source files, so the
code that runs on Kaggle is byte-for-byte the code in this repository.

    python kaggle/build_notebook.py
    kaggle kernels push -p kaggle/kernel

Shared with the live app : access_control/preprocessing.py, face_align.py, face_detection.py
Training only            : kaggle/src/*.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "kaggle" / "src"
APP = ROOT / "access_control"
OUT = ROOT / "kaggle" / "kernel"
SLUG = "face-recognition-access-control-training"
KAGGLE_USER = "abhra0"

DATASETS = [
    "jessicali9530/celeba-dataset",   # CelebA images + 5-point landmarks
    "kymo9890/identity-celeba",       # CelebA identity labels
    "jessicali9530/lfw-dataset",      # LFW images + 6,000 test pairs
]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(path: Path):
    return code(f"%%writefile {path.name}\n" + path.read_text(encoding="utf-8"))


cells = [
    md("""
# Real-Time Face Detection and Recognition for Access Control: model training

This notebook trains and evaluates the **face-recognition model** used by the real-time access-control system.

**Live pipeline (runs on the door PC):**

`camera frame -> frame enhancement -> YuNet face detection (box + 5 landmarks) -> 5-point alignment (112x112) -> preprocessing (noise removal + lighting correction) -> ResNet-50 / ArcFace embedding (512-d) -> cosine similarity with enrolled users -> ACCESS GRANTED / DENIED`

**Datasets**

| Role | Dataset | Size |
|---|---|---|
| Training | **CelebA** (`img_align_celeba` + `identity_CelebA.txt` + 5-point landmarks) | 202,599 images, 10,177 identities |
| Testing | **LFW** (deep-funneled), standard `pairs.csv` protocol | 13,233 images, 6,000 pairs, 10 folds |

**Experiment.** Two models are trained with identical settings, except that one sees every face through the
lighting-correction and noise-removal pipeline and the other does not. Comparing them under simulated door-camera
conditions (dark room, over-exposure, side light, sensor noise, salt-and-pepper noise) measures what preprocessing adds.
"""),
    code("""
import os, sys, subprocess, time, json, shutil
!nvidia-smi --query-gpu=name,memory.total --format=csv
!pip install -q onnx onnxruntime
import cv2, torch, torchvision, numpy as np
print("python", sys.version.split()[0], "| torch", torch.__version__, "| torchvision", torchvision.__version__,
      "| opencv", cv2.__version__, "| GPUs:", torch.cuda.device_count())
os.makedirs("/kaggle/working/logs", exist_ok=True)
os.chdir("/kaggle/working")
"""),
    md("""
## 1. Shared modules

The next three files are **the same files the live app imports** (`access_control/` in the project), so training and
deployment use identical alignment and preprocessing.

* `preprocessing.py`: lighting correction (adaptive gamma, CLAHE) and noise removal (noise measurement, median and bilateral filters)
* `face_align.py`: 5-point similarity-transform alignment to the ArcFace 112x112 template
* `face_detection.py`: YuNet face detector wrapper
"""),
    writefile(APP / "preprocessing.py"),
    writefile(APP / "face_align.py"),
    writefile(APP / "face_detection.py"),
    md("""
## 2. Model, training and evaluation code
* `model_def.py`: ResNet-50 backbone (ImageNet initialisation), 512-d embedding head, ArcFace loss
* `face_eval.py`: LFW 10-fold verification, ROC, TAR@FAR
* `prepare_data.py`: builds aligned 112x112 caches of CelebA and LFW
* `train.py`: training loop with door-camera augmentations, mixed precision, ONNX export
* `evaluate.py`: final metrics, preprocessing ablation, access-control simulation, figures
"""),
    writefile(SRC / "model_def.py"),
    writefile(SRC / "face_eval.py"),
    writefile(SRC / "prepare_data.py"),
    writefile(SRC / "train.py"),
    writefile(SRC / "evaluate.py"),
    md("""
## 3. Data preparation
* **CelebA**: every image is aligned with the 5 landmarks provided by CelebA.
* **LFW**: landmarks come from **our own YuNet detector**, the same detect-and-align path the live camera uses.
"""),
    code("""
import urllib.request
YUNET = "/kaggle/working/face_detection_yunet_2023mar.onnx"
for url in ["https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"]:
    try:
        urllib.request.urlretrieve(url, YUNET)
        if os.path.getsize(YUNET) > 100_000:
            break
    except Exception as e:
        print("download failed:", url, e)
print("YuNet:", os.path.getsize(YUNET), "bytes")

DATA = "/tmp/facedata"
# separate process with a time limit, so a problem fails fast instead of hanging
t0 = time.time()
with open("logs/prepare_data.log", "w") as log:
    try:
        rc = subprocess.run([sys.executable, "-u", "prepare_data.py", "--input", "/kaggle/input", "--out", DATA,
                             "--yunet", YUNET, "--threads", "32"], stdout=log, stderr=subprocess.STDOUT,
                            timeout=5400).returncode
    except subprocess.TimeoutExpired:
        rc = "timeout"
print(open("logs/prepare_data.log").read()[-5000:])
assert rc == 0, f"data preparation failed ({rc})"
print(f"data preparation took {(time.time() - t0) / 60:.1f} min")
import prepare_data
"""),
    code("""
import matplotlib.pyplot as plt
from preprocessing import preprocess_face, degrade
idx = np.load(f"{DATA}/celeba_index.npz"); blob = np.memmap(f"{DATA}/celeba_faces.bin", dtype=np.uint8, mode="r")
def celeba(i):
    o, n = idx["offsets"][i], idx["lengths"][i]
    return cv2.imdecode(np.asarray(blob[o:o+n]), cv2.IMREAD_COLOR)
lfw_faces, lfw_meta = prepare_data.load_lfw(DATA)
rng = np.random.default_rng(0)
top = np.hstack([celeba(i) for i in rng.choice(len(idx["labels"]), 8, replace=False)])
mid = np.hstack([lfw_faces[i] for i in rng.choice(len(lfw_faces), 8, replace=False)])
bot = []
for f in [lfw_faces[i] for i in rng.choice(len(lfw_faces), 2, replace=False)]:
    for kind in ["low_light_noise", "side_light"]:
        d = degrade(f, kind, rng)
        bot += [d, preprocess_face(d).image]
bot = np.hstack(bot)
plt.figure(figsize=(16, 6.5)); plt.imshow(cv2.cvtColor(np.vstack([top, mid, bot]), cv2.COLOR_BGR2RGB)); plt.axis("off")
plt.title("row 1: aligned CelebA (train) | row 2: aligned LFW (test, YuNet) | row 3: degraded -> preprocessed"); plt.show()
print("CelebA identities:", int(idx["num_classes"]), "| faces:", len(idx["labels"]))
print("LFW faces:", len(lfw_faces), "| YuNet detection rate: %.2f%%" % (lfw_meta["detected"].mean() * 100))
"""),
    md("""
## 4. Training

| | |
|---|---|
| Backbone | ResNet-50, ImageNet initialisation, 112x112 input |
| Embedding | BN, Dropout(0.4), FC(32768 to 512), BN |
| Loss | ArcFace, s = 64, m = 0.5 (margin ramped from 0.2 to 0.5 in epoch 1) |
| Optimiser | SGD with Nesterov momentum 0.9, weight decay 5e-4, lr 0.05, 1-epoch warm-up then cosine decay |
| Batch / epochs | 256 / 20, mixed precision (FP16) |
| Augmentation | flip, misalignment jitter, low resolution, grey, brightness and contrast, gamma, side light, dark room plus noise, Gaussian and salt-and-pepper noise, blur, JPEG |

Both models train **at the same time, one per T4 GPU**. LFW accuracy is printed after every epoch **for monitoring
only**. It is not used to pick a checkpoint: the final-epoch model is the one evaluated.
"""),
    code("""
EPOCHS = 20
MAX_HOURS = 3.0      # per run; epochs are reduced automatically if the GPU/CPU is slower than expected
runs = [("with_preprocessing", 1, 3), ("without_preprocessing", 0, 1)]   # name, preprocess, dataloader workers
n_gpu = torch.cuda.device_count()
torchvision.models.resnet50(weights="IMAGENET1K_V2")   # download ImageNet weights once, before both runs start

def launch(name, pre, workers, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    log = open(f"logs/{name}.log", "w")
    cmd = [sys.executable, "-u", "train.py", "--data", DATA, "--out", f"runs/{name}", "--preprocess", str(pre),
           "--epochs", str(EPOCHS), "--workers", str(workers), "--max-hours", str(MAX_HOURS)]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)

def tail(name, n=2):
    with open(f"logs/{name}.log") as f:
        return "".join(f.readlines()[-n:])

def wait(procs):
    t_launch = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(300)
        for _, name in procs:
            print(f"[{time.strftime('%H:%M')}] {name}: {tail(name).strip()}", flush=True)
        if time.time() - t_launch > (MAX_HOURS + 1.0) * 3600:   # hard stop: never burn the 12 h limit
            for p, _ in procs:
                p.kill()
            raise RuntimeError("training exceeded its time limit")
    for p, name in procs:
        print(f"===== {name} (exit {p.returncode}) =====")
        print("".join(l for l in open(f"logs/{name}.log") if l.startswith("==") or "ONNX" in l or "done" in l or "Error" in l))
        assert p.returncode == 0, f"{name} failed - see logs/{name}.log"

t0 = time.time()
if n_gpu >= 2:
    wait([(launch(n, p, w, i), n) for i, (n, p, w) in enumerate(runs)])
else:
    for n, p, w in runs:
        wait([(launch(n, p, w, 0), n)])
print(f"training finished in {(time.time() - t0) / 60:.0f} min")
"""),
    md("""
## 5. Evaluation
1. **LFW verification**: 6,000 pairs, 10-fold accuracy, ROC/AUC, TAR at FAR 1% and 0.1%
2. **Preprocessing ablation**: the second photo of every pair is degraded (the enrolment photo is good, the door photo is bad)
3. **Access-control simulation**: 100 people enrolled with 3 photos each; their other photos must be **granted** and 2,000 photos of strangers must be **denied** (10 random trials)
4. **CPU timing** of preprocessing and the ONNX model
"""),
    code("""
!python evaluate.py --data {DATA} --runs runs --out results
"""),
    code("""
from IPython.display import Image, display
import pandas as pd
m = json.load(open("results/metrics.json"))
print("LFW verification (10-fold)")
display(pd.DataFrame(m["lfw"]).T[["accuracy", "accuracy_std", "auc", "tar_at_far_1e-2", "tar_at_far_1e-3", "threshold_far_1e-3"]].round(4))
print("Preprocessing ablation: LFW accuracy with the second photo degraded")
display((pd.DataFrame(m["ablation"]).T * 100).round(2))
print("Access-control simulation"); display(pd.Series(m["open_set"]).to_frame("value"))
print("CPU timing (ms)", m["timing_ms"])
for f in ["training_curves", "lfw_roc", "lfw_score_distribution", "preprocessing_ablation", "access_control_far_frr", "preprocessing_examples"]:
    display(Image(f"results/{f}.png"))
"""),
    md("""
## 6. Deliverables
Copy these into the project's `models/` and `results/` folders:
* `deliverables/face_recognition_r50_arcface_celeba.onnx`: the deployed model (trained with preprocessing)
* `deliverables/face_recognition_r50_arcface_celeba_nopre.onnx`: the ablation baseline
* `deliverables/model_info.json`: accuracy and decision thresholds read by the live app
* `deliverables/results/`: figures and metrics for the report
"""),
    code("""
os.makedirs("deliverables/results", exist_ok=True)
shutil.copy("runs/with_preprocessing/model.onnx", "deliverables/face_recognition_r50_arcface_celeba.onnx")
if os.path.exists("runs/without_preprocessing/model.onnx"):
    shutil.copy("runs/without_preprocessing/model.onnx", "deliverables/face_recognition_r50_arcface_celeba_nopre.onnx")
shutil.copy("results/model_info.json", "deliverables/model_info.json")
for f in os.listdir("results"):
    shutil.copy(f"results/{f}", "deliverables/results/")
for n in ["with_preprocessing", "without_preprocessing"]:
    for f in ["history.json"]:
        if os.path.exists(f"runs/{n}/{f}"):
            shutil.copy(f"runs/{n}/{f}", f"deliverables/results/{n}_{f}")
    if os.path.exists(f"logs/{n}.log"):
        shutil.copy(f"logs/{n}.log", f"deliverables/results/{n}_train.log")
for r, _, fs in os.walk("deliverables"):
    for f in fs:
        p = os.path.join(r, f); print(f"{os.path.getsize(p) / 1e6:8.1f} MB  {p}")
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

meta = {
    "id": f"{KAGGLE_USER}/{SLUG}",
    "title": "Face Recognition Access Control Training",
    "code_file": f"{SLUG}.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": DATASETS,
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
    "machine_shape": "NvidiaTeslaT4",
}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / f"{SLUG}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", OUT / f"{SLUG}.ipynb")
