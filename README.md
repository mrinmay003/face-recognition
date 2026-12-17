# Project 3: Real-Time Face Detection and Recognition System for Access Control

A real-time system that detects and recognises faces in a live camera feed and decides whether to **grant or deny
access**. Before recognition, every face is preprocessed: its **lighting is corrected and noise is removed**. The
recognition model was **trained on CelebA and tested on LFW** using a Kaggle GPU.

## How the project meets the brief

| Requirement | Implementation | Where |
|---|---|---|
| Real-time face **detection** from a live video feed | YuNet CNN face detector (OpenCV); the camera is read in a background thread; faces are tracked between frames | `access_control/face_detection.py`, `system.py`, `tracker.py` |
| Face **recognition** | ResNet-50 network trained with **ArcFace** loss; turns each face into a 512-d embedding; faces are compared with cosine similarity | `kaggle/src/model_def.py`, `access_control/recognizer.py` |
| Secure **access control** | user enrolment, decision voting over several frames, ACCESS GRANTED / DENIED, door-unlock timer, CSV audit log with face snapshots, threshold calibrated so at most 1% of strangers are accepted per frame with 100 enrolled people | `system.py`, `database.py`, `access_log.py` |
| Preprocessing: **lighting correction** | adaptive gamma correction and CLAHE (on the L channel of LAB), on the detector input frame and on every face | `access_control/preprocessing.py` |
| Preprocessing: **noise removal** | noise is measured (Immerkaer estimator, impulse ratio), then a median filter removes salt-and-pepper noise and an edge-preserving bilateral filter removes sensor noise; a second check runs after brightening. The detector frame is also denoised **before** it is brightened | `access_control/preprocessing.py` |
| Datasets: **LFW, CelebA** | CelebA (10,177 people, 202,599 images) for training; LFW (6,000 standard pairs) for testing and for an access-control simulation | `kaggle/` |
| Model **training on a GPU** | Kaggle notebook pushed with the Kaggle CLI, running on 2 × Tesla T4 | `kaggle/build_notebook.py`, `kaggle/kernel/` |

## Pipeline

```
 camera frame (1280x720)
   │
   ├─► frame enhancement ─ denoise if noisy, then gamma / CLAHE if dark or flat   (detector input only)
   ▼
 YuNet face detector ─► box + 5 landmarks (eyes, nose, mouth corners)
   ▼
 face tracker (IoU) ─► quality gate: size, frontal pose, sharpness
   ▼
 5-point alignment ─► 112x112 face (ArcFace template)
   ▼
 face preprocessing
   1. noise removal        measure noise → median (impulse) / bilateral (Gaussian)
   2. exposure correction  adaptive gamma on lightness
   3. residual-noise check brightening amplifies noise → filter again if needed
   4. local contrast       CLAHE (evens out side light and shadows)
   ▼
 ResNet-50 + ArcFace ─► 512-d embedding (flip-averaged)
   ▼
 cosine similarity with every enrolled user's template
   ▼
 temporal voting: ≥3 of the last 5 frames agree → ACCESS GRANTED
                  8 frames with no match          → ACCESS DENIED
   ▼
 door-unlock timer, on-screen status, logs/access_log.csv + snapshot
```

## Folder layout

```
main.py                       menu: 1 Face entry, 2 Check, registered people, remove, access log
app.py                        the same features as command-line options
access_control/
  preprocessing.py            lighting correction + noise removal (shared with training)
  face_align.py               5-point similarity alignment (shared with training)
  face_detection.py           YuNet wrapper (shared with training)
  recognizer.py               ONNX face-embedding model
  database.py                 enrolled users + their details and access expiry (data/users/<name>/)
  tracker.py                  face tracking + grant/deny voting
  access_log.py               CSV audit log + snapshots
  system.py                   camera, live loop, enrolment
  ui.py                       video overlay + side panel
  config.py                   paths and settings
models/
  face_detection_yunet_2023mar.onnx
  face_recognition_r50_arcface_celeba.onnx     trained on Kaggle
  model_info.json                              accuracy + calibrated decision threshold
tools/
  calibrate_threshold.py      picks the access threshold with a door simulation on LFW
  robustness_test.py          offline test of detection + access decisions on LFW (no webcam)
kaggle/
  src/                        training code (model, data prep, train, evaluate)
  build_notebook.py           builds the Kaggle notebook from the source files
  kernel/                     the notebook + kernel-metadata.json that is pushed
results/                      figures and metrics (Kaggle evaluation + the two tools above)
data/users/                   enrolled faces (created when you enrol)
logs/                         access_log.csv, snapshots/, screenshots/
```

## Setup

```powershell
pip install -r requirements.txt
```

The two model files in `models/` are all the live system needs. No GPU is required to run it.

## Running the system

The easiest way is the menu:

```powershell
python main.py
```

```
  1. Face entry  (register a person)
  2. Check       (live access control)
  3. Registered people
  4. Remove a person
  5. Access log
  0. Exit
```

**1. Face entry** asks for each person's details, checks every answer and shows a summary before saving. Then it
captures the face from the webcam (15 live photos with prompts to turn the head) or from a folder of photos:

| Field | Notes |
|---|---|
| Full name | required |
| ID number (roll no. / employee no.) | required, must be unique |
| Role | Student, Faculty, Staff, Visitor or Admin |
| Department / class | optional |
| Phone, Email | optional, format is checked |
| Access valid until | optional date; visitors get a pass for today by default. After this date the person is still **recognised but denied** ("access expired"), and the refusal is logged |

If the name is already registered, you can update only the details (the face photos are kept) or capture the face again.

**2. Check** opens the live camera window. It shows the green box with **ACCESS GRANTED, Welcome <name>** and the
person's ID, role and department, or the red box with **ACCESS DENIED** and the reason. When you press Q, it prints a
summary of the session. You can also type the path of a photo instead of using the webcam.

The same features as command-line options:

```powershell
# 1. enrol each authorised person (looks at the webcam, captures 15 samples with prompts to turn the head)
python app.py enroll --name "Abhra"
python app.py enroll --name "Friend" --images photos\friend     # or from a folder of photos

# 2. start live access control
python app.py run

# other commands
python app.py users                          # list enrolled people
python app.py remove --name "Friend"
python app.py logs                           # last 20 access events
python app.py recognize --image group.jpg    # test on a still photo
python app.py run --no-preprocess            # compare without lighting correction / noise removal
python app.py run --camera 1                 # another camera, or --camera video.mp4
```

Without a webcam, the whole pipeline can be tested on LFW photos:

```powershell
python -m kaggle datasets download jessicali9530/lfw-dataset -p $env:TEMP\lfw --unzip   # 150 MB, outside OneDrive
python tools/robustness_test.py --lfw $env:TEMP\lfw       # detection + grant/deny + live-loop test
python tools/calibrate_threshold.py --lfw $env:TEMP\lfw   # re-run the threshold calibration (--write applies it)
```

Keys in the live window: **Q** quit, **P** show or hide the preprocessing stages, **E** frame enhancement on or off,
**S** screenshot, **+ / -** adjust the threshold, **R** reset tracking.

### Suggested demonstration
1. Register yourself with `python main.py` → **1** (Face entry), then choose **2** (Check): the box turns yellow ("Verifying 1/3"), then green with **ACCESS GRANTED, Welcome**.
2. Have someone who is not enrolled step in front of the camera: after about 8 frames they get **ACCESS DENIED** and a snapshot is saved.
   Register a visitor whose pass ends today. Then set the date in the past (Face entry → update details) and show that
   they are now recognised but refused with "access expired".
3. Dim the room lights or switch on a side lamp: the side panel shows the frame denoising, gamma and CLAHE being applied, and the four
   thumbnails (aligned, denoise, gamma, CLAHE) show the face being corrected. Recognition keeps working.
4. Show `logs/access_log.csv` and `logs/snapshots/` as the audit trail.
5. Show the Kaggle notebook and `results/` for training and evaluation.

## Training the model (Kaggle GPU)

The notebook is generated from the same source files the app uses, then pushed with the Kaggle CLI:

```powershell
pip install kaggle                     # credentials in %USERPROFILE%\.kaggle
python kaggle/build_notebook.py
kaggle kernels push -p kaggle/kernel   # runs on 2 x Tesla T4
kaggle kernels status abhra0/face-recognition-access-control-training
kaggle kernels output abhra0/face-recognition-access-control-training -p kaggle/output
```

Kaggle datasets used: `jessicali9530/celeba-dataset`, `kymo9890/identity-celeba` (the CelebA identity labels) and
`jessicali9530/lfw-dataset`.

| Setting | Value |
|---|---|
| Training data | CelebA, 202,599 faces aligned with CelebA's 5 landmarks, 10,177 identities |
| Test data | LFW deep-funneled, aligned with **our YuNet detector** (same path as the live system), 6,000 pairs |
| Network | ResNet-50 (ImageNet initialisation), BN, Dropout, FC to a 512-d embedding, BN |
| Loss | ArcFace, s = 64, m = 0.5 |
| Optimiser | SGD + Nesterov, lr 0.05, cosine schedule, 20 epochs, batch 256, FP16 |
| Augmentation | simulated door-camera conditions: dark room + noise, over-exposure, side light, Gaussian and salt-and-pepper noise, blur, low resolution, JPEG, misalignment |
| Ablation | a second model trained identically **without** preprocessing, to measure what preprocessing adds |

## Results

All numbers below come from files in `results/`. The model was trained on CelebA and tested on LFW people. LFW
photos are aligned by our own YuNet detector, exactly as in the live system.

### Training
Both models trained for 20 epochs in parallel on Kaggle's 2 × Tesla T4: about 6 minutes per epoch, 2 hours in all.
Preparing the 202,599 CelebA faces took another 56 minutes. LFW accuracy was checked after every epoch.

![training curves](results/training_curves.png)

### Face verification on LFW (6,000 standard pairs, 10-fold cross-validation)

| Model | Accuracy | AUC | TAR @ FAR 1% | TAR @ FAR 0.1% |
|---|---|---|---|---|
| **With preprocessing (deployed)** | **98.25% ± 0.55** | 0.9987 | 97.8% | 95.5% |
| Without preprocessing (ablation) | 98.77% ± 0.51 | 0.9990 | 98.4% | 95.2% |

The exported ONNX file was tested again on a laptop CPU with the app's own code: 98.28% ± 0.50. The deployed
file therefore matches the model evaluated on Kaggle. TAR is the share of genuine pairs accepted at the given false-accept
rate (FAR).

![ROC](results/lfw_roc.png) ![score distribution](results/lfw_score_distribution.png)

### What preprocessing adds

**Recognition.** For each LFW pair, the second photo was degraded the way a door camera degrades it. The first photo
stayed clean, like an enrolment photo. The table shows accuracy in %.

| Condition | Deployed model, preprocessing ON | Same model, preprocessing OFF | Model trained without preprocessing |
|---|---|---|---|
| Clean | 98.25 | 98.23 | 98.77 |
| Low light | **98.35** | 97.00 | 98.25 |
| Over-exposed | 97.45 | 97.10 | 97.48 |
| Side light | 98.50 | 98.10 | 98.67 |
| Gaussian noise | **98.28** | 97.80 | 98.23 |
| Salt & pepper | **98.25** | 97.08 | 98.02 |
| Dark + noise | 97.43 | 95.17 | 97.70 |

* For the deployed model, turning preprocessing off lowers accuracy under every degradation. The largest drops are
  dark + noise (−2.3 points), low light (−1.4) and salt-and-pepper (−1.2).
* The second model was trained on raw images with the same augmentations, and it learned much of this robustness by
  itself. The two trained models differ by at most 0.5 points, which is the same size as the fold-to-fold spread
  (±0.5). Preprocessing is ahead in low light and with noise; the raw-trained model is ahead on clean photos. So the
  augmentation did as much for recognition as the preprocessing did.

![ablation](results/preprocessing_ablation.png)

**Detection.** Here the noise removal clearly matters. These are YuNet detection rates on 300 LFW photos (`tools/robustness_test.py`):

| Condition | No enhancement | Lighting correction only | Noise removal + lighting (deployed) |
|---|---|---|---|
| Clean | 100% | 100% | 100% |
| Low light | 100% | 98.7% | 98.7% |
| Gaussian noise | 98.0% | 97.7% | **100%** |
| Salt & pepper | 74.3% | 51.7% | **100%** |
| Dark + noise | 96.7% | 50.0% | **98.0%** |

Brightening a noisy frame also amplifies its noise. With lighting correction alone, half the faces in a dark, noisy room
were missed. Removing the noise first fixes this and costs about 4 ms per frame.

![preprocessing examples](results/preprocessing_examples.png)

### Choosing the access threshold (door simulation)
A door compares each face with **every** enrolled user and keeps the best match, so a stranger only has to look like
one of them. The simulation enrolls N LFW people from 3 photos each. It then presents their other photos and photos of
2,000 people who are not enrolled, over 10 random trials. `tools/calibrate_threshold.py` picks the lowest threshold that
accepts at most 1% of strangers when 100 people are enrolled:

| Threshold | Strangers accepted (5 / 20 / 100 enrolled) | Enrolled people refused (5 / 20 / 100 enrolled) |
|---|---|---|
| 0.398 (FAR 0.1% on single LFW pairs) | 1.5% / 6.4% / **23.8%** | 0.1% / 0.6% / 0.7% |
| **0.5375 (deployed)** | **0.02% / 0.14% / 0.95%** | 1.6% / 2.6% / 3.5% |

These rates are for a **single frame**. The live system also needs 3 of the last 5 frames to agree before it grants
access. With 100 people enrolled, the best match is the correct person 99.6% of the time (rank-1 identification).

![door simulation](results/access_control_far_frr.png)

### End-to-end test of the application
`tools/robustness_test.py` uses LFW photos in place of a webcam and runs the app's enrolment, matching and live loop.
It enrolls 4 people from 5 photos each:

| Test | Result |
|---|---|
| 106 other photos of the enrolled people, clean | 96.2% granted from a single photo, **0 matched to the wrong person** |
| The same photos made dark + noisy | 82.1% granted from a single photo, 0 matched to the wrong person |
| 300 strangers | **0 let in** (highest similarity 0.41, threshold 0.5375) |
| Live loop: enrolled person, then stranger, then enrolled person in a dark room | GRANTED, DENIED, GRANTED; 15–30 ms per frame on a laptop CPU |

### Speed (CPU)
| Step | Time |
|---|---|
| Face preprocessing (one face, Kaggle CPU) | 1.3 ms |
| Face embedding (ResNet-50, ONNX Runtime, one face, Kaggle CPU) | 15 ms |
| Frame denoising + lighting correction (640 × 360 detector input, laptop) | ≤ 4 ms |
| Whole live loop with one face in view (laptop; varies with load) | 15–30 ms per frame |

Already-decided faces are only re-checked every 10 frames, so the live loop keeps up with a 30 fps webcam.

## Limitations and future work
* **No liveness (anti-spoofing) check.** A good printed photo or a phone screen showing an enrolled person could be
  accepted. A real deployment should add a presentation-attack detector (blink or depth cues, or a dedicated
  anti-spoofing CNN).
* **CelebA and LFW are both celebrity datasets** and share some people, which can make LFW results slightly optimistic.
* **Webcams differ from the training photos**: the threshold was calibrated on LFW photos. If enrolled people are
  refused too often at your door, lower it with - (or `--threshold`); if many people are enrolled, keep it high.
  Enrolling with your own camera under the lighting you'll use helps most.
* **Preprocessing vs augmentation**: as the ablation shows, a network trained with strong augmentation is already
  robust, so face preprocessing adds less to recognition than to detection.
* Enrolled face data is stored locally in `data/users/`. Get consent before enrolling anyone, and delete their data with `app.py remove`.
# face-recognition
