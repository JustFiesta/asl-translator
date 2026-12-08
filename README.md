# asl-translator

Real-time hand sign classifier based on the Sign Language MNIST dataset.

The app can:
- train a classifier (`train`)
- evaluate a trained model (`eval`)
- run inference from a CSV row or live webcam (`infer`)
- optionally remove the background from webcam frames with a step-by-step
  image-processing pipeline (`--vision`) and train the CNN with photometric
  augmentation (`--augment`)

**Dataset:** [Sign Language MNIST on Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist/data) —
27 455 training samples, 7 172 test samples, 24 ASL letter classes (A–Y, no J or Z),
each sample is a flattened 28×28 grayscale image (`pixel1`…`pixel784`, values 0–255).

---

## 1. Project presentation assumptions

These are the conditions used during live-inference testing in the lab.
Deviating from them may reduce prediction accuracy.

| Condition | Recommended value |
|---|---|
| Lighting | Even, stable — no hard shadows on the hand |
| Hand | Left hand, facing the camera front-on |
| Camera | DroidCam (or any webcam) as OpenCV source |
| Mirror | **Off** — disable mirroring in DroidCam / camera app |
| Background | Plain, uniform colour to reduce false detections (with `--vision`: any non-skin-coloured background) |

---

## 2. How it works

The classifier does not recognise gestures semantically — it compares raw pixel
patterns against patterns seen during training.

**Camera inference pipeline:**

1. A webcam frame is captured.
2. **MediaPipe Gesture Recognizer** detects the hand and returns landmarks.
3. A bounding box is computed from the landmarks and the hand region is cropped.
4. The crop is resized to **28×28**, converted to **grayscale**, and flattened to a
   784-element float32 vector normalised to `[0, 1]`.
5. The classifier (`svc`, `rf`, or `cnn`) predicts the letter label.

Because the model operates on raw pixels after normalisation, frame quality
(lighting, hand position, contrast) directly affects prediction reliability.

### Vision pipeline (`--vision`)

The dataset images have a near-uniform mid-grey background (median border
intensity 169/255), so a cluttered webcam background is the main source of
errors. With `--vision` step 4 above is replaced by `src/vision/`, which works on
the full-resolution hand crop before downscaling:

| Step | Name | Effect |
|---|---|---|
| 1 | ROI | Colour hand crop from MediaPipe (step 1 alone = original pipeline) |
| 2 | Sharpen | Unsharp masking of the final 28×28 image |
| 3 | Skin mask | YCrCb skin segmentation with Otsu threshold on Cr |
| 4 | Morphology | Opening/closing, keep the hand component, fill holes |
| 5 | Landmark hull | Restrict the mask to the dilated convex hull of the landmarks |
| 6 | Feather | Soft mask edges (used by step 7) |
| 7 | Background | Replace background with the dataset tone (169) |
| 8 | Center + pad | Crop to the mask, centre, pad to a square |
| 9 | Normalize | Match hand brightness/contrast to dataset statistics |

Steps can be enabled individually (`--vision 1-3`, `--vision 1,5,7`) to measure
each one in isolation. Steps 3–5 only build the mask; they change the model input
only together with step 7, 8 or 9. The pipeline runs at inference time only, so
every combination can be tested on the same trained model. Details, step
dependencies and rationale: [`docs/vision-preprocessing.md`](docs/vision-preprocessing.md).

`--augment` (CNN training) applies random brightness, contrast, gamma, blur,
noise and lighting-gradient distortions, re-drawn every epoch, to simulate
webcam conditions.

---

## 3. Model benchmarks

All three classifiers were trained on the same 80 % split of
`data/raw/sign_mnist_train.csv` and evaluated on the same held-out test split
(`data/raw/sign_mnist_test.csv`):

| Model | Artifact | Test accuracy |
|---|---|:---:|
| SVC (RBF kernel) | `artifacts/svc_model.pkl` | **0.82** |
| Random Forest | `artifacts/rf_model.pkl` | **0.82** |
| CNN (Keras / TF) | `artifacts/cnn_model.keras` | **0.92** |

**Algorithm overview:**

- **SVC (RBF)** — support-vector classifier; finds a non-linear decision boundary
  in the 784-dimensional feature space using a radial-basis-function kernel.
- **Random Forest** — ensemble of 200 decision trees; classifies by majority vote.
- **CNN** — two convolutional blocks (Conv2D → MaxPool) followed by a dense head;
  learns spatial filters directly from the 28×28 pixel grid.

Benchmarks were measured without `--vision` and without `--augment`.

The architecture diagram is in [`diagrams/architecture.png`](diagrams/architecture.png).

---

## 4. Requirements

- Python `>=3.13`
- `uv` package manager
- DroidCam/webcam (only for `infer --source camera`)

Main dependencies (from `pyproject.toml`):

- `numpy`, `pandas`, `scikit-learn`, `joblib`
- `opencv-python`, `mediapipe`
- `tensorflow>=2.21.0`

---

## 5. Setup and installation

### Windows (PowerShell)

```powershell
uv python install 3.13
uv venv --python 3.13
.venv\Scripts\Activate.ps1
uv sync
```

### Linux / macOS

```bash
uv python install 3.13
uv venv --python 3.13
source .venv/bin/activate
uv sync
```

---

## 6. Dataset files

Expected CSV files (downloaded manually from Kaggle):

- `data/raw/sign_mnist_train.csv`
- `data/raw/sign_mnist_test.csv`

```powershell
# Windows
New-Item -ItemType Directory -Path data/raw -Force
```

```bash
# Linux / macOS
mkdir -p data/raw
```

Download: [Sign Language MNIST on Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist/data)

If the dataset path is wrong the app raises `FileNotFoundError`.

---

## 7. CLI usage

```bash
uv run python main.py <mode> [options]
```

`<mode>` is required:

| Mode | Description |
|---|---|
| `train` | Fit a classifier and save the artifact |
| `eval` | Evaluate a saved model on the stratified 10 % test portion of `--dataset` |
| `infer` | Run inference from CSV row or live webcam |

### Arguments

| Argument | Choices / type | Default | Modes | Description |
|---|---|---|---|---|
| `--dataset` | path | `data/raw/sign_mnist_train.csv` | train, eval, infer(csv) | CSV dataset path |
| `--model` | path | `artifacts/svc_model.pkl` | train, eval, infer | Model artifact (use `.keras` for CNN) |
| `--classifier` | `svc` `rf` `cnn` | `svc` | train | Classifier to train |
| `--source` | `csv` `camera` | `csv` | infer | Inference input source |
| `--row` | int | `0` | infer csv | Row index in dataset CSV |
| `--camera` | int | `0` | infer camera | OpenCV camera device index |
| `--vision` | `[STEPS]` | off | infer camera | Enable the vision pipeline; optional step selection (`1`, `1-3`, `1,3,5`); bare flag = all steps |
| `--augment` | flag | off | train (cnn) | Photometric augmentation, re-drawn every epoch |

Notes:
- `--classifier cnn` requires a `--model` path ending in `.keras`.
- `--source`, `--row`, `--camera` are ignored in `train` mode.
- `--source`, `--row`, `--camera`, `--classifier` are ignored in `eval` mode.
- `--dataset` is ignored in `infer --source camera`.
- `--vision` is ignored outside `infer --source camera`; `--augment` is ignored
  for `svc` and `rf`.
- `train` and `eval` both split `--dataset` 80/10/10 (stratified); `train` uses
  the 80 % part, `eval` the 10 % test part.

---

## 8. Command examples

### Train

```bash
# SVC (default)
uv run python main.py train

# Random Forest
uv run python main.py train --classifier rf --model artifacts/rf_model.pkl

# CNN
uv run python main.py train --classifier cnn --model artifacts/cnn_model.keras \
    --dataset data/raw/sign_mnist_train.csv

# CNN with photometric augmentation
uv run python main.py train --classifier cnn --model artifacts/cnn_aug.keras --augment
```

### Evaluate

```bash
uv run python main.py eval --model artifacts/svc_model.pkl \
    --dataset data/raw/sign_mnist_test.csv
```

Output: overall accuracy + per-class `classification_report`.

### Inference — CSV row

```bash
uv run python main.py infer --source csv --row 42 \
    --dataset data/raw/sign_mnist_test.csv --model artifacts/svc_model.pkl
```

### Inference — live webcam

```bash
uv run python main.py infer --source camera --camera 0 --model artifacts/svc_model.pkl
```

- Opens a webcam window with the hand bounding box overlay.
- Shows the 28×28 model-input thumbnail in the corner.
- Press `q` to quit.

### Inference — live webcam with the vision pipeline

```bash
# all steps
uv run python main.py infer --source camera --model artifacts/cnn_model.keras --vision

# only selected steps (ablation), e.g. ROI + skin mask + background replacement
uv run python main.py infer --source camera --model artifacts/cnn_model.keras --vision 1,3,7
```

- The overlay shows the active steps (`vision: 1,3,7`); enabled step names are
  printed to the console.
- A separate **Vision mask** window shows the current hand mask.
- Suggested ablation order: `1` → `1,2` → `1-3` (mask only) → `1-3,7` → `1-5,7`
  → `1-7` → `1-8` → `1-9`.

---

## 9. Alternative module CLI

`src/model/train.py` exposes its own `__main__` entry:

```bash
uv run python -m src.model.train \
    --dataset data/raw/sign_mnist_train.csv \
    --output artifacts/svc_model.pkl \
    --classifier svc
```

It accepts `--augment` as well (CNN only).

---

## 10. Development commands

| Task | Command |
|---|---|
| Run all tests | `uv run pytest` |
| Run with coverage | `uv run pytest --cov=src --cov-report=term-missing` |
| Lint | `uv run ruff check src/ tests/` |
| Format | `uv run ruff format src/ tests/` |

---

## 11. Troubleshooting

**`Model artifact not found`** — run `main.py train` first, or point `--model`
to an existing file.

**`Cannot open camera at index X`** — check that the webcam is connected and not
used by another app; try `--camera 1` or `--camera 2`.

**`row_index … out of range`** — `--row` exceeds the dataset length; choose a
valid index for the selected `--dataset`.

**`Malformed step selection` / `Unknown steps`** — `--vision` accepts step
numbers 1–9 as a list or ranges, e.g. `1-3` or `1,3,5`.

**Vision mask covers the background** — skin-coloured backgrounds (beige walls,
wood) pass the chroma test; enable step 5 (landmark hull) to limit the mask to
the hand.

**Vision mask is empty** — steps 7–9 need a mask from step 3 or 5; with only
steps 1, 2 or 4 no mask is produced.

**MediaPipe model download** — on the first camera run the app auto-downloads
`artifacts/gesture_recognizer.task`; ensure internet access is available.

---

## 12. Project structure

```text
main.py                        CLI entrypoint
src/
  data/                        ingest · feature extraction · split
  model/
    classifiers/               svc.py · random_forest.py · cnn.py
    train.py                   orchestrates training + artifact saving
    evaluate.py                accuracy + classification report
  inference/
    camera.py                  webcam capture + MediaPipe + 28×28 crop
    csv_source.py              offline feature source from CSV row
    predict.py                 load_model · predict_sign
  vision/
    pipeline.py                VisionPipeline · step selection (parse_steps)
    segment.py                 YCrCb/Otsu skin mask · morphology · landmark hull
    filters.py                 unsharp mask · denoise · mask feathering
    compose.py                 background replacement · center + pad
    normalize.py               hand intensity normalisation
    augment.py                 photometric augmentation for training
    protocol.py                HandPreprocessor protocol
tests/                         pytest suite mirroring src/
docs/                          vision-preprocessing.md · LaTeX report
data/                          Sign Language MNIST CSVs (gitignored)
artifacts/                     trained model files (gitignored)
diagrams/                      architecture diagram
```
