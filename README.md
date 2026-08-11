# Construction Site Safety Monitor

A computer vision system that looks at a photo or live camera feed of a construction site and tells you who is and isn't wearing required safety gear.

## 1. What problem this solves

On a real construction site, checking that every worker is wearing a hard hat, safety vest, and mask is normally done by a person walking around — slow, occasional, and easy to miss things. This project automates that check: point a camera (or feed it a photo) and it draws a box around every hard hat, missing hard hat, mask, missing mask, vest, missing vest, and person it finds, then reports a compliance percentage.

It does **not** replace a safety officer. It's a detection tool — it flags what it sees so a person (or an alarm system) can act on it faster and more consistently than manual spot-checks allow.

## 2. How it works, in plain terms

The core is an **object detector** — a model that looks at an image and answers two questions for everything interesting in it: *"where is it?"* (a bounding box) and *"what is it?"* (a class label, like `Hardhat` or `NO-Hardhat`), along with *how sure* it is (a confidence score, 0–100%).

We use **YOLOv8** (You Only Look Once, version 8), a fast, well-established open-source detector, starting from a version already pretrained on millions of general photos (`yolov8n.pt`), and **fine-tuning** it — continuing its training — on construction-site-specific photos so it learns what hard hats, vests, and masks look like specifically.

The pipeline has four stages:

```
1. Raw dataset (images + hand-labeled boxes)
        │
        ▼
2. prepare_*.py  →  converts labels into the format YOLO expects,
                     splits into a "train" set (used to learn) and
                     a "val" set (used to check progress honestly)
        │
        ▼
3. train_detector.py  →  fine-tunes yolov8n.pt on the train set,
                          producing a new model file: best.pt
        │
        ▼
4. detect.py / app.py  →  runs best.pt on a new image or live camera
                           feed and draws the results
```

## 3. Datasets used

Two separate public datasets were combined for different reasons — no single public dataset covers every PPE item we wanted.

### Dataset A — Hard Hat Detection (Kaggle: `andrewmvd/hard-hat-detection`)
- 5,000 images, PASCAL VOC XML annotations
- Classes: `helmet`, `head` (a bare head — i.e. **not** wearing a helmet), `person`
- `person` boxes only appear in ~3% of images — too sparse to train reliably, so it's effectively unusable as a class here even though it's present in the data

### Dataset B — Construction Site Safety Image Dataset (Kaggle: `snehilsanyal/construction-site-safety-image-dataset-roboflow`)
- ~2,800 images, already in YOLO format with a train/valid/test split
- Original 10 classes: `Hardhat`, `NO-Hardhat`, `Mask`, `NO-Mask`, `Safety Vest`, `NO-Safety Vest`, `Person`, `Safety Cone`, `machinery`, `vehicle`
- We kept the 7 PPE-relevant classes and dropped `Safety Cone` / `machinery` / `vehicle` (site hazards/equipment, not worker PPE)
- This is the dataset that adds vest and mask detection on top of hard hats

### What's still missing
**Gloves and shoes/boots are not covered.** Neither dataset labels them, and they're genuinely rare in public PPE datasets. Adding them would require finding a specialized dataset or manually labeling new images — not something either existing dataset can provide.

## 4. Files in this project

| File | Purpose |
|---|---|
| `prepare_data.py` | Converts Dataset A's XML annotations into YOLO `.txt` format, splits train/val. Produces `dataset/`. |
| `prepare_ppe_data.py` | Filters and remaps Dataset B's classes (drops non-PPE classes, renumbers), splits train/val. Produces `dataset_ppe/`. |
| `train_detector.py` | Fine-tunes `yolov8n.pt` on a given dataset (`--data path/to/data.yaml`). Saves the best checkpoint as `best.pt`. |
| `detect.py` | Command-line tool: run a trained model on one image, save an annotated copy, print detections. |
| `app.py` | The web interface (Streamlit) — upload an image, pick a sample, or use a live camera; see boxes, confidence scores, and a compliance dashboard. |
| `archive/` | Raw downloaded datasets (both A and B). |
| `dataset/`, `dataset_ppe/` | Cleaned, YOLO-formatted versions of A and B, ready for training. |
| `runs/` | Training output — logs, charts, and the trained model weights (`runs/**/weights/best.pt`). |

## 5. How a "confidence score" and "compliance %" work

Every detected box comes with a confidence score (e.g. `helmet 0.87` = the model is 87% sure that box is a helmet). The **confidence threshold** slider in the app hides anything below a chosen cutoff — raise it to see only the model's most certain detections, lower it to see everything it considered.

**Compliance %** is calculated per PPE item as:

```
compliance % = (count of "has it" boxes) / (count of "has it" + "missing it" boxes) × 100
```

e.g. if the model sees 4 `Hardhat` boxes and 1 `NO-Hardhat` box in a photo, that's 80% hard-hat compliance for that image.

## 6. Current status (as of this writing)

- **Hard-hat-only model**: trained and verified end-to-end on an 800-image subset. Helmet detection mAP50 = 0.906, head (no-helmet) mAP50 = 0.873 — both strong. Person detection essentially doesn't work (mAP50 = 0.015) due to sparse labels.
- **Multi-class PPE model** (hardhat/mask/vest + their "missing" counterparts + person): pipeline built and verified on an 800-image subset; a training run is in progress to confirm real-world detection of vest and mask, not just hard hats.
- **Web app**: running locally at `http://localhost:8502`, supports image upload, sample images, and live webcam detection, with an auto-adapting compliance dashboard that works with either model above.

## 7. Known limitations

- **CPU-only training.** This machine has no GPU, so training is slow (roughly 10x slower than a GPU would be). Subset runs (a few hundred to ~1,000 images, 10 epochs) are used to validate the pipeline quickly; a full run on the complete dataset with more epochs would take hours.
- **No gloves/shoes detection**, as noted above — would need new data.
- **Sparse classes underperform.** Any class with too few labeled examples (like `person` in Dataset A) will not be detected reliably no matter how the code is tuned — this is a data problem, not a model problem.
- **Live camera mode requires the app to run on the same machine as the webcam** — it won't work if the app is accessed remotely over a network from a different device.

## 8. Real-world use of this kind of system

Automated PPE detection is typically deployed as:
- A live feed at a site entrance or hazardous zone, flagging non-compliant workers before/as they proceed.
- Retrospective analysis of security camera footage to produce compliance reports for site managers or safety audits.
- A trigger for alerts (sound, light, access-control lock-out) when someone without required PPE enters a monitored zone.

It's a tool to make safety monitoring more **consistent and scalable** — a camera doesn't get tired or distracted — but it's not a substitute for enforcement, training, or human judgment. False positives/negatives mean it should support a safety officer's decisions, not fully replace them.
