# YOLOv1-style Object Detector from Scratch (PyTorch)

A single-stage object detector built step by step in PyTorch and trained on **Pascal VOC 2007 + 2012**. The target encoding, detection head, loss function, decoding / NMS and the mAP evaluation are all written by hand. Only the **ImageNet-pretrained ResNet-34 backbone** comes from torchvision.

> **67.1 mAP@0.5** on VOC2007 test (VOC07 11-point AP), after 40 epochs on a single Colab T4. The original YOLOv1 paper reports 63.4 mAP on the same benchmark. See [Results](#results) for per-class numbers and caveats.

![Predictions vs ground truth on the 10-image overfit test](assets/overfit_predictions.png)

*Overfit sanity test: predictions (red, dashed) against ground truth (green) on 10 training images. This checks that the encode, model, loss and decode pipeline is consistent. It says nothing about generalisation; see the mAP results below.*

## Contents

- [How it works](#how-it-works)
- [Training setup](#training-setup)
- [Results](#results)
- [Development notes](#development-notes)
- [Limitations](#limitations)
- [Reproducing](#reproducing)
- [Next steps](#next-steps)
- [Repository layout](#repository-layout)

## How it works

### Output format

The image is divided into a 7 x 7 grid. Each cell predicts **B = 2** boxes (`x, y, w, h, confidence`) plus **20** class scores, so the network output is `7 x 7 x 30`. The target for each image is a `7 x 7 x 25` grid holding `[x, y, w, h, objectness, one-hot class]` per cell.

### Model

- **Backbone:** ImageNet-pretrained ResNet-34 without its pooling and classifier layers (448 x 448 input gives a 14 x 14 x 512 feature map).
- **Head, trained from scratch:** stride-2 3 x 3 conv (14 x 14 to 7 x 7), a second 3 x 3 conv (both with BatchNorm and LeakyReLU), then a 1 x 1 conv producing the 30 values per cell. It is fully convolutional, unlike the large fully-connected layers of the original YOLOv1.

### Target encoding

Each ground-truth box is converted to centre and size, normalised to 0-1. The cell containing the box centre becomes responsible for the object and stores the centre offset inside the cell, the size relative to the whole image, an objectness flag and the class. If two object centres share a cell, only the first is kept (a known YOLOv1 limitation).

### Loss

Sum-squared error with four parts, averaged over the images in a batch:

1. **Coordinates** (object cells, responsible box): error on `x, y` and on `sqrt(w), sqrt(h)`, weighted by `lambda_coord = 5`.
2. **Object confidence** (responsible box): the target is the box's IoU with the ground truth.
3. **No-object confidence**, weighted by `lambda_noobj = 0.5`: both boxes in empty cells, and the non-responsible box in object cells, are pushed to 0.
4. **Class probabilities** (object cells).

The responsible box is the one of the two with the higher IoU against the ground truth.

Differences from the paper: sigmoid is applied to box values and confidence and softmax to class scores, and the non-responsible box is also penalised in object cells (without that term, the unused second box kept a high confidence at an arbitrary position, producing boxes that matched nothing).

### Decoding

Per box: score = objectness x class probability, a confidence threshold, then per-class non-max suppression (IoU 0.5).

### Evaluation

A hand-written VOC07 evaluation (11-point AP at IoU 0.5, objects flagged *difficult* ignored), cross-checked against `torchmetrics.detection.MeanAveragePrecision`.

## Training setup

| Item | Value |
|---|---|
| Train data | VOC2007 trainval + VOC2012 trainval (16,551 images) |
| Test data | VOC2007 test (4,952 images) |
| Input size | 448 x 448 |
| Augmentation | colour jitter, random scale (0.75-1.25x) and shift (up to 15%), horizontal flip; boxes transformed to match |
| Optimizer | AdamW, weight decay 1e-4 |
| Learning rates | head 3e-4, backbone 3e-5 |
| Schedule | 1 epoch linear warm-up, cosine decay to 1% of the peak |
| Batch size / epochs | 32 / 40 (backbone frozen for the first 2 epochs) |
| Precision | float16 autocast with GradScaler, loss in float32, gradient clipping at 10 |
| Hardware | Google Colab T4, about 8 minutes per epoch |

Checkpoints are written to Google Drive every epoch (`last.pt` for resuming, `best.pt` for the lowest validation loss), so training survives Colab disconnects. The final epochs settled at a train loss of about 1.2 and a validation loss of about 1.93.

![Augmented training samples with their boxes](assets/augmentation_check.png)

*Augmentation check: random training samples with their transformed boxes.*

## Results

VOC2007 test, best checkpoint, 40 epochs:

| Class | AP, own implementation (VOC07 11-point) | AP, torchmetrics (COCO-style 101-point) |
|---|---:|---:|
| aeroplane | 68.7 | 71.8 |
| bicycle | 74.0 | 76.3 |
| bird | 71.2 | 73.0 |
| boat | 54.8 | 55.9 |
| bottle | 39.1 | 37.8 |
| bus | 75.1 | 76.1 |
| car | 75.4 | 76.9 |
| cat | 85.8 | 87.2 |
| chair | 44.8 | 44.8 |
| cow | 71.9 | 74.0 |
| diningtable | 61.8 | 63.3 |
| dog | 79.9 | 82.7 |
| horse | 78.7 | 81.5 |
| motorbike | 75.6 | 78.2 |
| person | 65.1 | 67.6 |
| pottedplant | 37.1 | 35.9 |
| sheep | 67.6 | 71.3 |
| sofa | 66.3 | 67.8 |
| train | 81.1 | 83.6 |
| tvmonitor | 67.6 | 69.8 |
| **mAP@0.5** | **67.1** | **68.8** |

- **Own implementation** follows the VOC07 protocol (11-point interpolation) and is the number to compare with the YOLOv1 paper (63.4 mAP). The comparison is indicative, not like-for-like: this model uses a ResNet-34 backbone and a convolutional head instead of the paper's network.
- **torchmetrics** uses COCO-style 101-point interpolation and greedy matching, which gives a slightly higher score. The 1-2 point gap between the two is expected.

**Strongest:** cat, train, dog, horse (large, usually isolated objects). **Weakest:** pottedplant, bottle, chair, boat (small, thin or cluttered). That pattern is consistent with the 7 x 7 grid and the one-object-per-cell limit, although this was not isolated with an ablation.

### Caveat on checkpoint selection

`best.pt` was chosen by validation loss on the VOC2007 test split, the same split used for the final mAP. The validation loss was flat over the last epochs, so the effect should be small, but a held-out split taken from trainval would give a cleaner number.

## Development notes

The 10-image overfit test (loss from about 17 down to 0.06) caught real problems before any long training run:

- **Saturated confidence outputs:** the raw confidence logits ran into the hundreds, the sigmoid went flat and the loss froze at a constant value. Tracking the raw confidence range during the overfit run made this visible, and it was fixed before full training.
- **Unconstrained second box:** the loss looked fine (0.05) while the plotted predictions did not line up with the ground truth, because the non-responsible box received no gradient. Adding the no-object penalty for that box fixed it.

Lesson: a low loss is not proof of correct predictions. Decoding the predictions and drawing them on the images is a separate check worth doing early.

## Limitations

- One object per grid cell and a coarse 7 x 7 grid: crowded scenes and small objects suffer.
- Trained on VOC only (20 classes).
- No inference script yet, only the evaluation code in the notebook.

## Reproducing

1. Open `YOLO.ipynb` in Google Colab and select a GPU runtime (a T4 was used).
2. Run the cells from top to bottom. VOC is downloaded through torchvision (about 3 GB in total). Set `CKPT_DIR` if you want checkpoints somewhere other than `MyDrive/yolo_voc`.
3. Full training takes roughly 5-6 hours on a T4. If the session dies, re-run the setup cells and training resumes from `last.pt`.
4. The evaluation cells at the end load `best.pt` and print per-class AP.

Dependencies: `torch`, `torchvision`, `numpy`, `matplotlib`, `torchmetrics`, `pycocotools`.

## Next steps

1. **S = 14 grid:** set `S = 14` and drop the stride-2 in the head's first conv so the head works on the 14 x 14 feature map directly. Fewer cell collisions and better small objects.
2. **Anchors:** let each cell predict several objects (YOLOv2-style).
3. **Multi-scale features:** an FPN-style neck, stronger augmentation such as mosaic, a larger backbone.
4. An inference script for arbitrary images.

## Repository layout

```
YOLO.ipynb     # full pipeline: data, model, loss, training, evaluation
README.md
assets/        # figures used in this README
```
