# SGGF-Net

SGGF-Net estimates dairy goat body condition scores (BCS) from overhead RGB images. It classifies seven scores from 2.00 to 3.50 in 0.25-point increments.

This implementation follows *Automated Body Condition Scoring of Dairy Goats from Overhead RGB Images Using Segmentation-Guided Geometric–Visual Fusion* by Yongliang Zhang, Keyuan Wang, Yue Yang, and Nan Geng. The repository contains source code. The study images, historical split, and trained checkpoints are needed to verify the reported results.

## Install

Use Python 3.10 or newer and a compatible PyTorch/torchvision pair. For GPU use, install the pair for your CUDA environment before installing this package. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```bash
python -m pip install ".[segmentation]"
sggf-net --help
```

Run `python -m pip install .` if you already have binary trunk masks. The segmentation extra installs Ultralytics for YOLO11n-seg training and inference.

## Train or evaluate YOLO11n-seg

Prepare an Ultralytics instance-segmentation dataset with polygon annotations for class `0` (whole goat) and class `1` (trunk). The trunk annotation excludes the head, neck, limbs, and tail. Each label line contains a class index followed by normalized polygon vertex coordinates. Place images and labels in parallel `images/{train,val,test}` and `labels/{train,val,test}` directories. List the partitions and class names in `data/goat_seg.yaml` using the Ultralytics dataset format. [Ultralytics segmentation dataset format](https://docs.ultralytics.com/datasets/segment/)

```bash
sggf-net train-seg --dataset data/goat_seg.yaml --output runs/goat_seg
sggf-net evaluate-seg --dataset data/goat_seg.yaml --seg-weights runs/goat_seg/weights/best.pt
```

The first command initializes from generic YOLO11n-seg weights and fine-tunes on the goat annotations. Keep the BCS test images out of the segmentation training set. Run `evaluate-seg --help` for the evaluation options. To use a previously trained two-class checkpoint, pass it to `--seg-weights` in data preparation and prediction. Supply the class IDs with `--goat-class` and `--trunk-class` if your dataset uses the reverse order.

## Prepare the BCS dataset

Create `data/bcs.csv` as a UTF-8 CSV with one image and score per row. Paths resolve relative to the CSV directory. All coordinates refer to the stored image pixels, with the origin at the upper-left.

| Column | Contents |
| --- | --- |
| `image` | Path to the source RGB image. |
| `bcs` | Reference score from 2.00 to 3.50 in 0.25-point increments. |
| `split` | Optional `train`, `val`, or `test`. Supply a value in every row to retain your partition. |
| `mask` | Optional path to a same-size binary trunk mask. Foreground pixels are 1 or 255 and background pixels are 0. A row with no mask uses the segmentation checkpoint. |
| `cranial_x`, `cranial_y` | Optional pixel coordinates of a point toward the cranial end. Supply both coordinates to orient the PCA axis cranial-to-caudal. |

```bash
sggf-net prepare --manifest data/bcs.csv --seg-weights runs/goat_seg/weights/best.pt --output data/prepared
```

Omit `--seg-weights` when every image has a mask. The command writes `index.csv`, `geometry.npz`, and the masked RGB crops to `roi/`. One trunk is used per image, matching the single score per record. The automatic stage prioritizes trunk masks with at least 50% of their area contained in a whole-goat mask and then selects the highest confidence. Review multi-goat images or provide the scored animal's trunk mask.

When the split column is blank or absent, a seeded stratified image-level partition uses 20% per class for testing and 20% of the remaining data for validation, rounded up where each class has enough samples. Each represented class retains at least one training image. If only train and test assignments are supplied, validation is drawn exclusively from the supplied training rows. Provide the original image assignments to reuse the paper's partition or supply animal-disjoint assignments when identifiers are available.

## Train, evaluate, and score

```bash
sggf-net train --data data/prepared --output runs/sggf
sggf-net evaluate --data data/prepared --checkpoint runs/sggf/best.pt --output runs/sggf_test
sggf-net predict --image data/images/frame_0001.jpg --seg-weights runs/goat_seg/weights/best.pt --checkpoint runs/sggf/best.pt
```

For mask-based prediction, replace the segmentation argument with `--mask` and the corresponding mask path. Supply `--cranial-xy X Y` when the checkpoint expects point-oriented geometry. The JSON response includes the predicted score, the trunk box in source pixels as `[x_min, y_min, x_max_exclusive, y_max_exclusive]`, and six cumulative threshold probabilities for the full model.

Training uses AdamW with cosine learning-rate decay. [training.json](src/sggf_net/training.json) defines the default hyperparameters. Pass `--config` with a JSON file containing any settings you want to override. MobileNetV3-Small and image-only comparison backbones use ImageNet weights by default. Set `imagenet_pretrained` to `false` to initialize offline. Each run stores the effective settings, validation history, and checkpoint with the lowest validation MAE, using higher macro-F1 to resolve ties. The test partition is read by the evaluation command.

Evaluation writes per-image predictions and a JSON report with the confusion matrix, per-class metrics, macro and weighted averages, MAE in BCS units, quadratic weighted kappa, and accuracy within 0.25 BCS units. Macro metrics cover all seven scores, and QWK is JSON `null` if the marginal distributions make it undefined.

The default `--variant sggf` runs the full model. The paper's comparison and ablation architectures are available through `geometry`, `mobilenet`, `resnet18`, `efficientnet_b0`, `concat`, and `gated_softmax`. These variants use seven-class cross-entropy. The concatenation variant connects the 192 combined features directly to its classification layer.

Use `benchmark` with the same image and checkpoint arguments as `predict` to measure batch-one latency on your hardware. It times segmentation when requested, geometry and ROI preparation, and BCS prediction. File I/O and checkpoint loading happen before timing.

## Implementation details

- The segmentation input is aspect-ratio preserving and padded to 640 × 640 using pixel value 114. PCA and cross-section measurement operate on this mask grid. The visual branch aligns the same trunk to the source image, uses black background and padding, crops to its bounding box, and letterboxes to 224 × 224 before ImageNet channel normalization.
- PCA uses foreground pixel centers and the full longitudinal extent. With a cranial point, the indexed sections start at the cranial end. Otherwise, the dominant image-coordinate component of the PCA axis points in the positive direction, so the first and last regions describe relative image positions.
- Transverse sections intersect pixel-cell boundaries at 101 positions. The width profile uses the difference of the lateral offsets divided by the projected length. Missing or disjoint sections are interpolated between measured edges, with the nearest measured edge used at either endpoint. The implementation requires at least 91 measured samples and rejects gaps longer than five sections.
- The regional intervals are `[0.10, 0.35)`, `[0.35, 0.65)`, and `[0.65, 0.90]`. The descriptors use population CV, a 1e-8 denominator constant, and mean absolute curvature from cubic Savitzky–Golay derivatives with an 11-point window. Asymmetry is the mean absolute midpoint offset from the PCA axis over `[0.10, 0.90]` divided by trunk length. Descriptor scaling is fitted on training rows and saved in the scoring checkpoint.
- The width encoder produces 32 features from the 101-point profile, and SGGPM maps these features and the 12 descriptors into 64 dimensions. MobileNetV3-Small projects its 576 pooled features into 128 dimensions. AGFFM applies two independent feature-wise gates and emits a 64-dimensional vector.
- CORAL uses one weight vector and six descending biases, parameterized with positive softplus gaps. Binary cross-entropy is averaged over all samples and thresholds. The predicted index counts probabilities strictly above 0.5.

The manuscript leaves preprocessing, threshold ordering, and training settings partly unspecified. The choices documented here are the defaults for this release.

## Simulated training example

See the [simulated training example](examples/simulated_training/README.md) for the class counts, calculated default split, and labeled synthetic training curves. The example includes CSV source data and an Excel workbook.

The [animal-grouped ablation example](examples/simulated_ablation/README.md) fits five scoring models to generated embeddings. It includes the animal and visit assignments, predictions for each held-out record, and metrics for the five models on that shared split.

## Tests and license

```bash
python -m pip install ".[test]"
python -m pytest -q
```

The tests use synthetic masks and check the geometry, model dimensions, ordinal decoding, metrics, and training and inference workflow.

This source code is licensed under AGPL-3.0-only. [License](LICENSE)
