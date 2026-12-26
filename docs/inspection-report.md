# Steel surface inspection
## Technical report

### Objective

An inspector needs to know which surface pattern an image resembles and where to look. Lamina answers these questions separately. A ResNet18 classifier assigns one of six image labels. A YOLOv8n detector locates zero or more regions, including defects of different classes in a single image. A human reviews the result, assigns severity when appropriate and records the inspection.

![Local processing architecture](architecture.svg)

### Data quality and experimental design

NEU-DET contains 1,800 grayscale steel images of 200 × 200 pixels. The original train and validation folders were pooled for a new image-level split with seed 42. Each filename class contributed 210 training, 45 validation and 45 test images. The two stages share a single manifest. The 1,799 distinct pixel arrays include a repeated pair, patches_101 and patches_105, retained together in training. This avoids exact pixel duplicates crossing partitions. No coil, production lot or timestamp metadata was available to establish independence by source.

All 1,800 annotations matched unique image stems across both original partitions. The filename inside 174 XML documents disagreed with its file stem. The converter relies on the unique stems and interprets the Pascal VOC coordinates as one-based, inclusive endpoints. An independent inverse conversion verified all 4,189 saved boxes. Classification follows the filename label. Detection uses all object labels, which can differ from the filename.

### Model development

The classifier repeats the grayscale channel three times, resizes to 224 × 224, and applies ImageNet normalization. Random flips, slight rotations and brightness changes affect training only. All ResNet18 layers were trained with AdamW at 0.0001 for 15 epochs, batch 32. The highest validation accuracy selected the checkpoint.

The detector started with COCO weights. A 10-epoch 640-pixel run with batch 16 provided the starting point for two independent trials. A further 15 epochs at 416 pixels with batch 4 produced 30.71% validation mAP50–95 at 640-pixel evaluation. A further 10 epochs at 640 with batch 16 produced 38.43%, beating the original 36.93%. This latter model was selected by validation mAP50–95. The original test results had already been seen. The final test comparison is therefore descriptive and should be confirmed on an independent dataset.

### Results on 270 test images

| Metric | Baseline detector | Selected detector |
| --- | ---: | ---: |
| Precision | 68.16% | 69.03% |
| Recall | 64.62% | 71.26% |
| mAP50 | 70.08% | 75.83% |
| mAP50–95 | 39.27% | 41.32% |
| Top box matches filename at 0.25 | 91.48% | 89.26% |

AP50 summarizes precision and recall across confidence thresholds with a minimum intersection over union of 0.50. mAP50–95 averages over the six classes and ten overlap thresholds. Ultralytics aggregate precision and recall use its evaluation operating point and can differ from performance at the dashboard threshold.

| Class | AP50 | AP50–95 |
| --- | ---: | ---: |
| Crazing | 38.63% | 15.15% |
| Inclusion | 84.21% | 45.70% |
| Patches | 94.70% | 58.59% |
| Pitted surface | 89.02% | 53.15% |
| Rolled-in scale | 56.00% | 24.21% |
| Scratches | 92.43% | 51.09% |

ResNet18 predicted 269 of 270 filenames correctly, giving 99.63% accuracy and 99.63% macro F1. At confidence 0.25, YOLO matched 241 filenames and returned no boxes on 27 images. Selecting a single box discards secondary findings. The detector improved localization while losing 2.22 percentage points in the filename comparison. This supports retaining both models.

On an RTX 3050 laptop GPU the final benchmark measured 4.62 ms per image for classification and 10.83 ms for detection after warm-up. These timings exclude decoding, network transport, Grad-CAM, rendering and recording. They cannot be used to claim an inspection line speed.

### Interpretation and controls

The attention view computes Grad-CAM from gradients of the top class logit with respect to the final residual feature map. It averages gradients by channel, sums the weighted features, keeps positive values and scales the result for display. Bright regions indicate influence on a class score. Only the detector supplies region coordinates. Class scores are uncalibrated and operator severity is independently assigned.

The API listens on loopback. Original files and scores enter browser storage only after explicit saving. Data is not encrypted by the app. Users of a shared browser profile can see saved records. Batch CSV exports include rejected files. Video totals count observations per frame and cannot identify unique defects across time.

### Limits and next validation

Crazing and rolled-in scale remain the hardest classes. The dataset contains only defect-labelled images. A missing box cannot establish a clean surface. Before enabling automatic acceptance, collect verified clean steel and defect examples under representative lighting and line speeds, reserve unseen production lots, review ambiguous labels, and measure false alarms and misses with the quality team. See the [acceptance plan](acceptance.md).
