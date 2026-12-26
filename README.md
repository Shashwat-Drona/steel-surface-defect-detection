# Visual Defect Detection for Manufacturing

## Lamina inspection console

Run `.\run.cmd demo` from this folder to start the FastAPI server and open [Lamina](http://127.0.0.1:8765/). Use `.\run.cmd server` to skip launching a browser. Press Ctrl+C in the terminal to stop the server. The original Streamlit app is still available via `.\run.cmd legacy`.

- **Inspect** an uploaded JPEG, PNG or WebP, or pick a test image. Toggle the detection overlay, original or Grad-CAM. Zoom and drag to inspect small features. Click a region to highlight it. Assign severity manually. Report opens the browser print dialog where you can save a PDF. PNG exports the selected view.
- **Batch** accepts up to 100 images at a time. Each file may be up to 16 MB and 16 megapixels. Review individual results, export CSV or save successful records together. If browser memory is limited, work in smaller groups.
- **Video** accepts browser-decodable recordings and webcam input. Use Chrome or Edge and allow camera access only when needed. Recorded files are sampled at 5 FPS. The silent WebM export captures the processing session, so playback duration can vary with hardware. Save the CSV for source frame times. Long captures use browser memory. Stop recording before switching views.
- **History** stores explicitly saved images, severity and scores in IndexedDB for the current browser profile and address. Saving the same inspection again updates that record. Clearing site data removes local history. CSV does not contain original images. Delete sensitive records when finished.

### Local API

The server binds to 127.0.0.1 only. Do not expose this unauthenticated development service on a network. GET /api/status returns model readiness, device, class names and available test filenames. POST /api/inspect accepts raw image bytes. Add ?frame=true to skip classification and Grad-CAM or ?threshold=0.25 to filter detections. The default API cutoff is 0.05 so the dashboard can change its own threshold instantly. Inspect the schema at /openapi.json.

```powershell
curl.exe -H "Content-Type: image/jpeg" --data-binary "@data/classification/test/scratches/scratches_172.jpg" "http://127.0.0.1:8765/api/inspect?threshold=0.25"
```

Each box contains left, top, right, bottom in original pixels, confidence and zero-based class index. Scores follow the classes array. The cam field is a base64 JPEG. Threshold changes affect the detector only. Use `.\run.cmd check` for API, model export and legacy UI checks. The tests require prepared data and trained weights.

[Technical report](docs/inspection-report.md) · [Architecture](docs/architecture.svg) · [Clean surface validation plan](docs/acceptance.md)

ResNet18 predicts one steel surface defect class per image. YOLOv8n locates individual defects. NEU-DET contains no dedicated healthy class, so neither model establishes that a part is defect-free.

### First run after cloning

The repository contains source code and documentation. Datasets, trained weights, exported models and generated reports stay local. Follow **Fresh installation**, then prepare the data and train both models. If you already have the trained files, place `classifier.pth` and `detector.pt` under `outputs/models/` to use the demo with your own images. The sample picker requires the prepared test split.

## Measured results on the RTX 3050

The shared test split contains 270 images. ResNet18 trained for 15 epochs and correctly classified 269 images (99.63% accuracy, 99.63% macro F1). YOLOv8n trained for 10 epochs at 640 pixels and batch 16, followed by 10 additional epochs at the same size and batch.

| Test metric | Original YOLO | Selected YOLO |
| --- | ---: | ---: |
| mAP50 | 70.08% | 75.83% |
| mAP50–95 | 39.27% | 41.32% |
| Precision | 68.16% | 69.03% |
| Recall | 64.62% | 71.26% |
| Crazing AP50 | 27.34% | 38.63% |
| Image label accuracy | 91.48% | 89.26% |

At the 0.25 confidence threshold, the selected detector matched 241 filenames and returned no boxes for 27 images. Use ResNet18 for image classification and YOLO for localization. Mean GPU latency including preprocessing was 4.62 ms for ResNet18 and 10.83 ms for YOLO in the final benchmark. Hardware load affects timings. Crazing remains the weakest class. Factory deployment needs independent testing on clean steel and representative defects.

### Detector selection and verification

I compared checkpoints on the validation split at 640 pixels and batch 4. The original achieved 36.93% mAP50–95. A separate 15-epoch trial at 416 pixels and batch 4 reached 30.71%. The selected 640-pixel trial reached 38.43%. Both trials started from the same original detector. Test results were already available for the baseline, so this comparison is not a new blind test.

The original checkpoint and reports are in outputs/baseline_10/. The validation reports are in outputs/metrics/validation_416.json and validation_selection.json. In those reports detector.pt means the original and candidate.pt means the trial. The winning candidate has since been copied to outputs/models/detector.pt. See outputs/metrics/yolo_test-2/ for test prediction images and curves.

To reproduce the selected trial after training the original 10 epochs, run the following from the project folder before replacing detector.pt. Fine-tuning writes candidate.pt separately.

```powershell
..\.venv\Scripts\python.exe src/train_yolo.py --fine-tune --epochs 10 --imgsz 640 --batch 16 --workers 0
..\.venv\Scripts\python.exe src/compare_detectors.py --batch 4 --workers 0
```

Run `.\run.cmd check` to compare ONNX and PyTorch raw outputs on one validation image per class and exercise the Streamlit controls. The demo includes a PNG download, per-class scores and a table of bounding boxes in pixels.

## Windows setup

### Existing workspace

From PowerShell in defect-detection, use `.\run.cmd demo` to open the trained models. Upload an image or choose a test image. The launcher finds .venv here or one folder above, so activation is optional.

To retrain, close GPU-heavy apps first. Run `.\run.cmd smoke` for two epochs on 48 training and 12 validation images. It writes to outputs/smoke/. Then `.\run.cmd classifier` and `.\run.cmd yolo` train and evaluate the respective models. The launcher uses zero workers for Windows and 50 epochs for YOLO by default. To reproduce the shorter 10-epoch detector run, use `..\.venv\Scripts\python.exe src/train_yolo.py --workers 0 --epochs 10` followed by `..\.venv\Scripts\python.exe src/evaluate_yolo.py --workers 0 --batch 4`. Run `.\run.cmd finish` to benchmark and export both trained models. Retraining replaces the saved model for that stage.

### Fresh installation

Run commands from this defect-detection directory. No setup downloads were performed. Use a Python 3.12 virtual environment and select it in your editor.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install a matching CUDA build of torch and torchvision using the [PyTorch Windows pip selector](https://pytorch.org/get-started/locally/) for your NVIDIA driver. Then install the remaining packages with `python -m pip install -r requirements.txt`. For an offline PC, place matching Windows Python 3.12 wheels including CUDA torch, torchvision and all dependencies in wheels/ and use `python -m pip install --no-index --find-links wheels -r requirements.txt` instead.

Save these pretrained files manually in outputs/models/ before training.

- [resnet18-f37072fd.pth](https://download.pytorch.org/models/resnet18-f37072fd.pth) contains ImageNet weights.
- [yolov8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) contains COCO weights.

Training checks CUDA and prints the GPU name. Close GPU-heavy browsers and games on the 6 GB RTX 3050. Both trainers halve the batch and restart from pretrained weights on CUDA memory exhaustion. If batch 1 still fails, reduce --imgsz. Try --workers 0 for Windows DataLoader errors. YOLO uses full precision to avoid the extra model used by the automatic mixed precision check.

## Prepare and inspect

The existing ../NEU-DET/ folder is supported directly. For a standalone copy put NEU-DET under data/raw/. Both train and validation contain images/<class>/*.jpg and annotations/*.xml. Keep one raw copy. NEU-DAT is accepted too.

```powershell
python src/prepare_classification.py
python src/prepare_yolo.py
python src/verify_data.py
```

The first command pools the source partitions and writes data/split.csv using seed 42. Each of the six filename classes contributes 210 train, 45 validation and 45 test images. Identical grayscale pixels stay together. patches_101 and patches_105 are duplicates retained in training. This split differs from the published partitions.

The second command consumes that manifest. Some XMLs are in the other source partition and 174 internal filename fields differ from their file stems. Unique file stems pair the records across both partitions. Classification uses the filename prefix even when boxes include other classes. YOLO retains all 4,189 annotations. VOC coordinates are interpreted as one-based inclusive pixels. Each YOLO line stores the zero-based class ID followed by normalized center x, center y, width and height. Class order is in data/yolo/data.yaml. Regenerate the YAML after moving the project because its path is absolute.

Inspect outputs/samples/ for one annotated training image per class. Verification compares both copies with the originals, checks split isolation and reconstructs XML coordinates from the text labels. Run with normal Python because verification uses assertions.

## Train and evaluate

```powershell
python src/train_classifier.py --epochs 15 --batch 32 --imgsz 224 --workers 2
python src/evaluate_classifier.py --imgsz 224
python src/train_yolo.py --epochs 50 --batch 16 --imgsz 640 --workers 2
python src/evaluate_yolo.py --imgsz 640
python src/benchmark.py --imgsz 640
```

Use the same image sizes for training and evaluation. If training reduced the batch, pass that batch to evaluation too. The classifier repeats grayscale across three channels and fine-tunes all layers. Only training uses random flips, rotation and brightness. Best validation accuracy selects classifier.pth. Ultralytics selects best.pt by validation fitness and the trainer copies it to detector.pt. New training runs replace these named checkpoints. Reserve test images for final evaluation.

| Output under outputs/ | Meaning |
| --- | --- |
| metrics/history.csv | Per-epoch classifier loss and accuracy |
| metrics/classifier.json, plots/confusion.png | Test accuracy, precision, recall, F1 and confusion matrix |
| runs/ | YOLO training history, checkpoints and plots |
| metrics/yolo.json | Test precision, recall, mAP50, mAP50–95 and class AP |
| metrics/comparison.json | Shared image accuracy and mean latency after warm-up, excluding file decoding |

IoU measures box overlap. AP50 summarizes precision and recall at IoU 0.50. mAP50–95 averages over classes and thresholds from 0.50 through 0.95. Compare image accuracy separately. The benchmark uses YOLO's highest confidence box at confidence ≥0.25 and counts missing predictions as incorrect. A valid secondary defect can disagree with the filename label. Use detection AP to assess localization.

## Legacy Streamlit demo and export

```powershell
python -m streamlit run app/streamlit_app.py
python src/export_onnx.py --imgsz 640
```

Upload a JPG or PNG. The CPU demo shows the classifier score and detector boxes side by side. Restart the demo after replacing weights. Export checks both ONNX graphs and saves them beside the checkpoints. The classifier expects a batch of one with the same grayscale conversion and ImageNet normalization as training. YOLO expects RGB channels first, letterboxed to the export size and scaled to [0,1]. Apply non-maximum suppression to raw detector predictions. Graph checking does not measure numerical parity.
