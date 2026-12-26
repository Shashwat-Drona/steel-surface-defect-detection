import argparse
import gc
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODELS = OUT / "models"
METRICS = OUT / "metrics"
CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
SPLITS = ["train", "val", "test"]
os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(ROOT / ".ultralytics"))


def require_file(path):
    if not path.is_file():
        raise SystemExit(f"Missing local file: {path}. See README for setup.")
    return path


def cuda():
    try:
        import torch
    except ImportError:
        raise SystemExit("PyTorch missing. Install CUDA PyTorch and torchvision using https://pytorch.org/get-started/locally/") from None
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Check NVIDIA driver and install the Windows pip CUDA build of torch and torchvision from https://pytorch.org/get-started/locally/")
    print("GPU:", torch.cuda.get_device_name(0))
    print("Close GPU-heavy browsers and games. Try --workers 0 for DataLoader errors.")


def arguments(yolo=False, classifier_training=False, detector_training=False):
    parser = argparse.ArgumentParser()
    if detector_training:
        parser.add_argument("--fine-tune", action="store_true",
                            help="Start from detector.pt and keep the new model separate.")
    if classifier_training:
        parser.add_argument("--smoke", action="store_true",
                            help="Use 8 training and 2 validation images per class and save under outputs/smoke/")
    parser.add_argument("--batch", type=int, default=16 if yolo else 32)
    parser.add_argument("--epochs", type=int, default=50 if yolo else 15)
    parser.add_argument("--imgsz", type=int, default=640 if yolo else 224)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch, args.epochs, args.imgsz) < 1 or args.workers < 0:
        parser.error("Use positive sizes and epochs, and nonnegative workers.")
    return args


def retry(train, args):
    import torch
    while True:
        try:
            return train(args)
        except RuntimeError as error:
            if args.batch == 1 or "cuda out of memory" not in str(error).lower() and not isinstance(error, torch.cuda.OutOfMemoryError):
                raise
        # Release the failed attempt's traceback before clearing GPU memory.
        gc.collect()
        torch.cuda.empty_cache()
        args.batch //= 2
        print("CUDA out of memory. Restarting with batch", args.batch)
