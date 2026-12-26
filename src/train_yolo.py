import shutil
from utils import arguments, cuda, retry, require_file, DATA, MODELS, OUT


def detector(filename="detector.pt"):
    weights = require_file(MODELS / filename)
    from ultralytics import YOLO
    return YOLO(str(weights))


def train(args):
    model = detector("detector.pt" if args.fine_tune else "yolov8n.pt")
    settings = {}
    if args.fine_tune:
        # Keep updates small when starting from the trained steel detector.
        settings = dict(optimizer="AdamW", lr0=0.0003, warmup_epochs=1,
                        mosaic=0.25, close_mosaic=5, flipud=0.5)
    model.train(
        data=str(require_file(DATA / "yolo/data.yaml")),
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        workers=args.workers, device=0, seed=42,
        # Disable Ultralytics' AMP check, which may fetch another model.
        amp=False, project=str(OUT / "runs"),
        name="fine_tune" if args.fine_tune else "steel", **settings,
    )
    filename = "candidate.pt" if args.fine_tune else "detector.pt"
    shutil.copyfile(model.trainer.best, MODELS / filename)


if __name__ == "__main__":
    args = arguments(yolo=True, detector_training=True)
    cuda()
    retry(train, args)
