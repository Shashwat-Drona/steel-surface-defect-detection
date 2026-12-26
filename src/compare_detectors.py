"""Compare two checkpoints at the same inference size without touching test data."""
import json
from utils import DATA, METRICS, CLASSES, arguments
from train_yolo import detector


def validate(filename, args):
    result = detector(filename).val(
        data=str(DATA / "yolo/data.yaml"), split="val",
        imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        project=str(METRICS), name="validation_" + filename.split(".")[0],
        plots=False, verbose=False,
    )
    box = result.box
    return {
        "mAP50": float(box.map50),
        "mAP50_95": float(box.map),
        "AP50": {CLASSES[i]: float(ap) for i, ap in zip(box.ap_class_index, box.ap50)},
    }


if __name__ == "__main__":
    args = arguments(yolo=True)
    scores = {name: validate(name, args) for name in ("detector.pt", "candidate.pt")}
    winner = max(scores, key=lambda name: scores[name]["mAP50_95"])
    report = {"imgsz": args.imgsz, "scores": scores, "winner": winner}
    text = json.dumps(report, indent=2)
    (METRICS / "validation_selection.json").write_text(text)
    print(text)
