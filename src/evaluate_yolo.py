import json
from utils import arguments, DATA, METRICS, CLASSES
from train_yolo import detector


if __name__ == "__main__":
    args = arguments(yolo=True)
    result = detector().val(
        data=str(DATA / "yolo/data.yaml"), split="test",
        imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        project=str(METRICS), name="yolo_test", plots=True,
    )
    box = result.box
    report = dict(mAP50=float(box.map50), mAP50_95=float(box.map),
                  precision=float(box.mp), recall=float(box.mr))
    # AP rows correspond to classes present in test annotations.
    report["classes"] = {name: None for name in CLASSES}
    for row, index in enumerate(box.ap_class_index):
        report["classes"][CLASSES[index]] = dict(AP50=float(box.ap50[row]), AP50_95=float(box.ap[row]))
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "yolo.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
