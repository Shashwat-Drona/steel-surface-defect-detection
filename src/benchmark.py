"""Compare image-level predictions and latency on the same test files."""
import json
from time import perf_counter
from utils import CLASSES, DATA, METRICS, arguments
from train_classifier import load_best, transform
from train_yolo import detector


if __name__ == "__main__":
    args = arguments(yolo=True)
    import torch
    from PIL import Image
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, size = load_best(device)
    preprocess = transform(size)
    yolo = detector()

    def classify(image):
        tensor = preprocess(image).unsqueeze(0).to(device)
        return model(tensor).argmax(1).item()

    def detect(image):
        boxes = yolo.predict(image, imgsz=args.imgsz, device=device, conf=.25, verbose=False)[0].boxes
        if not len(boxes):
            return -1
        return int(boxes.cls[boxes.conf.argmax()].item())

    paths = sorted((DATA / "classification/test").glob("*/*.jpg"))
    report = {}
    with torch.inference_mode():
        for name, predict in [("classifier", classify), ("yolo", detect)]:
            predict(Image.open(paths[0]).convert("RGB"))  # Warm up before timing.
            elapsed = correct = missed = 0
            for path in paths:
                image = Image.open(path).convert("RGB")
                start = perf_counter()
                index = predict(image)
                if device == "cuda":
                    torch.cuda.synchronize()
                elapsed += perf_counter() - start
                correct += index == CLASSES.index(path.parent.name)
                missed += index == -1
            report[name] = dict(accuracy=correct/len(paths), no_prediction=missed,
                                ms_per_image=1000*elapsed/len(paths), device=device)
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "comparison.json").write_text(json.dumps(report, indent=2))
    print(report)
