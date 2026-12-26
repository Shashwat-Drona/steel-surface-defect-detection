"""Compare ONNX Runtime with PyTorch on one validation image per class."""
import json
from utils import CLASSES, DATA, METRICS, MODELS
from train_classifier import load_best, transform
from train_yolo import detector
import numpy as np
import onnxruntime as ort
from PIL import Image
import torch


def session(filename):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(MODELS / filename), options, providers=["CPUExecutionProvider"])


def compare(runtime, tensor, reference, tolerance):
    actual = runtime.run(None, {runtime.get_inputs()[0].name: tensor.numpy()})[0]
    expected = reference.numpy()
    assert np.isfinite(actual).all() and actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=1e-4)
    return float(np.max(np.abs(actual - expected)))


if __name__ == "__main__":
    classifier, size = load_best("cpu")
    preprocess = transform(size)
    yolo = detector().model.cpu().eval()
    classifier_ort = session("classifier.onnx")
    yolo_ort = session("detector.onnx")
    side = yolo_ort.get_inputs()[0].shape[-1]
    errors = {}
    with torch.inference_mode():
        for label in CLASSES:
            path = sorted((DATA / "classification/val" / label).glob("*.jpg"))[0]
            image = Image.open(path).convert("RGB")
            x = preprocess(image).unsqueeze(0)
            # NEU-DET inputs are square, so letterboxing needs no padding.
            rgb = np.array(image.resize((side, side)))
            y = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
            errors[path.name] = {
                "classifier_max_abs": compare(classifier_ort, x, classifier(x), 1e-4),
                "detector_max_abs": compare(yolo_ort, y, yolo(y)[0], 0.002),
            }
    METRICS.mkdir(exist_ok=True, parents=True)
    (METRICS / "onnx_check.json").write_text(json.dumps(errors, indent=2))
    print("Both exports passed on", len(errors), "validation images.")
