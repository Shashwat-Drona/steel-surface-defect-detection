from utils import MODELS, arguments
from train_classifier import load_best
from train_yolo import detector


if __name__ == "__main__":
    args = arguments(yolo=True)
    import torch
    import onnx
    model, size = load_best("cpu")
    path = MODELS / "classifier.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, size, size), str(path),
                      opset_version=17, dynamo=False, input_names=["image"], output_names=["logits"])
    onnx.checker.check_model(str(path))
    exported = detector().export(format="onnx", imgsz=args.imgsz, device="cpu", simplify=False, opset=17)
    onnx.checker.check_model(str(exported))
    print("Checked", path, exported)
