"""Local inference. The model lock protects Ultralytics' shared predictor."""
from io import BytesIO
from threading import Lock
from functools import lru_cache
from base64 import b64encode
import time
import numpy as np
import cv2
import torch
from PIL import ImageOps
# Keep Pillow's reader before Ultralytics installs its optional HEIF wrapper.
from PIL.Image import open as open_image
from utils import CLASSES
from train_classifier import load_best, transform
from train_yolo import detector

lock = Lock()
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(2)


@lru_cache(maxsize=1)
def models():
    model, size = load_best(device)
    return model, transform(size), detector()


def decode(data):
    with open_image(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as source:
        if source.format not in ("JPEG", "PNG", "WEBP") or source.width * source.height > 16000000:
            raise ValueError("Use JPEG, PNG or WebP up to 16 megapixels.")
        return ImageOps.exif_transpose(source).convert("RGB")


def classify(image, model, prepare):
    # Compute gradients only for the last convolutional feature map.
    with torch.no_grad():
        x = prepare(image).unsqueeze(0).to(device)
        for layer in list(model.children())[:-2]:
            x = layer(x)
    x.requires_grad_()
    logits = model.fc(model.avgpool(x).flatten(1))[0]
    gradient = torch.autograd.grad(logits.max(), x)[0]
    weights = gradient.mean((2, 3), keepdim=True)
    activation = (weights * x.detach()).sum(1).relu()[0]
    activation /= activation.max().clamp_min(1e-8)
    heat = cv2.resize(activation.cpu().numpy(), (384, 384))
    color = cv2.applyColorMap((heat * 255).astype("uint8"), cv2.COLORMAP_INFERNO)
    base = np.array(image.resize((384, 384)))[:, :, ::-1]
    overlay = cv2.addWeighted(base, .48, color, .52, 0)
    encoded = cv2.imencode(".jpg", overlay)[1]
    return logits.detach().softmax(0).tolist(), b64encode(encoded).decode()


def inspect_image(image, frame=False):
    with lock:
        model, prepare, yolo = models()
        start = time.perf_counter()
        output = {"width": image.width, "height": image.height}
        if not frame:
            output["scores"], output["cam"] = classify(image, model, prepare)
        # Return low-confidence candidates so the operator can filter instantly.
        result = yolo.predict(image, imgsz=640, conf=.05, device=device, verbose=False)[0]
        assert [result.names[i] for i in range(6)] == CLASSES
        output["boxes"] = result.boxes.data.cpu().tolist()
        output["ms"] = round((time.perf_counter() - start) * 1000)
        return output
