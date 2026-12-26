import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from utils import CLASSES, MODELS, DATA
from train_classifier import load_best, transform
from train_yolo import detector
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from io import BytesIO


@st.cache_resource
def models():
    model, size = load_best("cpu")
    return model, transform(size), detector()


st.set_page_config(page_title="Steel surface inspection", layout="wide")
st.title("Steel surface inspection")
st.caption("Six defect classes. The classifier always selects a defect, even on clean steel.")
if not all((MODELS / name).exists() for name in ["classifier.pth", "detector.pt"]):
    st.info("Train both models first. See README.md.")
    st.stop()
upload = st.file_uploader("Upload a surface image", type=["jpg", "jpeg", "png"])
if upload is None:
    samples = sorted((DATA / "classification/test").glob("*/*.jpg"))
    if samples:
        upload = st.selectbox("Or try a test image", samples, format_func=lambda p: p.name)
threshold = st.slider("Minimum detection confidence", .05, .95, .25)
if upload:
    try:
        image = ImageOps.exif_transpose(Image.open(upload)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        st.error("This image could not be read. Choose a valid JPG or PNG.")
        st.stop()
    model, preprocess, yolo = models()
    with torch.inference_mode():
        scores = model(preprocess(image).unsqueeze(0)).softmax(1)[0]
        result = yolo.predict(image, imgsz=640, conf=threshold, device="cpu", verbose=False)[0]
    left, right = st.columns(2)
    left.image(image, caption=f"ResNet18 • {CLASSES[scores.argmax().item()]} {scores.max().item():.1%}")
    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    right.image(annotated, caption=f"YOLOv8n • {len(result.boxes)} detections")
    left.subheader("Image classification")
    left.table([{"Class": CLASSES[i], "Score": f"{scores[i].item():.2%}"}
                for i in scores.argsort(descending=True).tolist()])
    right.subheader("Detected regions")
    if len(result.boxes):
        rows = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].round().int().tolist()
            rows.append({"Class": result.names[int(box.cls.item())],
                         "Confidence": f"{box.conf.item():.1%}",
                         "Top left (px)": f"{x1}, {y1}", "Bottom right (px)": f"{x2}, {y2}"})
        right.table(rows)
    buffer = BytesIO()
    annotated.save(buffer, format="PNG")
    right.download_button("Download annotated image", buffer.getvalue(), "inspection.png", "image/png")
    if not len(result.boxes):
        st.warning("No boxes met the confidence threshold. This does not establish that the surface is clean.")
