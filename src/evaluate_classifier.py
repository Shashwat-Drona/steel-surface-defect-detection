import json
from utils import arguments, CLASSES, METRICS, OUT
from train_classifier import loader, load_best


if __name__ == "__main__":
    args = arguments()
    import torch
    import matplotlib.pyplot as plt
    from sklearn.metrics import classification_report, ConfusionMatrixDisplay

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = load_best(device)
    actual, predicted = [], []
    with torch.inference_mode():
        for images, labels in loader("test", args):
            actual.extend(labels.tolist())
            predicted.extend(model(images.to(device)).argmax(1).tolist())
    report = classification_report(actual, predicted, target_names=CLASSES, output_dict=True, zero_division=0)
    METRICS.mkdir(parents=True, exist_ok=True)
    (METRICS / "classifier.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    (OUT / "plots").mkdir(exist_ok=True)
    ConfusionMatrixDisplay.from_predictions(actual, predicted, display_labels=CLASSES, xticks_rotation=45)
    plt.tight_layout()
    plt.savefig(OUT / "plots/confusion.png", dpi=160)
