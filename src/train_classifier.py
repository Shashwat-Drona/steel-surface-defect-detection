import csv
from utils import DATA, CLASSES, MODELS, OUT, arguments, cuda, retry, require_file


def transform(size, training=False):
    from torchvision import transforms as T
    steps = [T.Grayscale(3), T.Resize((size, size))]
    if training:
        steps += [T.RandomHorizontalFlip(), T.RandomRotation(8), T.ColorJitter(brightness=.15)]
    return T.Compose(steps + [T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])


def loader(split, args):
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder
    training = split == "train"
    dataset = ImageFolder(DATA / "classification" / split, transform(args.imgsz, training))
    assert dataset.classes == CLASSES
    if getattr(args, "smoke", False) and split in ("train", "val"):
        from torch.utils.data import Subset
        per_class = 8 if training else 2
        indices = []
        for label in range(len(CLASSES)):
            matches = [i for i, target in enumerate(dataset.targets) if target == label]
            indices.extend(matches[:per_class])
        dataset = Subset(dataset, indices)
    print(f"{split}: {len(dataset)} images")
    return DataLoader(dataset, batch_size=args.batch, shuffle=training,
                      num_workers=args.workers, persistent_workers=args.workers > 0)


def network(pretrained=False):
    import torch
    from torchvision.models import resnet18
    model = resnet18(weights=None)
    if pretrained:
        path = require_file(MODELS / "resnet18-f37072fd.pth")
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
    return model


def load_best(device):
    import torch
    model = network()
    state = torch.load(require_file(MODELS / "classifier.pth"), map_location="cpu", weights_only=True)
    model.load_state_dict(state["weights"])
    return model.to(device).eval(), state["size"]


def run_epoch(model, batches, optimizer=None):
    import torch
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = 0
    with torch.set_grad_enabled(training):
        for images, labels in batches:
            images, labels = images.cuda(), labels.cuda()
            if training:
                optimizer.zero_grad(set_to_none=True)
            scores = model(images)
            loss = torch.nn.functional.cross_entropy(scores, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += (scores.argmax(1) == labels).sum().item()
    return loss_sum / len(batches.dataset), correct / len(batches.dataset)


def train(args):
    import torch
    torch.manual_seed(42)
    model = network(pretrained=True).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0001)
    training, validation = loader("train", args), loader("val", args)
    best = -1
    output = OUT / "smoke" if args.smoke else OUT
    (output / "metrics").mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(parents=True, exist_ok=True)
    with (output / "metrics/history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
        for epoch in range(1, args.epochs + 1):
            loss, acc = run_epoch(model, training, optimizer)
            val_loss, val_acc = run_epoch(model, validation)
            print(f"{epoch}: loss {loss:.4f}, accuracy {acc:.2%}, val loss {val_loss:.4f}, val accuracy {val_acc:.2%}")
            writer.writerow([epoch, loss, acc, val_loss, val_acc])
            file.flush()
            if val_acc > best:
                best = val_acc
                torch.save({"weights": model.state_dict(), "size": args.imgsz}, output / "models/classifier.pth")


if __name__ == "__main__":
    args = arguments(classifier_training=True)
    cuda()
    retry(train, args)
