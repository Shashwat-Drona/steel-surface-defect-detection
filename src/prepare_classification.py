import csv
import random
import shutil
from collections import defaultdict
from utils import ROOT, DATA, CLASSES, SPLITS


def raw_folder():
    for parent in (DATA / "raw", ROOT.parent, ROOT.parent / "data/raw"):
        for name in ("NEU-DET", "NEU-DAT"):
            if (parent / name).is_dir():
                return parent / name
    raise SystemExit("Place NEU-DET under data/raw/")


def make_split():
    import cv2
    raw = raw_folder()
    groups = defaultdict(list)
    seen = set()
    for image in sorted(raw.glob("*/images/*/*.jpg")):
        label = image.stem.rsplit("_", 1)[0]
        assert label in CLASSES and image.parent.name == label
        assert image.stem not in seen
        seen.add(image.stem)
        pixels = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
        assert pixels is not None and pixels.shape == (200, 200), image
        groups[pixels.tobytes()].append(image)

    rng = random.Random(42)
    counts = {label: [0, 0, 0] for label in CLASSES}
    rows = []
    # Place duplicate groups first, then fill each class's remaining slots.
    bundles = list(groups.values())
    rng.shuffle(bundles)
    bundles.sort(key=len, reverse=True)
    for bundle in bundles:
        if len(bundle) > 1:
            print("Grouped:", [p.name for p in bundle])
        for i, limit in enumerate((210, 45, 45)):
            if all(counts[p.parent.name][i] < limit for p in bundle):
                break
        else:
            raise ValueError("Unexpected class size")
        for image in bundle:
            label = image.parent.name
            counts[label][i] += 1
            assert counts[label][i] <= limit
            rows.append((image.relative_to(raw).as_posix(), label, SPLITS[i]))
    print("class train val test")
    for label, totals in counts.items():
        print(label, *totals)
        assert totals == [210, 45, 45]
    return rows


def copy_image(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists() or source.read_bytes() != target.read_bytes():
        shutil.copyfile(source, target)


if __name__ == "__main__":
    rows = make_split()
    raw = raw_folder()
    for relative, label, split in rows:
        image = raw / relative
        copy_image(image, DATA / "classification" / split / label / image.name)
    with (DATA / "split.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "label", "split"])
        writer.writerows(rows)
