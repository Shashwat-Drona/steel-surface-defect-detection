import csv
import json
import xml.etree.ElementTree as ET
import cv2
from prepare_classification import raw_folder, copy_image
from utils import DATA, OUT, CLASSES, require_file


def convert(xml):
    root = ET.parse(xml)
    w, h = (int(root.findtext("size/" + k)) for k in ("width", "height"))
    assert (w, h) == (200, 200), xml
    lines = []
    for obj in root.findall("object"):
        index = CLASSES.index(obj.findtext("name"))
        x1, y1, x2, y2 = [int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
        assert 1 <= x1 <= x2 <= w and 1 <= y1 <= y2 <= h, xml
        # VOC counts pixels from 1, including both endpoints.
        x1 -= 1
        y1 -= 1
        lines.append(f"{index} {(x1+x2)/(2*w)} {(y1+y2)/(2*h)} {(x2-x1)/w} {(y2-y1)/h}")
    assert lines, xml
    return lines


def preview(image, labels):
    frame = cv2.imread(str(image))
    h, w = frame.shape[:2]
    for line in labels.read_text().splitlines():
        index, x, y, bw, bh = map(float, line.split())
        left, top = round((x-bw/2)*w), round((y-bh/2)*h)
        right, bottom = round((x+bw/2)*w)-1, round((y+bh/2)*h)-1
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 1)
        cv2.putText(frame, CLASSES[int(index)], (min(left, 105), max(top, 12)), 0, .35, (0, 255, 255))
    assert cv2.imwrite(str(OUT / "samples" / image.name), frame)


if __name__ == "__main__":
    raw = raw_folder()
    annotations = {p.stem: p for p in raw.glob("*/annotations/*.xml")}
    assert len(annotations) == 1800
    base = DATA / "yolo"
    (OUT / "samples").mkdir(parents=True, exist_ok=True)
    shown = set()
    total = 0
    with require_file(DATA / "split.csv").open() as file:
        rows = csv.reader(file)
        next(rows)
        for relative, label, split in rows:
            image = raw / relative
            xml = annotations.pop(image.stem)
            lines = convert(xml)
            total += len(lines)
            copy_image(image, base / "images" / split / image.name)
            target = base / "labels" / split / (image.stem + ".txt")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("\n".join(lines) + "\n")
            if label not in shown and split == "train":
                preview(image, target)
                shown.add(label)
    assert not annotations
    config = {"path": base.as_posix(), "names": CLASSES}
    for split in ("train", "val", "test"):
        config[split] = "images/" + split
    (base / "data.yaml").write_text("\n".join(f"{k}: {json.dumps(v)}" for k, v in config.items()))
    print(total, "boxes converted")
