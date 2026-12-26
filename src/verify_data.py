"""Check the generated files independently of the conversion functions."""
import csv
import xml.etree.ElementTree as ET
import cv2
from prepare_classification import raw_folder
from utils import CLASSES, DATA, SPLITS


def verify():
    raw = raw_folder()
    xml = {p.stem: p for p in raw.rglob("*.xml")}
    pixels_seen = {}
    count = 0
    with (DATA / "split.csv").open() as file:
        rows = list(csv.DictReader(file))
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        names = {raw.joinpath(r["image"]).stem for r in subset}
        for folder, suffix in [("classification", "jpg"), ("yolo/images", "jpg"), ("yolo/labels", "txt")]:
            files = list((DATA / folder / split).rglob("*." + suffix))
            assert len(files) == len(subset) and {p.stem for p in files} == names
        for row in subset:
            source = raw / row["image"]
            classifier = DATA / "classification" / split / row["label"] / source.name
            detector = DATA / "yolo/images" / split / source.name
            assert source.read_bytes() == classifier.read_bytes() == detector.read_bytes()
            pixels = cv2.imread(str(source), 0).tobytes()
            assert pixels_seen.setdefault(pixels, split) == split, source
            target = DATA / "yolo/labels" / split / (source.stem + ".txt")
            objects = ET.parse(xml.pop(source.stem)).findall("object")
            for obj, line in zip(objects, target.read_text().splitlines(), strict=True):
                index, x, y, w, h = map(float, line.split())
                assert CLASSES[int(index)] == obj.findtext("name")
                restored = [round(200*(x-w/2))+1, round(200*(y-h/2))+1,
                            round(200*(x+w/2)), round(200*(y+h/2))]
                assert restored == [int(obj.findtext("bndbox/"+k)) for k in ("xmin","ymin","xmax","ymax")]
                count += 1
        print(split, len(subset))
    assert not xml and len(rows) == 1800
    print("Verified", count, "boxes and", len(pixels_seen), "distinct images")


if __name__ == "__main__":
    verify()
