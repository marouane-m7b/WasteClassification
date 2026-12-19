"""Create reproducible stratified manifests and extract the six image classes."""
import csv
from hashlib import sha256
import random
from collections import defaultdict
from pathlib import PurePosixPath
from zipfile import ZipFile

from download_data import ARCHIVE, verify

CLASSES = {"cardboard": 403, "glass": 501, "metal": 410,
           "paper": 594, "plastic": 482, "trash": 137}


def prepare():
    verify(ARCHIVE)
    splits = {"train": [], "validation": [], "test": []}
    images = defaultdict(list)
    randomizer = random.Random(42)

    with ZipFile(ARCHIVE) as archive:
        for name in archive.namelist():
            path = PurePosixPath(name)
            if (len(path.parts) == 3 and path.parts[0] == "dataset-resized"
                    and path.parts[1] in CLASSES and path.suffix.lower() == ".jpg"):
                images[path.parts[1]].append(name)
        if {label: len(names) for label, names in images.items()} != CLASSES:
            raise ValueError("TrashNet image counts do not match the expected release")

        copies_by_digest = defaultdict(list)
        for label in CLASSES:
            for name in sorted(images[label]):
                digest = sha256(archive.read(name)).digest()
                copies_by_digest[digest].append((label, name))

        unique = defaultdict(list)
        conflicts = 0
        for copies in copies_by_digest.values():
            if len({label for label, _ in copies}) > 1:
                conflicts += 1
                continue
            label, name = copies[0]
            unique[label].append(name)

        for label in CLASSES:
            names = unique[label]
            randomizer.shuffle(names)
            validation_count = round(len(names) * 0.15)
            first_test = len(names) - validation_count
            for split, members in zip(splits, (
                names[:first_test - validation_count],
                names[first_test - validation_count:first_test],
                names[first_test:],
            )):
                for name in members:
                    archive.extract(name, ARCHIVE.parent)
                    splits[split].append((name, label))

    print(f"Excluded {conflicts} distinct images with conflicting labels")
    for split, rows in splits.items():
        with (ARCHIVE.parent / f"{split}.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["path", "label"])
            writer.writerows(rows)
        print(f"{split}: {len(rows)} images")


if __name__ == "__main__":
    prepare()
