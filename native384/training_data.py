"""Resolve the current folders against the original Chromium score manifest."""
import csv
import re
from pathlib import Path
from typing import NamedTuple

CLASSES = [line.split(maxsplit=1)[1] for line in
           Path(__file__).with_name("classes.txt").read_text().splitlines()]
MANUAL_WEIGHT = 5.0
# The saved float32 Chromium scores saturate one representable step below 1.
CHROMIUM_MIN_PROBABILITY = 1.0 - 2**-24


class TrainingSample(NamedTuple):
    path: Path
    target: list[float]
    date: str
    weight: float


def training_rows(dataset):
    """Retain the original three-column interface for dataset inspection scripts."""
    return [(s.path, s.target, s.date) for s in folder_samples(dataset)]


def training_samples(dataset):
    """Filter the original scores before normalization and the train/validation split."""
    return [s for s in folder_samples(dataset)
            if s.weight == MANUAL_WEIGHT or max(s.target) >= CHROMIUM_MIN_PROBABILITY]


def folder_samples(dataset):
    with (dataset / "manifest.csv").open(newline="") as stream:
        original = list(csv.DictReader(stream))
    by_name = {Path(row["training_path"]).name: row for row in original}
    if len(by_name) != len(original):
        raise ValueError("Ambiguous image names in the Chromium manifest")

    samples = {}
    for label in CLASSES:
        for path in sorted((dataset / label).iterdir()):
            if path.name.startswith(".") or path.suffix.lower() not in {".jpg", ".jpeg", ".png"} or not path.is_file():
                continue
            # Queue filenames retain the original camera identifier before the scores.
            key = path.stem.split("__", 1)[0]
            if key in samples:
                raise ValueError(f"Duplicate frame {key}: {samples[key][0]} and {path}")
            row = by_name.get(key + ".png")
            if row and path.relative_to(dataset).as_posix() == row["training_path"]:
                weight = 1.0
                target = [float(row["chromium_" + c.lower().replace(" ", "_") + "_prob"]) for c in CLASSES]
            else:
                weight = MANUAL_WEIGHT
                target = [float(c == label) for c in CLASSES]
            # Preserve the original observing-date split for relabelled frames.
            match = re.search(r"_(\d{8})_\d{6}$", key)
            date = row["relative_path"][:8] if row else (match[1] if match else "")
            samples[key] = TrainingSample(path, target, date, weight)

    # Keep the original seeded training order for an unedited dataset.
    ordered = []
    for row in original:
        key = Path(row["training_path"]).stem
        if key in samples:
            ordered.append(samples.pop(key))
    ordered.extend(samples.values())
    return ordered
