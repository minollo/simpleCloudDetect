import csv

import pytest

from native384.training_data import CLASSES, training_rows


def test_folder_edits_override_teacher_and_preserve_holdout(tmp_path):
    for label in CLASSES:
        (tmp_path / label).mkdir()
    fields = ["training_path", "relative_path", "chromium_class"]
    fields.extend("chromium_" + label.lower().replace(" ", "_") + "_prob" for label in CLASSES)
    names = ["image_ccd1_20261204_00000" + str(i) + ".png" for i in range(3)]
    with (tmp_path / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for name in names:
            writer.writerow(["Wisps/" + name, "20261203/night/00/" + name, "Wisps", .4, .6, 0, 0, 0])
    # Original location, human correction, deleted sample and a fresh reviewed image.
    (tmp_path / "Wisps" / names[0]).touch()
    (tmp_path / "Clear" / names[1]).touch()
    added = tmp_path / "Rain" / "image_ccd1_20261211_141647__native-Wisps__chromium-Clear.png"
    added.touch()
    assert training_rows(tmp_path) == [
        (tmp_path / "Wisps" / names[0], [.4, .6, 0, 0, 0], "20261203"),
        (tmp_path / "Clear" / names[1], [1, 0, 0, 0, 0], "20261203"),
        (added, [0, 0, 0, 0, 1], "20261211"),
    ]
    (tmp_path / "Rain" / names[0]).touch()
    with pytest.raises(ValueError, match="Duplicate frame"):
        training_rows(tmp_path)
