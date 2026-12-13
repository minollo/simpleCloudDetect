import csv
from pathlib import Path

import pytest

from native384.training_data import CLASSES, folder_samples, training_rows, training_samples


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
    assert [row.weight for row in folder_samples(tmp_path)] == [1.0, 5.0, 5.0]
    assert [row.path for row in training_samples(tmp_path)] == [tmp_path / "Clear" / names[1], added]
    assert training_rows(tmp_path) == [
        (tmp_path / "Wisps" / names[0], [.4, .6, 0, 0, 0], "20261203"),
        (tmp_path / "Clear" / names[1], [1, 0, 0, 0, 0], "20261203"),
        (added, [0, 0, 0, 0, 1], "20261211"),
    ]
    (tmp_path / "Rain" / names[0]).touch()
    with pytest.raises(ValueError, match="Duplicate frame"):
        training_rows(tmp_path)


def test_chromium_cutoff_uses_raw_probability_before_normalizing(tmp_path):
    for label in CLASSES:
        (tmp_path / label).mkdir()
    fields = ["training_path", "relative_path", "chromium_class"]
    fields.extend("chromium_" + label.lower().replace(" ", "_") + "_prob" for label in CLASSES)
    with (tmp_path / "manifest.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for i, score in enumerate([1.0, 0.9999999403953552, 0.9999998211860657, 0.99]):
            path = f"Clear/{i}.png"
            (tmp_path / path).touch()
            writer.writerow([path, f"20261203/day/{i}.jpg", "Clear", score, 0, 0, 0, 0])

    assert [row.path.name for row in training_samples(tmp_path)] == ["0.png", "1.png"]
    assert len(training_rows(tmp_path)) == 4


def test_manual_gradient_is_five_times_the_original(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "native384"))
    from native384.train import training_loss

    logits = torch.zeros((2, 5), requires_grad=True)
    targets = torch.tensor([[0., 1., 0., 0., 0.]]).repeat(2, 1)
    weights = torch.tensor([1., 5.])
    training_loss(logits, targets, weights / weights.mean()).backward()
    assert logits.grad[0].abs().sum() > 0
    torch.testing.assert_close(logits.grad[1], 5 * logits.grad[0])
