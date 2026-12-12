import json
import sqlite3
import sys

from native384 import review_archive


def test_confidence_cutoff_and_rescan(tmp_path, monkeypatch):
    archive = tmp_path / "images"
    hour = archive / "20261212/day/15"
    hour.mkdir(parents=True)
    review = tmp_path / "review"
    scores = [0.899999, 0.9, 0.901]
    for i in range(len(scores)):
        (hour / f"image_ccd1_20261212_15000{i}.jpg").write_bytes(bytes([i]))

    monkeypatch.setattr(review_archive.time, "time", lambda: 2000000000)
    monkeypatch.setattr(review_archive.subprocess, "check_output", lambda *a, **kw: "native-id")
    monkeypatch.setattr(sys, "argv", ["review_archive.py", "--archive", str(archive),
                                    "--since", "20261212_150000", "--review", str(review),
                                    "--scratch", str(tmp_path / "scratch")])
    calls = []

    def run_model(image, batch):
        calls.append(image)
        results = {}
        for path in batch.glob("*.jpg"):
            confidence = scores[path.read_bytes()[0]]
            results[path.name] = {"Wisps": confidence, "Mostly Cloudy": 1 - confidence}
            path.with_suffix(".png").write_bytes(b"native crop")
        return {"model_sha256": "model", "results": results}

    monkeypatch.setattr(review_archive, "run_model", run_model)
    review_archive.main()
    png, = (review / "Pending").glob("*.png")
    assert png.name == "image_ccd1_20261212_150000__native-Wisps-89.99%.png"
    with sqlite3.connect(review / "scores.sqlite3") as db:
        assert db.execute("SELECT count(*),count(png) FROM frames").fetchone() == (3, 1)
        info = json.loads(db.execute("SELECT predictions FROM frames WHERE png IS NOT NULL").fetchone()[0])
        assert info["native"]["scores"]["Wisps"] == scores[0]
        assert "chromium" not in info
        db.execute("DELETE FROM scanned")
    png.unlink()
    review_archive.main()
    assert not list((review / "Pending").glob("*.png"))
    assert calls == ["native-id"]
