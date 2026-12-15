from pathlib import Path
from unittest.mock import Mock

import numpy as np
from PIL import Image

from alpaca import create_app
from detect import CloudDetector


def test_dashboard_shows_all_classes_from_one_inference(tmp_path, monkeypatch):
    image = tmp_path / "frame.jpg"
    Image.new("RGB", (640, 480)).save(image)
    monkeypatch.setenv("IMAGE_URL", image.as_uri())
    monkeypatch.setenv("DETECT_INTERVAL", "60")
    monkeypatch.setenv("CONFIG_FILE", str(tmp_path / "test.json"))
    monkeypatch.setenv("LABEL_PATH", str(Path(__file__).parents[1] / "native384/classes.txt"))
    monkeypatch.delenv("MQTT_BROKER", raising=False)
    model = Mock()
    model.get_outputs.return_value = [Mock(shape=[1, 5])]
    model.run.return_value = [np.array([[0.01, 0.02, 0.506, 0.454, 0.01]])]
    monkeypatch.setattr(CloudDetector, "_load_model", lambda self, path: (model, "test"))
    app, monitor = create_app()
    client = app.test_client()
    url = "/setup/v1/safetymonitor/0/setup"
    html = client.get(url).get_data(as_text=True)
    row = html[html.index('<dl class="class-scores"'):html.index('ASCOM Clients:')]
    assert [s.split("</dt>")[0] for s in row.split("<dt>")[1:]] == [
        "Clear", "Wisps", "Mostly Cloudy", "Overcast", "Rain"
    ]
    assert [s.split("</dd>")[0] for s in row.split("<dd>")[1:]] == [
        "1.0%", "2.0%", "50.6%", "45.4%", "1.0%"
    ]
    assert row.count("is-top") == 1
    assert row.split("is-top")[1].split("<dt>")[1].startswith("Mostly Cloudy")
    assert "class_scores" not in client.get("/api/ext/v1/status").get_json()["detection"]
    model.run.assert_called_once()

    # Select the winner before rounding, even if both percentages display as 50.0%.
    model.run.return_value = [np.array([[0, 0, 0, 0.49999, 0.50001]])]
    monitor._run_single_detection()
    updated = client.get(url).get_data(as_text=True)
    assert updated.split('class="class-score is-top"')[1].split("<dt>")[1].startswith("Rain")
    assert updated.count("<dd>50.0%</dd>") == 2
    assert model.run.call_count == 2
