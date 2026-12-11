"""Batch worker run inside each deployment image by review_archive.py."""
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from detect import CloudDetector, Config

batch = Path("/batch")
mode = sys.argv[1]
config = Config.from_env()
detector = CloudDetector(config)
labels = [line.strip().split(maxsplit=1)[1] for line in detector.class_names]
identity = hashlib.sha256(Path(config.model_path).read_bytes()).hexdigest()
results = {}
try:
    for path in sorted(batch.glob("*.jpg")):
        data = path.read_bytes()
        try:
            if mode == "chromium":
                tensor = detector.chromium(data)
                vector = detector.model.predict(tensor, verbose=0)[0]
            else:
                with Image.open(io.BytesIO(data)) as image:
                    tensor = detector._preprocess_image(image)
                vector = detector.model.run(["probabilities"], {"rgb": tensor})[0][0]
                Image.fromarray(tensor[0]).save(path.with_suffix(".png"))
            if len(vector) != len(labels) or not np.isfinite(vector).all() or not np.isclose(vector.sum(), 1):
                raise ValueError("Invalid probability vector")
            results[path.name] = dict(zip(labels, map(float, vector)))
        except Exception as exc:
            print(f"{mode} failed on {path.name}: {exc}", file=sys.stderr)
finally:
    if mode == "chromium":
        detector.chromium.close()
(batch / f"{mode}.json").write_text(json.dumps({"model_sha256": identity, "results": results}))
