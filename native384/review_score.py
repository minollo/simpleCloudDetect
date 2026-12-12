"""Batch worker run inside the native deployment image by review_archive.py."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from detect import CloudDetector, Config

batch = Path("/batch")
config = Config.from_env()
detector = CloudDetector(config)
labels = [line.strip().split(maxsplit=1)[1] for line in detector.class_names]
identity = hashlib.sha256(Path(config.model_path).read_bytes()).hexdigest()
results = {}
for path in sorted(batch.glob("*.jpg")):
    try:
        with Image.open(path) as image:
            tensor = detector._preprocess_image(image)
        vector = detector.model.run(["probabilities"], {"rgb": tensor})[0][0]
        if len(vector) != len(labels) or not np.isfinite(vector).all() or not np.isclose(vector.sum(), 1):
            raise ValueError("Invalid probability vector")
        Image.fromarray(tensor[0]).save(path.with_suffix(".png"))
        results[path.name] = dict(zip(labels, map(float, vector)))
    except Exception as exc:
        print(f"Native scoring failed on {path.name}: {exc}", file=sys.stderr)
(batch / "native.json").write_text(json.dumps({"model_sha256": identity, "results": results}))
