"""Chromium canvas preprocessing for the Teachable Machine comparison."""

import base64
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

IMAGE_SIZE = 224

# Geometry from the Teachable Machine image library's cropTo helper:
# https://github.com/googlecreativelab/teachablemachine-community/blob/master/libraries/image/src/utils/canvas.ts
HTML = """<!doctype html>
<meta charset="utf-8">
<pre id="result"></pre>
<script>
function capture(image) {
    const size = 224;
    const scale = size / Math.min(image.width, image.height);
    const width = Math.ceil(image.width * scale);
    const height = Math.ceil(image.height * scale);
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = size;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(image, -Math.trunc((width - size) / 2),
                  -Math.trunc((height - size) / 2), width, height);
    const rgba = ctx.getImageData(0, 0, size, size).data;
    const chunks = [];
    for (let offset = 0; offset < rgba.length; offset += 8192) {
        chunks.push(String.fromCharCode(...rgba.subarray(offset, offset + 8192)));
    }
    document.getElementById('result').textContent = btoa(chunks.join(''));
    image.remove();
}
</script>
<img onload="capture(this)" onerror="this.remove()" src="data:image/jpeg;base64,IMAGE_BYTES">
"""


def preprocess_with_chromium(source: bytes) -> np.ndarray:
    """Decode the original image in Chromium and return a batched RGB tensor."""
    html = HTML.replace("IMAGE_BYTES", base64.b64encode(source).decode("ascii"))
    with tempfile.TemporaryDirectory(prefix="scd-canvas-") as directory:
        page = Path(directory) / "image.html"
        page.write_text(html, encoding="utf-8")
        # Chromium's nested sandbox is unavailable under Docker's default
        # security profile. The experiment container runs as a non-root user.
        result = subprocess.run(
            [
                "chromium", "--headless", "--no-sandbox", "--disable-dev-shm-usage",
                "--disable-background-networking", "--no-first-run",
                f"--user-data-dir={directory}/profile", "--dump-dom", page.as_uri(),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
    if result.returncode:
        raise RuntimeError(f"Chromium exited with {result.returncode}: {result.stderr[-1000:]}")
    match = re.search(r'<pre id="result">([A-Za-z0-9+/=]+)</pre>', result.stdout)
    if not match:
        raise RuntimeError("Chromium did not return canvas pixels")
    rgba = np.frombuffer(base64.b64decode(match[1]), dtype=np.uint8)
    rgb = rgba.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 4)[..., :3].astype(np.float32)
    # Teachable Machine's browser capture divides by 127.
    return rgb / np.float32(127) - np.float32(1)
