"""Chromium canvas preprocessing for the Teachable Machine comparison."""

import base64
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

import numpy as np
from playwright.sync_api import Error, sync_playwright

logger = logging.getLogger(__name__)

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


class ChromiumPreprocessor:
    """Reuse one browser and page, owned by a single worker thread."""

    def __init__(self):
        # The initial detection and the background loop use different threads.
        # Playwright's synchronous API must stay on the thread that started it.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tm-canvas")
        self._resources = ExitStack()
        self._page = None

    def __call__(self, source: bytes) -> np.ndarray:
        return self._worker.submit(self._preprocess, source).result()

    def _open(self):
        with ExitStack() as resources:
            playwright = resources.enter_context(sync_playwright())
            browser = playwright.chromium.launch(
                executable_path="/usr/bin/chromium",
                args=["--disable-dev-shm-usage", "--disable-background-networking"],
                timeout=30_000,
            )
            resources.callback(browser.close)
            page = browser.new_page()
            self._resources = resources.pop_all()
            self._page = page
        logger.info("Started Chromium preprocessing browser")

    def _reset(self):
        self._page = None
        self._resources.close()

    def close(self):
        try:
            self._worker.submit(self._reset).result()
        finally:
            self._worker.shutdown()

    def _preprocess(self, source: bytes) -> np.ndarray:
        html = HTML.replace("IMAGE_BYTES", base64.b64encode(source).decode("ascii"))
        try:
            if self._page is None:
                self._open()
            self._page.set_content(html, wait_until="load", timeout=30_000)
            pixels = self._page.locator("#result").text_content(timeout=5_000)
        except Error:
            # Drop a crashed or timed-out browser so the next cycle starts fresh.
            try:
                self._reset()
            except Error:
                logger.exception("Could not close Chromium after preprocessing failed")
            raise
        if not pixels:
            raise RuntimeError("Chromium did not return canvas pixels")
        rgba = np.frombuffer(base64.b64decode(pixels), dtype=np.uint8)
        rgb = rgba.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 4)[..., :3].astype(np.float32)
        # Teachable Machine's browser capture divides by 127.
        return rgb / np.float32(127) - np.float32(1)
