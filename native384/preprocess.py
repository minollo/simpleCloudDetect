"""Image preprocessing for the December 384-pixel training set."""
from PIL import Image, ImageOps


def prepare_frame(image: Image.Image) -> Image.Image:
    """Center a square on the decoded camera frame and resize to 384px RGB."""
    return ImageOps.fit(image.convert("RGB"), (384, 384),
                        method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
