"""Shared crop for the Amber camera's 384-pixel training and inference images."""
from PIL import Image


def prepare_frame(image: Image.Image) -> Image.Image:
    """Move the square 72 source pixels left of center, within the image bounds."""
    width, height = image.size
    side = min(width, height)
    left = max(0.0, (width - side) / 2 - 72)
    top = (height - side) / 2
    return image.convert("RGB").resize(
        (384, 384), Image.Resampling.LANCZOS, box=(left, top, left + side, top + side)
    )
