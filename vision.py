"""Extrai descritores simples de cor e silhueta com Pillow e NumPy."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

SIZE = (96, 96)
FEATURE_VERSION = 1
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _hist(values, bins):
    counts = np.histogram(values, bins=bins, range=(0, 256))[0]
    return counts / max(counts.sum(), 1)


def describe(path: Path) -> np.ndarray:
    """Vetor de histogramas HSV/RGB, quantis, textura e silhueta."""
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB").resize(SIZE)
    rgb = np.asarray(image)
    hsv = np.asarray(image.convert("HSV"))
    # Fruits-360 has an almost white background. A mild white threshold does
    # not remove colored foreground highlights across the whole image.
    mask = (rgb.min(axis=2) < 224) | (hsv[:, :, 1] > 28)
    if mask.sum() < mask.size * .025:
        raise ValueError("Poucos pixels de primeiro plano. Use uma fruta bem visível.")

    colors = np.column_stack((rgb[mask], hsv[mask])).astype(np.float32)
    bins = [12, 12, 12, 18, 12, 12]
    histograms = [_hist(colors[:, i], bins[i]) for i in range(6)]
    quantiles = np.percentile(colors, [10, 25, 50, 75, 90], axis=0).ravel() / 255
    y, x = np.where(mask)
    h, w = y.max() - y.min() + 1, x.max() - x.min() + 1
    crop = mask[y.min():y.max() + 1, x.min():x.max() + 1]
    silhouette = np.asarray(
        Image.fromarray(crop.astype(np.uint8) * 255).resize((10, 10), Image.Resampling.BOX)
    ).ravel() / 255
    shape = [w / SIZE[0], h / SIZE[1], w / (w + h), mask.mean(), crop.mean()]
    lum = hsv[:, :, 2].astype(np.float32)
    gradients_y, gradients_x = np.gradient(lum)
    texture = _hist(np.clip(np.hypot(gradients_x, gradients_y)[mask] * 3, 0, 255), 12)
    return np.concatenate((*histograms, quantiles, silhouette, shape, texture)).astype(np.float32)
