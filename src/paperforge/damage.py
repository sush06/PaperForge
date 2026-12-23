"""Independent single-corruption copies at fixed output dimensions."""
import math
import random
from io import BytesIO
from statistics import NormalDist

from PIL import Image, ImageChops, ImageFilter

LEVELS = {
    "blur": (0.8, 1.6, 2.4),
    "jpeg": (55, 25, 8),
    "rotation": (1, -3, 5),
    "noise": (8, 20, 40),
    "resolution": (0.75, 0.5, 0.3),
    "lighting": (0.8, 0.55, 0.25),
}


def rotate_box(box, size, angle):
    cx, cy = (v / 2 for v in size)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    points = [(cx + (x-cx)*c + (y-cy)*s, cy - (x-cx)*s + (y-cy)*c)
              for x in box[::2] for y in box[1::2]]
    xs, ys = zip(*points)
    return [max(0, math.floor(min(xs))), max(0, math.floor(min(ys))),
            min(size[0], math.ceil(max(xs))), min(size[1], math.ceil(max(ys)))]


def degrade(page, boxes, kind, value, seed):
    if kind == "rotation":
        boxes = {k: rotate_box(b, page.size, value) for k, b in boxes.items()}
        image = page.rotate(value, Image.Resampling.BICUBIC, fillcolor="white")
    elif kind == "blur":
        image = page.filter(ImageFilter.GaussianBlur(value))
    elif kind == "jpeg":
        buffer = BytesIO()
        page.save(buffer, "JPEG", quality=value)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            image = decoded.convert("RGB")
    elif kind == "resolution":
        small = page.resize(tuple(round(v * value) for v in page.size), Image.Resampling.LANCZOS)
        image = small.resize(page.size, Image.Resampling.BICUBIC)
    elif kind == "noise":
        # Quantile lookup gives deterministic, approximately Gaussian luminance noise.
        data = random.Random(seed).randbytes(page.width * page.height)
        normal = NormalDist(128, value)
        noise = Image.frombytes("L", page.size, data).point(
            [round(normal.inv_cdf((i + 0.5) / 256)) for i in range(256)])
        image = ImageChops.add(page, noise.convert("RGB"), offset=-128)
    elif kind == "lighting":
        mask = Image.linear_gradient("L").resize(page.size).point(lambda p: 255*value + (1-value)*p)
        image = ImageChops.multiply(page, mask.convert("RGB"))
    else:
        raise ValueError(kind)
    return image, boxes
