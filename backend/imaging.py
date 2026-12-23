import io
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

MAX_BYTES = int(os.environ.get("RETINA_MAX_BYTES", "10000000"))
MAX_SIDE = int(os.environ.get("RETINA_MAX_SIDE", "4096"))
SIZE = 300
FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG"}


class ImageError(ValueError):
    pass


def decode(data, content_type):
    if not data or len(data) > MAX_BYTES:
        raise ImageError(f"Görüntü boyutu 1–{MAX_BYTES:,} bayt arasında olmalı.")
    if content_type not in FORMATS:
        raise ImageError("PNG veya JPEG görüntüsü yükleyin.")
    try:
        with Image.open(io.BytesIO(data), formats=[FORMATS[content_type]]) as header:
            if min(header.size) < 1 or max(header.size) > MAX_SIDE:
                raise ImageError(f"Görüntü en fazla {MAX_SIDE} × {MAX_SIDE} piksel olabilir.")
            if getattr(header, "n_frames", 1) != 1:
                raise ImageError("Tek kareli bir PNG veya JPEG yükleyin.")
            header.verify()
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, SyntaxError, cv2.error, Image.DecompressionBombError) as exc:
        raise ImageError("Dosya geçerli bir PNG veya JPEG görüntüsü değil.") from exc
    if bgr is None or max(bgr.shape[:2]) > MAX_SIDE:
        raise ImageError("Görüntü okunamadı veya çözünürlük sınırını aşıyor.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def preprocess(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    rows, columns = np.where(np.any(gray > 7, axis=1))[0], np.where(np.any(gray > 7, axis=0))[0]
    height, width = gray.shape
    bounds = (0, 0, width, height)
    if rows.size and columns.size:
        bounds = (int(columns[0]), int(rows[0]), int(columns[-1] + 1), int(rows[-1] + 1))
    x1, y1, x2, y2 = bounds
    cropped = rgb[y1:y2, x1:x2]
    image = cv2.resize(cropped, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    image = cv2.cvtColor(cv2.merge((clahe.apply(lightness), a, b)), cv2.COLOR_LAB2RGB)
    blur = cv2.GaussianBlur(image, (0, 0), sigmaX=10.0)
    image = cv2.addWeighted(image, 4.0, blur, -4.0, 128.0)
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    cv2.circle(mask, (SIZE // 2, SIZE // 2), int(SIZE * 0.48), 255, -1)
    prepared = cv2.bitwise_and(image, image, mask=mask)
    foreground = gray[y1:y2, x1:x2]
    quality = {
        "width": width, "height": height,
        "low_resolution": min(width, height) < SIZE,
        "dark": bool(float(foreground.mean()) < 18),
        "insufficient": bool(float(foreground.std()) < 2 or float(foreground.max()) <= 7),
        "retina_detection_validated": False,
    }
    return prepared, bounds, quality


def write_image(path, rgb):
    suffix = Path(path).suffix
    ok, encoded = cv2.imencode(suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise OSError("Görüntü kaydedilemedi.")
    Path(path).write_bytes(encoded.tobytes())


def overlay(original, bounds, heat):
    x1, y1, x2, y2 = bounds
    heat = cv2.resize(heat, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    color = cv2.cvtColor(cv2.applyColorMap(np.uint8(heat * 255), cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    alpha = (heat * 0.58)[..., None]
    result = original.copy()
    result[y1:y2, x1:x2] = np.rint(original[y1:y2, x1:x2] * (1 - alpha) + color * alpha).astype(np.uint8)
    return result
