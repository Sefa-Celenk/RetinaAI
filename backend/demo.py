"""Read only the explicitly supplied and label-verified local APTOS examples."""

import hashlib
import re
import zipfile
from functools import lru_cache

from backend.assets import CLASSES, ROOT, SPECS, read_csv
from backend.imaging import MAX_BYTES

ARCHIVE = ROOT / "Retina_Test_Images.zip"


@lru_cache(maxsize=1)
def verified_catalog(size, modified):
    with zipfile.ZipFile(ROOT / SPECS["efficientnet"][0]) as training:
        manifest = {row["id_code"]: row for row in read_csv(training, "fold_splits.csv") if row["role"] == "test"}
    with zipfile.ZipFile(ARCHIVE) as archive:
        if archive.getinfo("labels.csv").file_size > 8192:
            raise ValueError("Demo etiket dosyası çok büyük.")
        catalog = {}
        for row in read_csv(archive, "labels.csv"):
            key = row["id_code"]
            filename = row["filename"]
            if not re.fullmatch(r"[0-9a-f]{12}", key) or filename != key + ".png" or key not in manifest:
                continue
            entry = archive.getinfo("images/" + filename)
            label = int(row["diagnosis"])
            digest = manifest[key]["group"]
            if (label == int(manifest[key]["diagnosis"]) and 0 < entry.file_size <= MAX_BYTES
                    and hashlib.sha256(archive.read(entry)).hexdigest() == digest):
                catalog[key] = {"id": key, "class_id": label, "label": CLASSES[label], "digest": digest}
    return catalog


def catalog():
    try:
        stamp = ARCHIVE.stat()
        return verified_catalog(stamp.st_size, stamp.st_mtime_ns)
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return {}


def image(key):
    entry = catalog().get(key)
    if entry is None:
        return None
    try:
        with zipfile.ZipFile(ARCHIVE) as archive:
            content = archive.read("images/" + key + ".png")
        return content if hashlib.sha256(content).hexdigest() == entry["digest"] else None
    except (OSError, KeyError, zipfile.BadZipFile):
        return None
